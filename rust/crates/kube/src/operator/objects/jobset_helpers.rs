// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure helper builders for JobSet manifest generation.
//!
//! Stateless fragments consumed by [`crate::operator::objects::jobset::AIPerfJobSetSpec`] and the
//! sweep-controller JobSet builder. Kept separate so the pod-template fragment
//! builders can be tested without constructing a full JobSet spec.

use aiperf_core::cpython_compat::repr::python_int_truthiness;
use aiperf_core::hf_credentials::{
    HF_HOME_ENV, HF_TOKEN_PATH_ENV, KUBERNETES_DEFAULT_HF_HOME, KubernetesEnvEntry,
    kubernetes_credential_env, kubernetes_credential_env_without_defaults, token_file_path_posix,
};
use aiperf_core::kubernetes_contracts::vocabulary::ports::API_SERVICE_PORT_ENV;
use serde_json::{Map, Value, json};
use std::path::Path;

use crate::jobs::credential_transport::DATASET_CREDENTIAL_ENV_NAMES;
use crate::operator::objects::BuildError;
use crate::operator::objects::environment::HealthSettings;
use crate::operator::objects::placement::PodTemplateConfig;

/// Mount path of the private, exact-0600 bootstrap file the native roles read.
pub const BOOTSTRAP_MOUNT_PATH: &str = "/run/aiperf/bootstrap";
/// Filename of the bootstrap bundle inside its volume.
pub const BOOTSTRAP_FILE_NAME: &str = "bootstrap";
/// Env var naming the private bootstrap file the native role reads.
pub const PRIVATE_BOOTSTRAP_FILE_ENV: &str = "AIPERF_PRIVATE_BOOTSTRAP_FILE";
/// Secret data key holding the controller projection.
pub const CONTROLLER_BOOTSTRAP_KEY: &str = "controller";
/// Secret data key holding the worker projection.
pub const WORKER_BOOTSTRAP_KEY: &str = "worker";

/// Where the kubelet-managed Secret file is mounted for the copy init container.
pub const BOOTSTRAP_COPY_SOURCE_MOUNT_PATH: &str = "/run/aiperf/bootstrap-secret-src";
/// Where the copy init container writes the private, exact-0600 copy.
pub const BOOTSTRAP_COPY_DEST_DIR: &str = "/run/aiperf/bootstrap-private";

/// Mode of the kubelet-managed Secret file the copy init container reads.
///
/// A Secret volume file is owned by `root` (or `root:<fsGroup>` when the pod
/// sets `fsGroup`), so an exact-0600 projection is unreadable by a non-root
/// init container. `0o444` makes the source readable by the container's UID
/// whether or not the pod sets `fsGroup`. The volume is mounted only in the
/// copy init container, so no other container in the pod can reach it.
pub const BOOTSTRAP_SOURCE_MODE: i64 = 0o444;
/// Mode of the private bootstrap copy the native roles read.
pub const BOOTSTRAP_PRIVATE_MODE: i64 = 0o600;

/// Env var selecting the distributed launcher.
pub const DISTRIBUTED_LAUNCHER_ENV: &str = "AIPERF_DISTRIBUTED_LAUNCHER";
/// Launcher value selecting the Kubernetes launcher.
pub const DISTRIBUTED_LAUNCHER_K8S: &str = "k8s";
/// Env var naming the controller's distributed port.
pub const CONTROLLER_PORT_ENV: &str = "AIPERF_CONTROLLER_PORT";
/// Default controller distributed port.
pub const DEFAULT_CONTROLLER_PORT: i64 = 9500;
/// Env var carrying a worker group's index.
pub const WORKER_GROUP_ID_ENV: &str = "AIPERF_WORKER_GROUP_ID";
/// Env var carrying the total worker-group count.
pub const WORKER_GROUP_COUNT_ENV: &str = "AIPERF_WORKER_GROUP_COUNT";
/// Env var carrying the controller's distributed address.
pub const DISTRIBUTED_CONTROLLER_ADDR_ENV: &str = "AIPERF_DISTRIBUTED_CONTROLLER_ADDR";
/// Env var bounding worker registration with the controller.
pub const REGISTRATION_TIMEOUT_ENV: &str = "AIPERF_DISTRIBUTED_REGISTER_TIMEOUT_SECS";
/// Env var bounding the worker's independent controller-connect phase.
pub const CONNECT_TIMEOUT_ENV: &str = "AIPERF_DISTRIBUTED_CONNECT_TIMEOUT_SECS";
/// Env var bounding remote dataset preparation and publication waits.
pub const DATASET_DOWNLOAD_STARTUP_BUDGET_ENV: &str =
    "AIPERF_K8S_HEALTH_DATASET_DOWNLOAD_STARTUP_BUDGET_SECONDS";
/// Native registration default before the remote-download allowance is added.
pub const DEFAULT_REGISTRATION_TIMEOUT_SECONDS: i64 = 300;

/// Env names the operator owns and reconciles against.
///
/// A user `podTemplate.env` entry with one of these names is dropped with a
/// warning: the operator reads back the value it wrote, so a user override
/// would desynchronize the two sides.
const RESERVED_ENV_NAMES: &[&str] = &[
    "AIPERF_JOB_ID",
    "AIPERF_NAMESPACE",
    DISTRIBUTED_LAUNCHER_ENV,
    CONTROLLER_PORT_ENV,
    API_SERVICE_PORT_ENV,
    PRIVATE_BOOTSTRAP_FILE_ENV,
    WORKER_GROUP_ID_ENV,
    WORKER_GROUP_COUNT_ENV,
    DISTRIBUTED_CONTROLLER_ADDR_ENV,
];

/// Remote-only waits whose authoritative values replace authored entries after
/// the ordinary pod-template merge. Non-remote runs keep their authored values.
#[cfg(test)]
const REMOTE_DATASET_BUDGET_ENV_NAMES: &[&str] = &[
    CONNECT_TIMEOUT_ENV,
    REGISTRATION_TIMEOUT_ENV,
    DATASET_DOWNLOAD_STARTUP_BUDGET_ENV,
];

/// Whether authored environment is discarded in favor of operator-owned wiring.
pub(crate) fn is_reserved_env_name(name: &str) -> bool {
    RESERVED_ENV_NAMES.contains(&name)
}

/// Private cache root mounted from a UID-owned mode-0700 subdirectory.
pub const REMOTE_CACHE_MOUNT_PATH: &str = "/run/aiperf/remote-cache";
/// Dedicated pod-local volume; its permissive emptyDir root is never a cache ancestor.
pub const REMOTE_CACHE_VOLUME_NAME: &str = "remote-cache";
/// The subdirectory the non-root initializer creates inside the scratch volume.
pub const REMOTE_CACHE_SUB_PATH: &str = "private";

/// Pod-local scratch volume backing the trusted remote cache subPath.
#[must_use]
pub fn build_remote_cache_volume() -> Value {
    json!({"name":REMOTE_CACHE_VOLUME_NAME,"emptyDir":{}})
}

/// Mount only the initializer-owned private directory, never the emptyDir root.
#[must_use]
pub fn build_remote_cache_mount() -> Value {
    json!({"name":REMOTE_CACHE_VOLUME_NAME,"mountPath":REMOTE_CACHE_MOUNT_PATH,"subPath":REMOTE_CACHE_SUB_PATH})
}

/// Initialize a private directory without root, credentials, or resolver exemptions.
/// The volume is pod-local and only this initializer can reach its root before
/// application/user init containers start. Retry accepts only an owned directory,
/// never a symlink, and restores 0700 before the subPath can be mounted.
#[must_use]
pub fn build_remote_cache_init_container(
    image: &str,
    policy: Option<&str>,
    security: &Value,
) -> Value {
    let mut init = json!({
        "name":"remote-cache-init", "image":image,
        "command":["sh","-c",r#"umask 077; test ! -L "$1" && (mkdir -m 700 "$1" || test -d "$1") && test -O "$1" && chmod 700 "$1""#,"remote-cache-init","/cache/private"],
        "securityContext":security,
        "volumeMounts":[{"name":REMOTE_CACHE_VOLUME_NAME,"mountPath":"/cache"}],
    });
    if let Some(policy) = policy {
        init["imagePullPolicy"] = json!(policy);
    }
    init
}

/// Environment variable selecting the remote-reference cache root.
pub const REMOTE_CACHE_ENV: &str = "AIPERF_DATASET_REMOTE_CACHE_DIR";

/// Whether authored cache settings or extra pod fields select custom storage.
///
/// Custom storage is preprovisioned by the user and never receives a framework
/// initializer or a synthesized private subPath. A remote-cache env entry with a
/// non-default literal value or `valueFrom`, a mount at the default path, or a
/// named cache volume in the effective (possibly raw-replaced) list selects this
/// path. An env entry that repeats the default cache root does not select custom
/// storage.
#[must_use]
pub fn uses_custom_remote_cache_storage(
    env: Option<&Value>,
    mounts: Option<&Value>,
    volumes: Option<&Value>,
    extra_pod_spec: Option<&Value>,
) -> bool {
    let custom_env = env
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .any(|entry| {
            if entry.get("name").and_then(Value::as_str) != Some(REMOTE_CACHE_ENV) {
                return false;
            }
            if entry.get("valueFrom").is_some() {
                return true;
            }
            entry
                .get("value")
                .and_then(Value::as_str)
                .is_some_and(|value| value != REMOTE_CACHE_MOUNT_PATH)
        });
    let custom_mount = mounts
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .any(|mount| {
            mount
                .get("mountPath")
                .and_then(Value::as_str)
                .is_some_and(|path| path.trim_end_matches('/') == REMOTE_CACHE_MOUNT_PATH)
        });
    let effective_volumes = extra_pod_spec
        .and_then(|extra| extra.get("volumes"))
        .or(volumes);
    let custom_volume = effective_volumes
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .any(|volume| volume.get("name").and_then(Value::as_str) == Some(REMOTE_CACHE_VOLUME_NAME));
    // Raw volumes replace typed volumes; a removed typed cache volume cannot
    // suppress default initialization. Unrelated raw keys are not storage.
    custom_env || custom_mount || custom_volume
}

/// Typed pod-template counterpart of [`uses_custom_remote_cache_storage`].
#[must_use]
pub fn uses_custom_remote_cache_storage_template(template: &PodTemplateConfig) -> bool {
    let env = Value::Array(template.env.clone());
    let volume_mounts = Value::Array(template.volume_mounts.clone());
    let volumes = Value::Array(template.volumes.clone());
    uses_custom_remote_cache_storage(
        Some(&env),
        Some(&volume_mounts),
        Some(&volumes),
        Some(&template.extra_pod_spec),
    )
}

/// Cache-root defaults the operator supplies but does not own.
///
/// The values keep a `readOnlyRootFilesystem` pod working out of the box by
/// pointing at writable `emptyDir` volumes. A user may replace any of them, for
/// example to persist the dataset cache on a mounted volume: the user's entry
/// then wins and the default is not emitted.
const DEFAULT_CACHE_ENV: &[(&str, &str)] = &[
    (HF_HOME_ENV, KUBERNETES_DEFAULT_HF_HOME),
    ("AIPERF_CACHE_DIR", "/tmp/aiperf/cache"),
    ("AIPERF_DATASET_CACHE_DIR", "/tmp/aiperf/datasets"),
    (REMOTE_CACHE_ENV, REMOTE_CACHE_MOUNT_PATH),
];

/// Whether `name` is one of the overridable cache-root defaults.
///
/// These are the only names an authored `podTemplate.env` entry replaces in
/// place instead of being dropped. Direct mode applies the same rule, so a
/// user override behaves identically on both paths.
#[must_use]
pub fn is_cache_root_env_name(name: &str) -> bool {
    DEFAULT_CACHE_ENV
        .iter()
        .any(|(default, _)| *default == name)
}

/// The hardened container `securityContext` baseline, before user overrides.
#[must_use]
pub fn container_security_context_baseline() -> Value {
    json!({
        "runAsNonRoot": true,
        "runAsUser": 1000,
        "runAsGroup": 1000,
        "allowPrivilegeEscalation": false,
        "readOnlyRootFilesystem": true,
        "capabilities": {"drop": ["ALL"]},
        "seccompProfile": {"type": "RuntimeDefault"},
    })
}

/// `securityContext` keys a user override may not set to a weakening value.
const FORBIDDEN_SECURITY_CONTEXT_VALUES: &[(&str, ForbiddenValue)] = &[
    ("privileged", ForbiddenValue::Bool(true)),
    ("allowPrivilegeEscalation", ForbiddenValue::Bool(true)),
    ("runAsNonRoot", ForbiddenValue::Bool(false)),
    ("runAsUser", ForbiddenValue::Int(0)),
    ("runAsGroup", ForbiddenValue::Int(0)),
];

/// A value that weakens the hardened baseline for a given key.
enum ForbiddenValue {
    /// A boolean-forbidden key: any bool/int whose truthiness matches.
    Bool(bool),
    /// An integer-forbidden key: any non-bool number equal to the value.
    Int(i64),
}

/// Security-context keys in `value` set to a privilege-escalating value.
///
/// Mirrors the oracle's `privilege_escalating_keys`, including
/// its bool/int conflation guard: `privileged: 1` is still caught, while a
/// non-bool, non-int value is left to the API server's own type validation.
/// The int-forbidden keys compare with Python's `==`, which unites int and
/// float zero: `runAsUser: 0.0` and `-0.0` are offenders just as `0` is.
#[must_use]
pub fn privilege_escalating_keys(value: &Value) -> Vec<String> {
    let Some(map) = value.as_object() else {
        return Vec::new();
    };
    let mut offenders = Vec::new();
    for (key, forbidden) in FORBIDDEN_SECURITY_CONTEXT_VALUES {
        let Some(actual) = map.get(*key) else {
            continue;
        };
        let matches = match forbidden {
            ForbiddenValue::Bool(forbidden) => actual
                .as_bool()
                .or_else(|| python_int_truthiness(actual))
                .is_some_and(|truthy| truthy == *forbidden),
            // A JSON bool is not a number, so `as_f64` already excludes the
            // bool/int conflation Python guards against with `not
            // isinstance(actual, bool)`; int and float numbers compare equal
            // exactly as Python's `==` unites them.
            ForbiddenValue::Int(forbidden) => actual
                .as_f64()
                .is_some_and(|number| number == *forbidden as f64),
        };
        if matches {
            offenders.push((*key).to_owned());
        }
    }
    offenders.sort();
    offenders
}

/// Container `securityContext` with the hardened baseline and user overrides.
///
/// Overrides are merged per key over the baseline (`capabilities` is merged
/// shallowly so a user `add` keeps the baseline `drop: [ALL]`), except that
/// privilege-escalating keys are dropped unconditionally as defense in depth.
#[must_use]
pub fn build_security_context(pod_template: &PodTemplateConfig) -> Value {
    let mut context = container_security_context_baseline();
    let overrides = &pod_template.container_security_context;
    let Some(overrides) = overrides.as_object().filter(|map| !map.is_empty()) else {
        return context;
    };
    let escalating = privilege_escalating_keys(&Value::Object(overrides.clone()));

    if let Some(caps) = overrides.get("capabilities").and_then(Value::as_object) {
        let mut merged = context
            .get("capabilities")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        for (key, value) in caps {
            merged.insert(key.clone(), value.clone());
        }
        context["capabilities"] = Value::Object(merged);
    }

    let Some(context_map) = context.as_object_mut() else {
        return context;
    };
    for (key, value) in overrides {
        if key == "capabilities" || escalating.iter().any(|offender| offender == key) {
            continue;
        }
        context_map.insert(key.clone(), value.clone());
    }
    context
}

/// A `/healthz` probe using the shared health settings.
#[must_use]
pub fn build_health_probe(port: i64, path: &str, health: &HealthSettings) -> Value {
    json!({
        "httpGet": {"path": path, "port": port},
        "initialDelaySeconds": health.initial_delay_seconds,
        "periodSeconds": health.period_seconds,
        "timeoutSeconds": health.timeout_seconds,
        "failureThreshold": health.failure_threshold,
        "successThreshold": health.success_threshold,
    })
}

/// A startup probe with more lenient settings for slow-starting containers.
#[must_use]
pub fn build_startup_probe(port: i64, path: &str, health: &HealthSettings) -> Value {
    json!({
        "httpGet": {"path": path, "port": port},
        "initialDelaySeconds": 0,
        "periodSeconds": health.startup_period_seconds,
        "timeoutSeconds": health.timeout_seconds,
        "failureThreshold": health.startup_failure_threshold,
    })
}

/// Baseline and caller-provided mounts for one JobSet pod role.
///
/// Worker groups receive their resolved run envelope over the wire and must
/// not receive the Config-v2 ConfigMap, which can contain endpoint
/// credentials, so `include_config` is false for them.
#[must_use]
pub fn build_volume_mounts(
    pod_template: &PodTemplateConfig,
    include_config: bool,
    config_mount_path: &str,
) -> Vec<Value> {
    let mut mounts = Vec::new();
    if include_config {
        mounts.push(json!({
            "name": "config",
            "mountPath": config_mount_path,
            "readOnly": true,
        }));
    }
    mounts.push(json!({"name": "results", "mountPath": "/results"}));
    mounts.push(json!({"name": "tmp", "mountPath": "/tmp"}));
    let user_mounts_remote_cache = pod_template.volume_mounts.iter().any(|mount| {
        mount
            .get("mountPath")
            .and_then(Value::as_str)
            .is_some_and(|path| path.trim_end_matches('/') == REMOTE_CACHE_MOUNT_PATH)
    });
    if !user_mounts_remote_cache {
        let mount = if uses_custom_remote_cache_storage_template(pod_template) {
            // Custom storage is preprovisioned and must not require our private
            // subPath or an initializer that would mutate authored storage.
            json!({"name": REMOTE_CACHE_VOLUME_NAME, "mountPath": REMOTE_CACHE_MOUNT_PATH})
        } else {
            build_remote_cache_mount()
        };
        mounts.push(mount);
    }
    let credential_volumes = credential_volume_names(
        &pod_template.volumes,
        &pod_template.volume_mounts,
        &pod_template.env,
        &pod_template.init_containers,
    );
    mounts.extend(
        pod_template
            .volume_mounts
            .iter()
            .filter(|mount| {
                include_config
                    || mount
                        .get("name")
                        .and_then(Value::as_str)
                        .is_none_or(|name| !credential_volumes.contains(name))
            })
            .cloned(),
    );
    mounts
}

/// Validate final rendered storage after raw replacement and worker filtering.
///
/// `framework_volumes` is the pre-override builder output: required framework
/// names must remain explicit, and config/bootstrap authority sources cannot
/// change. This function never adds volumes or restores filtered credentials.
pub fn validate_pod_volume_coherence(
    pod_spec: &Value,
    framework_volumes: &[Value],
) -> Result<(), BuildError> {
    use std::collections::BTreeMap;

    let invalid = |reason| BuildError::InvalidPodVolumes { reason };
    let valid_name = |name: &str| {
        !name.is_empty()
            && name.len() <= 63
            && name
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
            && name.as_bytes()[0].is_ascii_alphanumeric()
            && name.as_bytes()[name.len() - 1].is_ascii_alphanumeric()
    };
    let volumes = match pod_spec.get("volumes") {
        None => &[][..],
        Some(value) => value
            .as_array()
            .map(Vec::as_slice)
            .ok_or_else(|| invalid("volumes must be an array"))?,
    };
    let mut by_name = BTreeMap::new();
    for volume in volumes {
        let name = volume
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| valid_name(name))
            .ok_or_else(|| invalid("every volume needs a DNS-label name"))?;
        if by_name.insert(name, volume).is_some() {
            return Err(invalid("volume names must be unique"));
        }
    }
    for field in ["containers", "initContainers"] {
        let containers = match pod_spec.get(field) {
            None => continue,
            Some(value) => value
                .as_array()
                .ok_or_else(|| invalid("containers must be arrays"))?,
        };
        for container in containers {
            let mounts = match container.get("volumeMounts") {
                None => &[][..],
                Some(value) => value
                    .as_array()
                    .map(Vec::as_slice)
                    .ok_or_else(|| invalid("volumeMounts must be an array"))?,
            };
            let default_cache = container
                .get("env")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .any(|entry| {
                    entry.get("name").and_then(Value::as_str) == Some(REMOTE_CACHE_ENV)
                        && entry.get("value").and_then(Value::as_str)
                            == Some(REMOTE_CACHE_MOUNT_PATH)
                });
            if default_cache
                && !mounts.iter().any(|mount| {
                    mount
                        .get("mountPath")
                        .and_then(Value::as_str)
                        .is_some_and(|path| {
                            let path = path.trim_end_matches('/');
                            !path.is_empty()
                                && (REMOTE_CACHE_MOUNT_PATH == path
                                    || REMOTE_CACHE_MOUNT_PATH
                                        .strip_prefix(path)
                                        .is_some_and(|tail| tail.starts_with('/')))
                        })
                })
            {
                return Err(BuildError::MissingPodVolume {
                    name: REMOTE_CACHE_VOLUME_NAME.to_owned(),
                });
            }
            for mount in mounts {
                let name = mount
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|name| valid_name(name))
                    .ok_or_else(|| invalid("every mount needs a DNS-label volume name"))?;
                if !by_name.contains_key(name) {
                    return Err(BuildError::MissingPodVolume {
                        name: name.to_owned(),
                    });
                }
            }
        }
    }
    for required in framework_volumes {
        let Some(name) = required.get("name").and_then(Value::as_str) else {
            continue;
        };
        let authority = matches!(
            name,
            "config"
                | "bootstrap-controller"
                | "bootstrap-controller-private"
                | "bootstrap-worker-group"
                | "bootstrap-worker-group-private"
        );
        if !authority && !matches!(name, "tmp" | "results" | REMOTE_CACHE_VOLUME_NAME) {
            continue;
        }
        let actual = by_name
            .get(name)
            .ok_or_else(|| BuildError::MissingPodVolume {
                name: name.to_owned(),
            })?;
        if authority && *actual != required {
            return Err(BuildError::ReplacedAuthorityVolume {
                name: name.to_owned(),
            });
        }
    }
    Ok(())
}

/// Whether a volume or mount carries dataset-only credential material and must
/// stay controller-only. TLS certificates and non-secret storage remain
/// available to workers. HF/Hugging Face token mounts qualify; AWS/IRSA mounts
/// are dual-use because workers also need them for endpoint SigV4 signing.
#[must_use]
pub fn volume_has_credential_material(volume: &Value, mounts: &[Value], env: &[Value]) -> bool {
    volume_has_credential_material_with_defaults(volume, mounts, env, true, false)
}

fn volume_has_credential_material_with_defaults(
    volume: &Value,
    mounts: &[Value],
    env: &[Value],
    inject_defaults: bool,
    has_unresolved_env_from: bool,
) -> bool {
    let name = volume.get("name").and_then(Value::as_str).unwrap_or("");
    let mount_paths = mounts
        .iter()
        .filter(|mount| mount.get("name").and_then(Value::as_str) == Some(name))
        .filter_map(|mount| mount.get("mountPath"))
        .filter_map(Value::as_str);
    let has_hf_secret = env.iter().any(|entry| {
        matches!(
            entry.get("name").and_then(Value::as_str),
            Some("HF_TOKEN" | "HUGGING_FACE_HUB_TOKEN")
        )
    });
    let projected_entries = || {
        env.iter().filter_map(|entry| {
            let name = entry.get("name").and_then(Value::as_str)?;
            Some(KubernetesEnvEntry {
                name,
                value: entry.get("value").and_then(Value::as_str),
                has_nonliteral_value: entry.get("valueFrom").is_some()
                    || entry.get("value").is_some_and(|value| !value.is_string()),
            })
        })
    };
    let mut credential_env = if inject_defaults {
        kubernetes_credential_env(projected_entries())
    } else {
        kubernetes_credential_env_without_defaults(projected_entries())
    };
    credential_env.path_env_is_static &= !has_unresolved_env_from;
    let is_secret_volume = volume.get("secret").is_some()
        || volume.get("csi").is_some()
        || volume
            .pointer("/projected/sources")
            .and_then(Value::as_array)
            .is_some_and(|sources| sources.iter().any(|source| source.get("secret").is_some()));
    if !credential_env.path_env_is_static
        && mount_paths.clone().next().is_some()
        && (is_secret_volume || volume.get("hostPath").is_some())
    {
        return true;
    }
    let env_values = credential_env.lookup();
    let default_env_values = credential_env.default_hf_lookup();
    let has_explicit_hf_path = env_values(HF_TOKEN_PATH_ENV).is_some_and(|path| !path.is_empty());
    let has_alternate_hf_token = has_hf_secret || has_explicit_hf_path;

    let mut credential_paths = Vec::new();
    if has_explicit_hf_path && let Some(path) = token_file_path_posix(&env_values) {
        credential_paths.push((path, false));
    }
    if let Some(path) = token_file_path_posix(&default_env_values) {
        credential_paths.push((path, true));
    }

    credential_paths
        .iter()
        .any(|(credential_path, is_default_hf)| {
            mount_paths.clone().any(|mount_path| {
                let mount_path = Path::new(mount_path);
                let exact_file = mount_path == credential_path.as_path();
                let parent_match = !exact_file && credential_path.starts_with(mount_path);
                let direct_default_parent = *is_default_hf
                    && credential_path
                        .parent()
                        .is_some_and(|parent| parent == mount_path);
                // Explicit HF credential files are controller-only at every ancestor.
                // For the synthesized default, withhold a direct HF_HOME mount when
                // no alternate token exists. Broader nonsecret ancestors remain
                // available for shared TLS/cache content; Secret/CSI ancestors stay
                // controller-only because their type establishes secret custody.
                let parent_ok = !*is_default_hf
                    || is_secret_volume
                    || (direct_default_parent && !has_alternate_hf_token);
                exact_file || parent_match && parent_ok
            })
        })
}

/// Classify credential volumes against each environment and the complete pod
/// mount set. Environment arrays remain separate so main and init entries keep
/// their own duplicate/default semantics, while a credential declared in one
/// container cannot escape custody merely because another container mounts it.
#[must_use]
pub fn credential_volume_names<'a>(
    volumes: &'a [Value],
    mounts: &[Value],
    env: &[Value],
    init_containers: &[Value],
) -> std::collections::BTreeSet<&'a str> {
    let mut all_mounts = mounts.to_vec();
    for container in init_containers {
        if let Some(container_mounts) = container.get("volumeMounts").and_then(Value::as_array) {
            all_mounts.extend(container_mounts.iter().cloned());
        }
    }
    volumes
        .iter()
        .filter(|volume| {
            volume_has_credential_material(volume, &all_mounts, env)
                || init_containers.iter().any(|container| {
                    let container_env = container
                        .get("env")
                        .and_then(Value::as_array)
                        .map_or(&[][..], Vec::as_slice);
                    let has_env_from = container
                        .get("envFrom")
                        .and_then(Value::as_array)
                        .is_some_and(|entries| !entries.is_empty());
                    volume_has_credential_material_with_defaults(
                        volume,
                        &all_mounts,
                        container_env,
                        false,
                        has_env_from,
                    )
                })
        })
        .filter_map(|volume| volume.get("name").and_then(Value::as_str))
        .collect()
}

/// Remove credential transport and file-credential entries from a worker
/// container. Secret-backed HF_TOKEN and HUGGING_FACE_HUB_TOKEN deliberately
/// remain available for gated tokenizer recovery.
pub fn filter_worker_credential_env(env: &mut Vec<Value>) {
    env.retain(|entry| {
        entry
            .get("name")
            .and_then(Value::as_str)
            .is_none_or(|name| {
                !matches!(
                    name,
                    "AIPERF_INJECTED_DATASET_URLS" | "AIPERF_INJECTED_SECRET_SLOTS"
                ) && !DATASET_CREDENTIAL_ENV_NAMES.contains(&name)
            })
    });
}

/// Apply worker credential custody to every environment source on a container.
/// Secret-backed `envFrom` entries are removed and ConfigMaps remain. Every
/// `envFrom` source also makes Secret/CSI/hostPath mounts fail closed during
/// volume classification because its keys are unavailable during rendering.
pub fn filter_worker_credential_container(container: &mut Value) {
    let container_name = container
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("<unnamed>")
        .to_owned();
    let env_before = container
        .get("env")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    let secret_env_from_before =
        container
            .get("envFrom")
            .and_then(Value::as_array)
            .map_or(0, |entries| {
                entries
                    .iter()
                    .filter(|entry| entry.get("secretRef").is_some())
                    .count()
            });
    if let Some(env) = container.get_mut("env").and_then(Value::as_array_mut) {
        filter_worker_credential_env(env);
    }
    if let Some(env_from) = container.get_mut("envFrom").and_then(Value::as_array_mut) {
        env_from.retain(|entry| entry.get("secretRef").is_none());
    }
    let removed_env = env_before
        - container
            .get("env")
            .and_then(Value::as_array)
            .map_or(0, Vec::len);
    let removed_secret_env_from = secret_env_from_before
        - container
            .get("envFrom")
            .and_then(Value::as_array)
            .map_or(0, |entries| {
                entries
                    .iter()
                    .filter(|entry| entry.get("secretRef").is_some())
                    .count()
            });
    if removed_env != 0 || removed_secret_env_from != 0 {
        tracing::warn!(
            container = %container_name,
            removed_env,
            removed_secret_env_from,
            "filtered credential environment from a worker init container"
        );
    }
}

/// Baseline and caller-provided volumes for one JobSet pod role.
#[must_use]
pub fn build_shared_volumes(
    jobset_name: &str,
    pod_template: &PodTemplateConfig,
    include_config: bool,
) -> Vec<Value> {
    let mut volumes = Vec::new();
    if include_config {
        volumes.push(json!({
            "name": "config",
            "configMap": {"name": format!("{jobset_name}-config")},
        }));
    }
    volumes.push(json!({"name": "results", "emptyDir": {}}));
    volumes.push(json!({"name": "tmp", "emptyDir": {}}));
    if !pod_template
        .volumes
        .iter()
        .any(|volume| volume.get("name").and_then(Value::as_str) == Some(REMOTE_CACHE_VOLUME_NAME))
    {
        volumes.push(build_remote_cache_volume());
    }
    let credential_volumes = credential_volume_names(
        &pod_template.volumes,
        &pod_template.volume_mounts,
        &pod_template.env,
        &pod_template.init_containers,
    );
    volumes.extend(
        pod_template
            .volumes
            .iter()
            .filter(|volume| {
                include_config
                    || volume
                        .get("name")
                        .and_then(Value::as_str)
                        .is_none_or(|name| !credential_volumes.contains(name))
            })
            .cloned(),
    );
    volumes
}

/// Arguments for the native `aiperf controller` command.
#[must_use]
pub fn build_controller_container_args(config_mount_path: &str) -> Vec<String> {
    vec![
        "controller".to_owned(),
        "--benchmark-run".to_owned(),
        format!("{config_mount_path}/run_config.json"),
    ]
}

/// Arguments for the native `aiperf worker-group` command.
///
/// The worker group reads no config; it fetches its sliced envelope over the
/// wire using environment alone.
#[must_use]
pub fn build_worker_group_container_args() -> Vec<String> {
    vec!["worker-group".to_owned()]
}

/// The operator's default cache-root env entries.
pub fn default_cache_env() -> Vec<Value> {
    DEFAULT_CACHE_ENV
        .iter()
        .map(|(name, value)| json!({"name": name, "value": value}))
        .collect()
}

/// Append the pod template's env entries.
///
/// Operator-owned wiring in [`RESERVED_ENV_NAMES`] is dropped with a warning:
/// the operator reconciles against the value it wrote, so a user override
/// would desynchronize the two sides. An operator-provided default in
/// [`DEFAULT_CACHE_ENV`] is replaced in place, so the user's entry wins while
/// the emitted list still carries exactly one entry per name. Any other entry
/// is appended verbatim; a non-object entry has no name and is kept, matching
/// the Python filter.
fn extend_with_user_env(env: &mut Vec<Value>, pod_template: &PodTemplateConfig) {
    for item in &pod_template.env {
        let Some(name) = item.get("name").and_then(Value::as_str) else {
            env.push(item.clone());
            continue;
        };
        if is_reserved_env_name(name) {
            tracing::warn!(
                env_var = name,
                "ignoring podTemplate.env entry for an operator-owned variable"
            );
            continue;
        }
        if is_cache_root_env_name(name) {
            match env
                .iter_mut()
                .find(|existing| existing.get("name").and_then(Value::as_str) == Some(name))
            {
                Some(slot) => *slot = item.clone(),
                None => env.push(item.clone()),
            }
            continue;
        }
        env.push(item.clone());
    }
}

/// Add the remote-download allowance to registration and dataset-startup waits.
///
/// The native controller downloads before its distributed engine accepts
/// connections and registrations, and workers may then wait for the prepared
/// corpus. CONNECT, REGISTER and dataset waits cover the same download window.
pub fn apply_remote_dataset_startup_budget(env: &mut Vec<Value>, health: &HealthSettings) {
    let budget = health.dataset_download_startup_budget_seconds;
    for (name, value) in [
        (
            CONNECT_TIMEOUT_ENV,
            (DEFAULT_REGISTRATION_TIMEOUT_SECONDS + budget).to_string(),
        ),
        (
            REGISTRATION_TIMEOUT_ENV,
            (DEFAULT_REGISTRATION_TIMEOUT_SECONDS + budget).to_string(),
        ),
        (DATASET_DOWNLOAD_STARTUP_BUDGET_ENV, budget.to_string()),
    ] {
        if let Some(existing) = env
            .iter_mut()
            .find(|entry| entry.get("name").and_then(Value::as_str) == Some(name))
        {
            *existing = json!({"name": name, "value": value});
        } else {
            env.push(json!({"name": name, "value": value}));
        }
    }
}

/// Environment for the native `aiperf controller` container.
///
/// `api_service_port` is the operator's resolved controller API port. The
/// controller role binds it, the controller Pod carries it as the
/// `prometheus.io/port` annotation, and the operator dials it for progress and
/// completion, so the value must reach the container rather than being
/// re-derived there from a hardcoded default.
#[must_use]
pub fn build_controller_container_env_vars(
    job_id: &str,
    namespace: &str,
    pod_template: &PodTemplateConfig,
    api_service_port: i64,
) -> Vec<Value> {
    let mut env = vec![
        json!({"name": "AIPERF_JOB_ID", "value": job_id}),
        json!({"name": "AIPERF_NAMESPACE", "value": namespace}),
        json!({"name": DISTRIBUTED_LAUNCHER_ENV, "value": DISTRIBUTED_LAUNCHER_K8S}),
        json!({"name": CONTROLLER_PORT_ENV, "value": DEFAULT_CONTROLLER_PORT.to_string()}),
        json!({"name": API_SERVICE_PORT_ENV, "value": api_service_port.to_string()}),
        json!({"name": PRIVATE_BOOTSTRAP_FILE_ENV, "value": BOOTSTRAP_MOUNT_PATH}),
    ];
    env.extend(default_cache_env());
    extend_with_user_env(&mut env, pod_template);
    env
}

/// Environment for the native `aiperf worker-group` container.
///
/// `AIPERF_WORKER_GROUP_ID` comes from the JobSet job-index field ref: one
/// worker-group pod per JobSet replica, so the replica index *is* the
/// worker-group id with no extra indirection.
#[must_use]
pub fn build_worker_group_container_env_vars(
    job_id: &str,
    namespace: &str,
    pod_template: &PodTemplateConfig,
    controller_dns: &str,
    worker_group_count: i64,
) -> Vec<Value> {
    let mut env = vec![
        json!({"name": "AIPERF_JOB_ID", "value": job_id}),
        json!({"name": "AIPERF_NAMESPACE", "value": namespace}),
        json!({"name": DISTRIBUTED_LAUNCHER_ENV, "value": DISTRIBUTED_LAUNCHER_K8S}),
        json!({
            "name": WORKER_GROUP_ID_ENV,
            "valueFrom": {
                "fieldRef": {
                    "fieldPath": "metadata.labels['jobset.sigs.k8s.io/job-index']",
                }
            },
        }),
        json!({"name": WORKER_GROUP_COUNT_ENV, "value": worker_group_count.to_string()}),
        json!({
            "name": DISTRIBUTED_CONTROLLER_ADDR_ENV,
            "value": format!("tcp://{controller_dns}:{DEFAULT_CONTROLLER_PORT}"),
        }),
        json!({"name": PRIVATE_BOOTSTRAP_FILE_ENV, "value": BOOTSTRAP_MOUNT_PATH}),
    ];
    env.extend(default_cache_env());
    extend_with_user_env(&mut env, pod_template);
    filter_worker_credential_env(&mut env);
    env
}

/// The pod volume projecting one role's bootstrap Secret.
///
/// The projection is read only by the bootstrap-copy init container, which
/// must be able to read it as the pod's (non-root) UID. A Secret volume file is
/// owned by `root` (or `root:<fsGroup>` when the pod sets `fsGroup`), so an
/// exact-0600 projection is unreadable by a non-root init container; the
/// source uses [`BOOTSTRAP_SOURCE_MODE`] instead. The volume is mounted only in
/// that init container, so no other container can reach the raw Secret, and the
/// init container installs the private copy at exact [`BOOTSTRAP_PRIVATE_MODE`]
/// for the native reader. An exact-0600 projection would also be defeated
/// whenever the pod sets `fsGroup`, because the kubelet ORs a group-read bit
/// into every Secret volume file.
#[must_use]
pub fn build_bootstrap_volume(volume_name: &str, secret_name: &str, key: &str) -> Value {
    json!({
        "name": volume_name,
        "secret": {
            "secretName": secret_name,
            "defaultMode": BOOTSTRAP_SOURCE_MODE,
            "items": [{"key": key, "path": BOOTSTRAP_FILE_NAME}],
        },
    })
}

/// The read-only volume mount exposing a role's bootstrap bundle.
///
/// `sub_path`/`sub_path_expr`, when given, select a single key out of the
/// mounted Secret via Kubernetes `subPath`/`subPathExpr`, so the kubelet
/// bind-mounts only that one file as a plain regular file. This matters beyond
/// scoping which keys a container can see: the native reader opens the role
/// security file with `O_NOFOLLOW`, which fails against the whole-Secret
/// symlink layout.
///
/// # Errors
///
/// Returns [`BuildError::MutuallyExclusiveSubPath`] when both `sub_path` and
/// `sub_path_expr` are supplied.
pub fn build_bootstrap_volume_mount(
    volume_name: &str,
    sub_path: Option<&str>,
    sub_path_expr: Option<&str>,
    mount_path: &str,
) -> Result<Value, BuildError> {
    if sub_path.is_some() && sub_path_expr.is_some() {
        return Err(BuildError::MutuallyExclusiveSubPath);
    }
    let mut mount = Map::new();
    mount.insert("name".to_owned(), Value::String(volume_name.to_owned()));
    mount.insert("mountPath".to_owned(), Value::String(mount_path.to_owned()));
    mount.insert("readOnly".to_owned(), Value::Bool(true));
    if let Some(sub_path) = sub_path {
        mount.insert("subPath".to_owned(), Value::String(sub_path.to_owned()));
    }
    if let Some(sub_path_expr) = sub_path_expr {
        mount.insert(
            "subPathExpr".to_owned(),
            Value::String(sub_path_expr.to_owned()),
        );
    }
    Ok(Value::Object(mount))
}

/// Name of the `emptyDir` the mode-fix init container writes into.
#[must_use]
pub fn bootstrap_private_volume_name(secret_volume_name: &str) -> String {
    format!("{secret_volume_name}-private")
}

/// The `emptyDir` volume backing the private, exact-0600 bootstrap copy.
#[must_use]
pub fn build_bootstrap_private_volume(secret_volume_name: &str) -> Value {
    json!({
        "name": bootstrap_private_volume_name(secret_volume_name),
        "emptyDir": {},
    })
}

/// Main-container mount of the private copy, at [`BOOTSTRAP_MOUNT_PATH`].
///
/// The main container never mounts the raw, kubelet-managed Secret file.
#[must_use]
pub fn build_bootstrap_private_volume_mount(secret_volume_name: &str) -> Value {
    json!({
        "name": bootstrap_private_volume_name(secret_volume_name),
        "mountPath": BOOTSTRAP_MOUNT_PATH,
        "subPath": BOOTSTRAP_FILE_NAME,
        "readOnly": true,
    })
}

/// The init container that copies the Secret file into a private `emptyDir`
/// at exact mode 0600.
///
/// `install -m 600` both copies and sets the mode as one atomic step, owned by
/// whichever UID this init container runs as — the same UID the main container
/// reads the copy as. The source projection is readable by that UID (see
/// [`build_bootstrap_volume`]), while the copy the native reader opens stays
/// exactly [`BOOTSTRAP_PRIVATE_MODE`].
///
/// The argument list is a direct projection of the Python builder's keyword
/// arguments, so it is kept flat rather than bundled into a params struct.
#[allow(clippy::too_many_arguments)]
pub fn build_bootstrap_copy_init_container(
    name: &str,
    image: &str,
    image_pull_policy: Option<&str>,
    secret_volume_name: &str,
    source_sub_path: Option<&str>,
    source_sub_path_expr: Option<&str>,
    env: &[Value],
    security_context: Option<&Value>,
) -> Result<Value, BuildError> {
    let source_mount = build_bootstrap_volume_mount(
        secret_volume_name,
        source_sub_path,
        source_sub_path_expr,
        BOOTSTRAP_COPY_SOURCE_MOUNT_PATH,
    )?;
    let mut container = Map::new();
    container.insert("name".to_owned(), Value::String(name.to_owned()));
    container.insert("image".to_owned(), Value::String(image.to_owned()));
    if let Some(policy) = image_pull_policy {
        container.insert(
            "imagePullPolicy".to_owned(),
            Value::String(policy.to_owned()),
        );
    }
    container.insert(
        "command".to_owned(),
        json!([
            "sh",
            "-c",
            format!(
                "install -m {BOOTSTRAP_PRIVATE_MODE:o} {BOOTSTRAP_COPY_SOURCE_MOUNT_PATH} \
                 {BOOTSTRAP_COPY_DEST_DIR}/{BOOTSTRAP_FILE_NAME}"
            ),
        ]),
    );
    container.insert("env".to_owned(), Value::Array(env.to_vec()));
    if let Some(context) = security_context {
        container.insert("securityContext".to_owned(), context.clone());
    }
    container.insert(
        "volumeMounts".to_owned(),
        json!([
            source_mount,
            {
                "name": bootstrap_private_volume_name(secret_volume_name),
                "mountPath": BOOTSTRAP_COPY_DEST_DIR,
                "readOnly": false,
            },
        ]),
    );
    Ok(Value::Object(container))
}

/// The bootstrap-copy init container's security context.
///
/// Same hardened baseline as the main containers, minus
/// `readOnlyRootFilesystem`: this container's whole job is to write the
/// private, exact-0600 copy.
#[must_use]
pub fn bootstrap_copy_security_context(pod_template: &PodTemplateConfig) -> Value {
    let context = build_security_context(pod_template);
    let Some(map) = context.as_object() else {
        return context;
    };
    Value::Object(
        map.iter()
            .filter(|(key, _)| key.as_str() != "readOnlyRootFilesystem")
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn remote_cache_initializer_is_owned_private_idempotent_and_rejects_symlinks() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};
        let root = tempfile::tempdir().unwrap();
        let volume = root.path().join("emptydir");
        std::fs::create_dir(&volume).unwrap();
        std::fs::set_permissions(&volume, std::fs::Permissions::from_mode(0o2777)).unwrap();
        let private = volume.join("private");
        let init = build_remote_cache_init_container(
            "image",
            None,
            &container_security_context_baseline(),
        );
        let command = init["command"].as_array().unwrap();
        let run = || {
            std::process::Command::new(command[0].as_str().unwrap())
                .arg(command[1].as_str().unwrap())
                .arg(command[2].as_str().unwrap())
                .arg("remote-cache-test")
                .arg(&private)
                .status()
                .unwrap()
        };
        assert!(run().success());
        assert!(
            run().success(),
            "init retries keep the same trusted directory"
        );
        let metadata = std::fs::metadata(&private).unwrap();
        assert_eq!(metadata.permissions().mode() & 0o777, 0o700);
        assert_eq!(metadata.uid(), std::fs::metadata(&volume).unwrap().uid());
        assert_eq!(build_remote_cache_mount()["subPath"], "private");
        assert!(!REMOTE_CACHE_MOUNT_PATH.starts_with("/tmp/"));
        std::fs::remove_dir(&private).unwrap();
        let victim = root.path().join("victim");
        std::fs::create_dir(&victim).unwrap();
        std::fs::set_permissions(&victim, std::fs::Permissions::from_mode(0o755)).unwrap();
        symlink(&victim, &private).unwrap();
        assert!(
            !run().success(),
            "must not follow a planted cache root symlink"
        );
        assert_eq!(
            std::fs::metadata(&victim).unwrap().permissions().mode() & 0o777,
            0o755
        );
    }

    #[test]
    fn final_volume_validation_rejects_dangling_main_init_and_required_storage() {
        for field in ["containers", "initContainers"] {
            let mut pod = json!({"volumes": []});
            pod[field] =
                json!([{"volumeMounts": [{"name": "missing-cache", "mountPath": "/cache"}]}]);
            assert_eq!(
                validate_pod_volume_coherence(&pod, &[]).unwrap_err(),
                BuildError::MissingPodVolume {
                    name: "missing-cache".to_owned()
                }
            );
        }
        let pod = json!({"volumes": [], "containers": [{"env": [
            {"name": REMOTE_CACHE_ENV, "value": REMOTE_CACHE_MOUNT_PATH}
        ]}]});
        assert_eq!(
            validate_pod_volume_coherence(&pod, &[]).unwrap_err(),
            BuildError::MissingPodVolume {
                name: REMOTE_CACHE_VOLUME_NAME.to_owned()
            }
        );
        let required =
            vec![json!({"name": "bootstrap-worker-group", "secret": {"secretName": "expected"}})];
        let altered = json!({"volumes": [{"name": "bootstrap-worker-group", "emptyDir": {}}]});
        assert!(matches!(
            validate_pod_volume_coherence(&altered, &required),
            Err(BuildError::ReplacedAuthorityVolume { .. })
        ));
        let duplicate =
            json!({"volumes": [{"name": "tmp", "emptyDir": {}}, {"name": "tmp", "emptyDir": {}}]});
        assert!(matches!(
            validate_pod_volume_coherence(&duplicate, &[]),
            Err(BuildError::InvalidPodVolumes { .. })
        ));
        let replacement = json!({"volumes": [{"name": "tmp", "emptyDir": {"medium": "Memory"}}]});
        validate_pod_volume_coherence(&replacement, &[json!({"name": "tmp", "emptyDir": {}})])
            .unwrap();
    }

    #[test]
    fn removed_typed_cache_volume_does_not_select_custom_effective_storage() {
        let typed = json!([{"name": REMOTE_CACHE_VOLUME_NAME, "persistentVolumeClaim": {"claimName": "removed"}}]);
        for extra in [
            json!({"volumes": []}),
            json!({"volumes": [{"name": "other", "emptyDir": {}}]}),
        ] {
            assert!(!uses_custom_remote_cache_storage(
                None,
                None,
                Some(&typed),
                Some(&extra)
            ));
        }
        assert!(uses_custom_remote_cache_storage(
            None,
            None,
            Some(&typed),
            None
        ));
        assert!(uses_custom_remote_cache_storage(
            None,
            None,
            None,
            Some(&json!({"volumes": [{"name": REMOTE_CACHE_VOLUME_NAME, "emptyDir": {}}]}))
        ));
    }

    #[test]
    fn worker_credential_filter_removes_only_dataset_transport() {
        let names = [
            "OPENAI_API_KEY",
            "AIPERF_INJECTED_API_KEY",
            "AIPERF_INJECTED_HEADERS",
            "AIPERF_INJECTED_ENDPOINT_URLS",
            "AIPERF_INJECTED_PROXY_URL",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AIPERF_INJECTED_DATASET_URLS",
            "AIPERF_INJECTED_SECRET_SLOTS",
        ];
        let mut env = names
            .iter()
            .map(|name| json!({"name": name, "valueFrom": {"secretKeyRef": {"name": "credentials", "key": "value"}}}))
            .collect::<Vec<_>>();
        filter_worker_credential_env(&mut env);
        let retained = env
            .iter()
            .filter_map(|entry| entry.get("name").and_then(Value::as_str))
            .collect::<std::collections::BTreeSet<_>>();
        for endpoint in &names[..7] {
            assert!(
                retained.contains(endpoint),
                "endpoint credential {endpoint} must reach the worker"
            );
        }
        for dataset in &names[7..] {
            assert!(
                !retained.contains(dataset),
                "dataset credential {dataset} must stay controller-only"
            );
        }
    }

    #[test]
    fn privilege_escalating_keys_catch_bool_and_int_forms() {
        assert_eq!(
            privilege_escalating_keys(&json!({"privileged": true})),
            vec!["privileged".to_owned()]
        );
        assert_eq!(
            privilege_escalating_keys(&json!({"privileged": 1})),
            vec!["privileged".to_owned()]
        );
        assert_eq!(
            privilege_escalating_keys(&json!({"runAsUser": 0})),
            vec!["runAsUser".to_owned()]
        );
        // A boolean for an int-forbidden key is left to API-server validation.
        assert!(privilege_escalating_keys(&json!({"runAsUser": false})).is_empty());
        // A non-escalating value is not an offender.
        assert!(privilege_escalating_keys(&json!({"runAsUser": 1000})).is_empty());
        assert!(privilege_escalating_keys(&json!({"privileged": false})).is_empty());
    }

    #[test]
    fn privilege_escalating_keys_match_pythons_numeric_conflation() {
        // Python compares int-forbidden keys with `==`, which unites int and
        // float zero: `0.0 == 0` and `-0.0 == 0` are both True.
        assert_eq!(
            privilege_escalating_keys(&json!({"runAsUser": 0.0})),
            vec!["runAsUser".to_owned()]
        );
        assert_eq!(
            privilege_escalating_keys(&json!({"runAsGroup": -0.0})),
            vec!["runAsGroup".to_owned()]
        );
        // Python's arbitrary-precision ints flag a bool-forbidden key set to
        // any non-zero integer, including one above i64::MAX that serde_json
        // stores as u64.
        assert_eq!(
            privilege_escalating_keys(&json!({"privileged": 9223372036854776000_u64})),
            vec!["privileged".to_owned()]
        );
        // Floats are not Python ints: `isinstance(actual, (bool, int))` is
        // False for `1.0`, so a bool-forbidden key set to a float is left to
        // the API server's own type validation.
        assert!(privilege_escalating_keys(&json!({"privileged": 1.0})).is_empty());
        // A non-zero float is not the forbidden zero.
        assert!(privilege_escalating_keys(&json!({"runAsUser": 0.5})).is_empty());
        // Strings are never conflated with numbers.
        assert!(privilege_escalating_keys(&json!({"runAsUser": "0"})).is_empty());
        assert!(privilege_escalating_keys(&json!({"privileged": "true"})).is_empty());
    }

    #[test]
    fn security_context_merges_capabilities_and_drops_escalating_keys() {
        let template = PodTemplateConfig::from_value(&json!({
            "containerSecurityContext": {
                "capabilities": {"add": ["SYS_ADMIN"]},
                "runAsUser": 1500,
                "privileged": true,
            }
        }));
        let context = build_security_context(&template);
        assert_eq!(context["runAsUser"], json!(1500));
        assert_eq!(
            context["capabilities"],
            json!({"drop": ["ALL"], "add": ["SYS_ADMIN"]})
        );
        // The escalating key is dropped, not merged.
        assert!(context.get("privileged").is_none());
    }

    #[test]
    fn bootstrap_volume_mount_rejects_both_sub_path_forms() {
        assert_eq!(
            build_bootstrap_volume_mount("v", Some("a"), Some("b"), "/m"),
            Err(BuildError::MutuallyExclusiveSubPath)
        );
    }

    /// The single env entry named `name`, asserting the name appears once.
    fn single_env_value(env: &[Value], name: &str) -> Value {
        let matches: Vec<&Value> = env
            .iter()
            .filter(|item| item.get("name").and_then(Value::as_str) == Some(name))
            .collect();
        assert_eq!(matches.len(), 1, "{name} must appear exactly once");
        matches[0].clone()
    }

    /// A non-root pod must be able to read the source projection. The file is
    /// owned by `root` (or `root:<fsGroup>`), so only a world-read bit makes it
    /// readable for every possible `runAsUser`.
    #[test]
    fn non_root_pod_reads_the_bootstrap_source_projection() {
        let template = PodTemplateConfig::from_value(&json!({
            "containerSecurityContext": {"runAsUser": 1000, "runAsGroup": 1000},
        }));
        let context = bootstrap_copy_security_context(&template);
        assert_eq!(context["runAsUser"], json!(1000));

        let volume = build_bootstrap_volume("bootstrap-controller", "secret", "controller");
        let mode = volume["secret"]["defaultMode"]
            .as_i64()
            .expect("defaultMode is an integer");
        assert_eq!(mode, BOOTSTRAP_SOURCE_MODE);
        assert_ne!(
            mode & 0o004,
            0,
            "a root-owned Secret file is readable by a non-root uid only with world-read: {mode:o}"
        );
    }

    /// The private copy the native reader opens stays exactly 0600, owned by
    /// the init container's UID — the same UID the main container reads it as.
    #[test]
    fn bootstrap_copy_destination_stays_exact_0600() {
        assert_eq!(BOOTSTRAP_PRIVATE_MODE, 0o600);
        let template = PodTemplateConfig::from_value(&json!({
            "containerSecurityContext": {"runAsUser": 1000},
        }));
        let init = build_bootstrap_copy_init_container(
            "bootstrap-controller-copy",
            "img:1",
            None,
            "bootstrap-controller",
            Some(BOOTSTRAP_FILE_NAME),
            None,
            &[],
            Some(&bootstrap_copy_security_context(&template)),
        )
        .expect("valid init container");
        assert_eq!(
            init["command"],
            json!([
                "sh",
                "-c",
                "install -m 600 /run/aiperf/bootstrap-secret-src /run/aiperf/bootstrap-private/bootstrap"
            ])
        );
        let dest = init["volumeMounts"]
            .as_array()
            .expect("volumeMounts")
            .iter()
            .find(|mount| mount["name"] == "bootstrap-controller-private")
            .expect("private destination mount");
        assert_eq!(dest["mountPath"], json!(BOOTSTRAP_COPY_DEST_DIR));
        assert_eq!(dest["readOnly"], json!(false));
    }

    /// The default (root reference image) template keeps the same source mode
    /// and the same exact-0600 destination as a non-root override.
    #[test]
    fn root_and_non_root_templates_share_the_bootstrap_modes() {
        let root = PodTemplateConfig::default();
        let non_root = PodTemplateConfig::from_value(&json!({
            "containerSecurityContext": {"runAsUser": 1500, "runAsGroup": 1500},
        }));
        for template in [&root, &non_root] {
            let volume = build_bootstrap_volume("bootstrap-worker-group", "secret", "worker");
            assert_eq!(
                volume["secret"]["defaultMode"],
                json!(BOOTSTRAP_SOURCE_MODE)
            );
            let init = build_bootstrap_copy_init_container(
                "bootstrap-worker-group-copy",
                "img:1",
                None,
                "bootstrap-worker-group",
                Some(BOOTSTRAP_FILE_NAME),
                None,
                &[],
                Some(&bootstrap_copy_security_context(template)),
            )
            .expect("valid init container");
            assert_eq!(
                init["command"][2],
                json!(
                    "install -m 600 /run/aiperf/bootstrap-secret-src \
                     /run/aiperf/bootstrap-private/bootstrap"
                )
            );
        }
    }

    #[test]
    fn reserved_env_names_are_dropped() {
        let template = PodTemplateConfig::from_value(&json!({
            "env": [
                {"name": "FOO", "value": "bar"},
                {"name": "AIPERF_JOB_ID", "value": "nope"},
            ]
        }));
        let env = build_controller_container_env_vars("bench", "ns", &template, 9090);
        let names: Vec<&str> = env
            .iter()
            .filter_map(|item| item.get("name").and_then(Value::as_str))
            .collect();
        assert!(names.contains(&"FOO"));
        // The operator's own value survives; the user's is dropped.
        assert_eq!(
            single_env_value(&env, "AIPERF_JOB_ID"),
            json!({"name": "AIPERF_JOB_ID", "value": "bench"})
        );
    }

    #[test]
    fn dataset_only_hf_path_stays_controller_while_sigv4_credentials_reach_workers() {
        let template = PodTemplateConfig::from_value(&json!({
            "env": [
                {"name": "HF_TOKEN", "valueFrom": {"secretKeyRef": {"name": "hf", "key": "token"}}},
                {"name": "AWS_ACCESS_KEY_ID", "valueFrom": {"secretKeyRef": {"name": "aws", "key": "id"}}},
                {"name": "AWS_SECRET_ACCESS_KEY", "valueFrom": {"secretKeyRef": {"name": "aws", "key": "secret"}}},
                {"name": "AWS_SESSION_TOKEN", "valueFrom": {"secretKeyRef": {"name": "aws", "key": "session"}}},
                {"name": "HF_TOKEN_PATH", "value": "/mnt/hf/token"},
                {"name": "AWS_ROLE_ARN", "value": "arn:aws:iam::123456789012:role/reader"},
                {"name": "AWS_WEB_IDENTITY_TOKEN_FILE", "value": "/mnt/irsa/token"},
                {"name": "AWS_PROFILE", "value": "reader"},
                {"name": "AWS_SHARED_CREDENTIALS_FILE", "value": "/mnt/aws/credentials"},
                {"name": "AWS_CONFIG_FILE", "value": "/mnt/aws/config"},
                {"name": "HF_HOME", "value": "/mnt/cache/hf"},
                {"name": "AWS_REGION", "value": "us-east-1"},
            ]
        }));
        let controller = build_controller_container_env_vars("bench", "ns", &template, 9090);
        let worker = build_worker_group_container_env_vars("bench", "ns", &template, "ctrl", 2);
        assert!(worker.iter().any(|entry| entry["name"] == "HF_TOKEN"));
        assert!(
            controller
                .iter()
                .any(|entry| entry["name"] == "HF_TOKEN_PATH")
        );
        assert!(!worker.iter().any(|entry| entry["name"] == "HF_TOKEN_PATH"));
        for name in [
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN",
            "AWS_ROLE_ARN",
            "AWS_WEB_IDENTITY_TOKEN_FILE",
            "AWS_PROFILE",
            "AWS_SHARED_CREDENTIALS_FILE",
            "AWS_CONFIG_FILE",
            "AWS_REGION",
        ] {
            assert!(controller.iter().any(|entry| entry["name"] == name));
            assert!(
                worker.iter().any(|entry| entry["name"] == name),
                "{name} is required for endpoint SigV4 signing on workers"
            );
        }
        assert!(worker.iter().any(|entry| entry["name"] == "HF_HOME"));
    }

    #[test]
    fn hf_token_volumes_stay_off_workers_while_aws_sigv4_mounts_remain() {
        let template = PodTemplateConfig::from_value(&json!({
            "env": [
                {"name": "HF_TOKEN_PATH", "value": "/mnt/hf-secret"},
                {"name": "AWS_WEB_IDENTITY_TOKEN_FILE", "value": "/mnt/hf-host"},
                {"name": "AWS_CONFIG_FILE", "value": "/mnt/hf-csi"},
                {"name": "AWS_SHARED_CREDENTIALS_FILE", "value": "/mnt/init-only-hf"},
                {"name": "AWS_PROFILE", "value": "reader"},
                {"name": "HOME", "value": "/home/user"},
            ],
            "volumes": [
                {"name": "hf-secret", "secret": {"secretName": "hf"}},
                {"name": "hf-host", "hostPath": {"path": "/srv/hf"}},
                {"name": "hf-csi", "csi": {"driver": "token.example"}},
                {"name": "public-config", "configMap": {"name": "public"}},
                {"name": "scratch", "emptyDir": {}},
                {"name": "hf-cache", "hostPath": {"path": "/tmp/aiperf/hf_home"}},
                {"name": "init-only-hf", "secret": {"secretName": "init-hf"}},
                {"name": "profile-host", "hostPath": {"path": "/home/user/.aws"}},
                {"name": "profile-csi", "csi": {"driver": "token.example"}},
                {"name": "landed", "persistentVolumeClaim": {"claimName": "landed"}},
            ],
            "initContainers": [{
                "name": "init-only",
                "volumeMounts": [{"name": "init-only-hf", "mountPath": "/mnt/init-only-hf"}]
            }],
            "volumeMounts": [
                {"name": "hf-secret", "mountPath": "/mnt/hf-secret"},
                {"name": "hf-host", "mountPath": "/mnt/hf-host"},
                {"name": "hf-csi", "mountPath": "/mnt/hf-csi"},
                {"name": "public-config", "mountPath": "/mnt/public"},
                {"name": "scratch", "mountPath": "/mnt/scratch"},
                {"name": "hf-cache", "mountPath": "/tmp/aiperf/hf_home"},
                {"name": "profile-host", "mountPath": "/home/user/.aws"},
                {"name": "profile-csi", "mountPath": "/home/user/.aws"},
                {"name": "landed", "mountPath": "/mnt/landed"},
            ],
        }));
        let controller = build_shared_volumes("bench", &template, true);
        let worker = build_shared_volumes("bench", &template, false);
        assert!(
            controller
                .iter()
                .any(|volume| volume["name"] == "hf-secret")
        );
        assert!(!worker.iter().any(|volume| volume["name"] == "hf-secret"));
        for name in [
            "hf-host",
            "hf-csi",
            "init-only-hf",
            "profile-host",
            "profile-csi",
            "public-config",
            "scratch",
            "landed",
            "hf-cache",
        ] {
            assert!(
                worker.iter().any(|volume| volume["name"] == name),
                "{name} must remain available for endpoint SigV4 or shared content"
            );
        }
        let mounts = build_volume_mounts(&template, false, "/unused");
        assert!(!mounts.iter().any(|mount| mount["name"] == "hf-secret"));
        // Only the authored init container mounts this volume; workload
        // container mounts render the template's own volumeMounts.
        assert!(!mounts.iter().any(|mount| mount["name"] == "init-only-hf"));
        for name in [
            "hf-host",
            "hf-csi",
            "profile-host",
            "profile-csi",
            "public-config",
            "scratch",
            "landed",
            "hf-cache",
        ] {
            assert!(mounts.iter().any(|mount| mount["name"] == name));
        }
    }

    #[test]
    fn aws_profile_defaults_keep_endpoint_signing_mounts_on_workers() {
        let template = PodTemplateConfig::from_value(&json!({
            "env": [{"name": "AWS_PROFILE", "value": "reader"}],
            "volumes": [
                {"name": "profile-host", "hostPath": {"path": "/app/.aws"}},
                {"name": "profile-csi", "csi": {"driver": "token.example"}},
            ],
            "volumeMounts": [
                {"name": "profile-host", "mountPath": "/app/.aws"},
                {"name": "profile-csi", "mountPath": "/app/.aws"},
            ],
        }));
        let controller = build_shared_volumes("bench", &template, true);
        let worker = build_shared_volumes("bench", &template, false);
        for name in ["profile-host", "profile-csi"] {
            assert!(controller.iter().any(|volume| volume["name"] == name));
            assert!(worker.iter().any(|volume| volume["name"] == name));
        }
        let mounts = build_volume_mounts(&template, false, "/unused");
        for name in ["profile-host", "profile-csi"] {
            assert!(mounts.iter().any(|mount| mount["name"] == name));
        }
    }

    #[test]
    fn default_hf_token_parents_stay_controller_only_without_an_alternate_token() {
        let template = PodTemplateConfig::from_value(&json!({
            "volumes": [
                {"name": "hf-host", "hostPath": {"path": "/tmp/aiperf/hf_home"}},
                {"name": "hf-pvc", "persistentVolumeClaim": {"claimName": "hf"}},
                {"name": "hf-empty", "emptyDir": {}},
                {"name": "hf-secret", "secret": {"secretName": "hf"}},
                {"name": "hf-csi", "csi": {"driver": "secrets-store.csi.k8s.io"}},
            ],
            "volumeMounts": [
                {"name": "hf-host", "mountPath": "/tmp/aiperf/hf_home"},
                {"name": "hf-pvc", "mountPath": "/tmp/aiperf/hf_home"},
                {"name": "hf-empty", "mountPath": "/tmp/aiperf/hf_home"},
                {"name": "hf-secret", "mountPath": "/tmp/aiperf/hf_home/token"},
                {"name": "hf-csi", "mountPath": "/tmp/aiperf/hf_home"},
            ],
        }));
        let controller = build_shared_volumes("bench", &template, true);
        let worker = build_shared_volumes("bench", &template, false);
        let worker_mounts = build_volume_mounts(&template, false, "/unused");
        for name in ["hf-host", "hf-pvc", "hf-empty", "hf-secret", "hf-csi"] {
            assert!(controller.iter().any(|volume| volume["name"] == name));
            assert!(
                !worker.iter().any(|volume| volume["name"] == name),
                "{name} exposed the default token parent to workers"
            );
            assert!(!worker_mounts.iter().any(|mount| mount["name"] == name));
        }
    }

    #[test]
    fn alternate_hf_tokens_preserve_only_nonsecret_default_cache_parents() {
        for alternate in [
            json!({"name": "HF_TOKEN", "valueFrom": {"secretKeyRef": {"name": "hf", "key": "token"}}}),
            json!({"name": "HF_TOKEN_PATH", "value": "/mnt/custom/token"}),
        ] {
            let has_custom_path =
                alternate.get("name").and_then(Value::as_str) == Some("HF_TOKEN_PATH");
            let template = PodTemplateConfig::from_value(&json!({
                "env": [alternate.clone()],
                "volumes": [
                    {"name": "hf-cache", "hostPath": {"path": "/tmp/aiperf/hf_home"}},
                    {"name": "hf-secret-parent", "secret": {"secretName": "hf"}},
                    {"name": "hf-csi-parent", "csi": {"driver": "secrets-store.csi.k8s.io"}},
                    {"name": "hf-exact-host", "hostPath": {"path": "/srv/token"}},
                    {"name": "hf-custom-host", "hostPath": {"path": "/srv/custom"}},
                ],
                "volumeMounts": [
                    {"name": "hf-cache", "mountPath": "/tmp/aiperf/hf_home"},
                    {"name": "hf-secret-parent", "mountPath": "/tmp/aiperf/hf_home"},
                    {"name": "hf-csi-parent", "mountPath": "/tmp/aiperf/hf_home"},
                    {"name": "hf-exact-host", "mountPath": "/tmp/aiperf/hf_home/token"},
                    {"name": "hf-custom-host", "mountPath": "/mnt/custom"},
                ],
            }));
            let worker = build_shared_volumes("bench", &template, false);
            let worker_mounts = build_volume_mounts(&template, false, "/unused");
            assert!(worker.iter().any(|volume| volume["name"] == "hf-cache"));
            assert!(
                worker_mounts
                    .iter()
                    .any(|mount| mount["name"] == "hf-cache")
            );
            for name in ["hf-secret-parent", "hf-csi-parent", "hf-exact-host"] {
                assert!(
                    !worker.iter().any(|volume| volume["name"] == name),
                    "{name} reached workers with alternate {alternate}"
                );
                assert!(!worker_mounts.iter().any(|mount| mount["name"] == name));
            }
            if has_custom_path {
                assert!(
                    !worker
                        .iter()
                        .any(|volume| volume["name"] == "hf-custom-host")
                );
                assert!(
                    !worker_mounts
                        .iter()
                        .any(|mount| mount["name"] == "hf-custom-host")
                );
            } else {
                assert!(
                    worker
                        .iter()
                        .any(|volume| volume["name"] == "hf-custom-host")
                );
                assert!(
                    worker_mounts
                        .iter()
                        .any(|mount| mount["name"] == "hf-custom-host")
                );
            }
        }
    }

    #[test]
    fn explicit_default_token_path_never_turns_its_parent_into_a_worker_cache() {
        let template = PodTemplateConfig::from_value(&json!({
            "env": [{"name": "HF_TOKEN_PATH", "value": "/tmp/aiperf/hf_home/token"}],
            "volumes": [{"name": "hf-explicit", "hostPath": {"path": "/srv/hf"}}],
            "volumeMounts": [{"name": "hf-explicit", "mountPath": "/tmp/aiperf/hf_home"}],
        }));
        let worker = build_shared_volumes("bench", &template, false);
        let worker_mounts = build_volume_mounts(&template, false, "/unused");
        assert!(!worker.iter().any(|volume| volume["name"] == "hf-explicit"));
        assert!(
            !worker_mounts
                .iter()
                .any(|mount| mount["name"] == "hf-explicit")
        );
    }

    #[test]
    fn credential_paths_normalize_roots_and_ordered_env_values() {
        let trailing = PodTemplateConfig::from_value(&json!({
            "env": [{"name": "HF_HOME", "value": "/data/hf/"}],
            "volumes": [{"name": "hf-trailing", "secret": {"secretName": "hf"}}],
            "volumeMounts": [{"name": "hf-trailing", "mountPath": "/data/hf/token", "subPath": "token"}],
        }));
        assert!(
            !build_shared_volumes("bench", &trailing, false)
                .iter()
                .any(|volume| volume["name"] == "hf-trailing")
        );

        let ordered = PodTemplateConfig::from_value(&json!({
            "env": [
                {"name": "HF_TOKEN_PATH", "value": "/wrong/token"},
                {"name": "HF_TOKEN_PATH", "value": ""},
                {"name": "HF_HOME", "value": "/wrong"},
                {"name": "HF_HOME", "value": "/home/user/hf/"},
                {"name": "HOME", "value": "/home/user/"},
                {"name": "AWS_SHARED_CREDENTIALS_FILE", "value": "/home/user/.aws/credentials"},
            ],
            "volumes": [
                {"name": "hf-home", "hostPath": {"path": "/srv/hf"}},
                {"name": "aws-home", "hostPath": {"path": "/srv/aws"}},
            ],
            "volumeMounts": [
                {"name": "hf-home", "mountPath": "/home/user/hf"},
                {"name": "aws-home", "mountPath": "/home/user/.aws"},
            ],
        }));
        let worker = build_shared_volumes("bench", &ordered, false);
        assert!(!worker.iter().any(|volume| volume["name"] == "hf-home"));
        assert!(worker.iter().any(|volume| volume["name"] == "aws-home"));
    }

    #[test]
    fn unresolvable_hf_path_env_fails_closed_and_aws_mounts_remain() {
        for path_env in [
            json!({"name": "HF_TOKEN_PATH", "valueFrom": {"configMapKeyRef": {"name": "paths", "key": "token"}}}),
            json!({"name": "HF_HOME", "value": "$(DATA)/hf"}),
            json!({"name": "HF_TOKEN_PATH", "value": "secrets/hf_token"}),
            json!({"name": "HF_TOKEN_PATH", "value": "~/hf/token"}),
        ] {
            let template = PodTemplateConfig::from_value(&json!({
                "env": [path_env],
                "volumes": [{"name": "hf-secret", "secret": {"secretName": "hf"}}],
                "volumeMounts": [{"name": "hf-secret", "mountPath": "/tmp/aiperf/hf_home"}],
            }));
            assert!(
                !build_shared_volumes("bench", &template, false)
                    .iter()
                    .any(|volume| volume["name"] == "hf-secret")
            );
        }

        let aws = PodTemplateConfig::from_value(&json!({
            "env": [{"name": "AWS_PROFILE", "value": "reader"}],
            "volumes": [{"name": "aws-root", "hostPath": {"path": "/root/.aws"}}],
            "volumeMounts": [{"name": "aws-root", "mountPath": "/root/.aws"}],
        }));
        assert!(
            build_shared_volumes("bench", &aws, false)
                .iter()
                .any(|volume| volume["name"] == "aws-root")
        );
    }

    #[test]
    fn broad_nonsecret_ancestors_keep_shared_tls_and_cache_content() {
        let template = PodTemplateConfig::from_value(&json!({
            "env": [{"name": "HF_HOME", "value": "/data/hf"}],
            "volumes": [
                {"name": "shared", "persistentVolumeClaim": {"claimName": "shared"}},
                {"name": "secret-ancestor", "secret": {"secretName": "hf"}},
            ],
            "volumeMounts": [
                {"name": "shared", "mountPath": "/data"},
                {"name": "shared", "mountPath": "/certs", "readOnly": true},
                {"name": "secret-ancestor", "mountPath": "/data"},
            ],
        }));
        let worker = build_shared_volumes("bench", &template, false);
        let worker_mounts = build_volume_mounts(&template, false, "/unused");
        assert!(worker.iter().any(|volume| volume["name"] == "shared"));
        assert!(worker_mounts.iter().any(|mount| mount["name"] == "shared"));
        assert!(
            !worker
                .iter()
                .any(|volume| volume["name"] == "secret-ancestor")
        );
        assert!(
            !worker_mounts
                .iter()
                .any(|mount| mount["name"] == "secret-ancestor")
        );
    }

    #[test]
    fn user_cache_roots_override_the_operator_defaults() {
        let template = PodTemplateConfig::from_value(&json!({
            "env": [
                {"name": "AIPERF_DATASET_CACHE_DIR", "value": "/mnt/pvc/datasets"},
                {"name": "AIPERF_DATASET_REMOTE_CACHE_DIR", "value": "/mnt/pvc/remote"},
                {"name": "HF_HOME", "value": "/mnt/pvc/hf_home"},
            ]
        }));
        let controller = build_controller_container_env_vars("bench", "ns", &template, 9090);
        let worker = build_worker_group_container_env_vars("bench", "ns", &template, "ctrl", 2);

        for env in [&controller, &worker] {
            assert_eq!(
                single_env_value(env, "AIPERF_DATASET_CACHE_DIR"),
                json!({"name": "AIPERF_DATASET_CACHE_DIR", "value": "/mnt/pvc/datasets"})
            );
            assert_eq!(
                single_env_value(env, "HF_HOME"),
                json!({"name": "HF_HOME", "value": "/mnt/pvc/hf_home"})
            );
            assert_eq!(
                single_env_value(env, "AIPERF_DATASET_REMOTE_CACHE_DIR"),
                json!({"name":"AIPERF_DATASET_REMOTE_CACHE_DIR","value":"/mnt/pvc/remote"})
            );
            // An unset cache root keeps the operator's default.
            assert_eq!(
                single_env_value(env, "AIPERF_CACHE_DIR"),
                json!({"name": "AIPERF_CACHE_DIR", "value": "/tmp/aiperf/cache"})
            );
        }
    }

    #[test]
    fn every_emitted_env_name_has_an_override_contract() {
        // `RESERVED_ENV_NAMES` is hand-maintained, so an operator variable
        // added to a builder without being listed there would silently become
        // user-overridable and desynchronise the operator's read-back — the
        // exact failure the list exists to prevent. Remote-only budget values
        // are instead overwritten after the user merge. Pin both directions.
        let template = PodTemplateConfig::default();
        let mut controller = build_controller_container_env_vars("bench", "ns", &template, 9090);
        let mut worker = build_worker_group_container_env_vars("bench", "ns", &template, "ctrl", 2);
        // Include the conditionally emitted remote-download settings too.
        apply_remote_dataset_startup_budget(&mut controller, &HealthSettings::default());
        apply_remote_dataset_startup_budget(&mut worker, &HealthSettings::default());
        let cache_names: Vec<&str> = DEFAULT_CACHE_ENV.iter().map(|(name, _)| *name).collect();

        let mut emitted = std::collections::BTreeSet::new();
        for env in [&controller, &worker] {
            for item in env {
                let name = item
                    .get("name")
                    .and_then(Value::as_str)
                    .expect("every emitted env entry is named");
                emitted.insert(name);
                assert!(
                    RESERVED_ENV_NAMES.contains(&name)
                        || REMOTE_DATASET_BUDGET_ENV_NAMES.contains(&name)
                        || cache_names.contains(&name),
                    "{name} is emitted by a container env builder but has no declared \
                     reserved, remote-overwrite, or cache-root override contract"
                );
            }
        }

        // The reverse direction: a reserved name no builder emits is dead
        // weight that hides the real set.
        for name in RESERVED_ENV_NAMES {
            assert!(
                emitted.contains(*name),
                "{name} is reserved but no builder emits it"
            );
        }

        for name in REMOTE_DATASET_BUDGET_ENV_NAMES {
            assert!(
                !RESERVED_ENV_NAMES.contains(name),
                "{name} is remote-only and must remain authored on ordinary runs"
            );
        }

        // A cache root is overridable by design, so it must never also be
        // reserved: the two rules would contradict each other.
        for name in &cache_names {
            assert!(
                !RESERVED_ENV_NAMES.contains(name),
                "{name} is both reserved and an overridable cache root"
            );
        }
    }

    #[test]
    fn fs_group_remote_cache_preparation_preserves_private_ancestry() {
        let security = container_security_context_baseline();
        let init = build_remote_cache_init_container("aiperf:test", None, &security);
        assert!(init.get("imagePullPolicy").is_none());
        assert_eq!(init["securityContext"], security);
        assert!(init.get("env").is_none());
        assert_eq!(init["command"][4], "/cache/private");
        assert_eq!(
            init["volumeMounts"],
            json!([{"name": REMOTE_CACHE_VOLUME_NAME, "mountPath": "/cache"}])
        );
        assert_eq!(
            build_remote_cache_mount(),
            json!({
                "name": REMOTE_CACHE_VOLUME_NAME,
                "mountPath": REMOTE_CACHE_MOUNT_PATH,
                "subPath": REMOTE_CACHE_SUB_PATH,
            })
        );
    }

    #[test]
    fn custom_storage_detection_excludes_default_and_unrelated_overrides() {
        assert!(!uses_custom_remote_cache_storage(
            Some(&json!([{"name": REMOTE_CACHE_ENV, "value": REMOTE_CACHE_MOUNT_PATH}])),
            None,
            None,
            None,
        ));
        assert!(!uses_custom_remote_cache_storage(
            None,
            None,
            None,
            Some(&json!({"nodeSelector": {"gpu": "true"}})),
        ));
        assert!(uses_custom_remote_cache_storage(
            Some(&json!([{"name": REMOTE_CACHE_ENV, "value": "/mnt/custom"}])),
            None,
            None,
            None,
        ));
        assert!(uses_custom_remote_cache_storage(
            None,
            None,
            None,
            Some(
                &json!({"volumes": [{"name": REMOTE_CACHE_VOLUME_NAME, "hostPath": {"path": "/mnt/custom"}}]})
            ),
        ));
    }

    #[test]
    fn remote_cache_init_container_uses_custom_identity() {
        let template = PodTemplateConfig::from_value(&json!({
            "containerSecurityContext": {"runAsUser": 1500, "runAsGroup": 1600}
        }));
        let security = build_security_context(&template);
        let init = build_remote_cache_init_container("aiperf:test", Some("Never"), &security);
        assert_eq!(init["imagePullPolicy"], "Never");
        assert_eq!(init["securityContext"], security);
        assert_eq!(init["securityContext"]["runAsUser"], 1500);
        assert_eq!(init["securityContext"]["runAsGroup"], 1600);
    }

    #[test]
    fn remote_cache_init_uses_the_shell_present_in_the_workload_image() {
        let init = build_remote_cache_init_container(
            "aiperf:test",
            None,
            &container_security_context_baseline(),
        );
        assert_eq!(init["command"][0], "sh");
        assert_eq!(init["command"][1], "-c");
    }

    #[test]
    fn remote_cache_is_writable_and_user_overrides_win() {
        let template = PodTemplateConfig::default();
        for include_config in [false, true] {
            let mounts = build_volume_mounts(&template, include_config, "/etc/aiperf");
            assert!(mounts.contains(&build_remote_cache_mount()));
            let volumes = build_shared_volumes("bench", &template, include_config);
            assert!(volumes.contains(&json!({"name": REMOTE_CACHE_VOLUME_NAME, "emptyDir": {}})));
        }
        let env = build_controller_container_env_vars("bench", "ns", &template, 9090);
        assert_eq!(
            single_env_value(&env, REMOTE_CACHE_ENV),
            json!({"name": REMOTE_CACHE_ENV, "value": REMOTE_CACHE_MOUNT_PATH})
        );

        let overridden = PodTemplateConfig::from_value(&json!({
            "env": [{"name": REMOTE_CACHE_ENV, "value": "/mnt/remote"}],
            "volumeMounts": [{"name": "persistent-remote", "mountPath": "/run/aiperf/remote-cache/"}],
            "volumes": [{"name": REMOTE_CACHE_VOLUME_NAME, "persistentVolumeClaim": {"claimName": "remote"}}],
        }));
        let env = build_controller_container_env_vars("bench", "ns", &overridden, 9090);
        assert_eq!(
            single_env_value(&env, REMOTE_CACHE_ENV),
            json!({"name": REMOTE_CACHE_ENV, "value": "/mnt/remote"})
        );
        let mounts = build_volume_mounts(&overridden, true, "/etc/aiperf");
        assert!(!mounts.iter().any(|mount| {
            mount.get("name").and_then(Value::as_str) == Some(REMOTE_CACHE_VOLUME_NAME)
                && mount.get("mountPath").and_then(Value::as_str) == Some(REMOTE_CACHE_MOUNT_PATH)
        }));
        assert!(mounts.contains(&json!({
            "name": "persistent-remote",
            "mountPath": "/run/aiperf/remote-cache/",
        })));
        let volumes = build_shared_volumes("bench", &overridden, true);
        assert_eq!(
            volumes
                .iter()
                .filter(|volume| {
                    volume.get("name").and_then(Value::as_str) == Some(REMOTE_CACHE_VOLUME_NAME)
                })
                .count(),
            1
        );
        assert!(volumes.contains(&json!({
            "name": REMOTE_CACHE_VOLUME_NAME,
            "persistentVolumeClaim": {"claimName": "remote"},
        })));
    }

    #[test]
    fn ordinary_runs_preserve_authored_startup_budget_environment() {
        let template = PodTemplateConfig::from_value(&json!({
            "env": [
                {"name": CONNECT_TIMEOUT_ENV, "value": "17"},
                {"name": REGISTRATION_TIMEOUT_ENV, "value": "19"},
                {"name": DATASET_DOWNLOAD_STARTUP_BUDGET_ENV, "value": "23"},
            ]
        }));
        let controller = build_controller_container_env_vars("bench", "ns", &template, 9090);
        let worker = build_worker_group_container_env_vars("bench", "ns", &template, "ctrl", 2);
        for env in [&controller, &worker] {
            for (name, value) in [
                (CONNECT_TIMEOUT_ENV, "17"),
                (REGISTRATION_TIMEOUT_ENV, "19"),
                (DATASET_DOWNLOAD_STARTUP_BUDGET_ENV, "23"),
            ] {
                assert_eq!(
                    single_env_value(env, name),
                    json!({"name": name, "value": value})
                );
            }
        }
    }

    #[test]
    fn remote_dataset_budget_extends_connect_registration_and_prepared_corpus_waits() {
        let mut env = vec![
            json!({"name": CONNECT_TIMEOUT_ENV, "value": "17"}),
            json!({"name": REGISTRATION_TIMEOUT_ENV, "value": "19"}),
            json!({"name": DATASET_DOWNLOAD_STARTUP_BUDGET_ENV, "value": "23"}),
        ];
        apply_remote_dataset_startup_budget(&mut env, &HealthSettings::default());
        assert_eq!(
            single_env_value(&env, CONNECT_TIMEOUT_ENV),
            json!({"name": CONNECT_TIMEOUT_ENV, "value": "3900"})
        );
        assert_eq!(
            single_env_value(&env, REGISTRATION_TIMEOUT_ENV),
            json!({"name": REGISTRATION_TIMEOUT_ENV, "value": "3900"})
        );
        assert_eq!(
            single_env_value(&env, DATASET_DOWNLOAD_STARTUP_BUDGET_ENV),
            json!({"name": DATASET_DOWNLOAD_STARTUP_BUDGET_ENV, "value": "3600"})
        );
    }

    #[test]
    fn user_cache_root_override_keeps_one_entry_per_name() {
        // A repeated user entry collapses to the last one rather than
        // duplicating the name alongside the operator default.
        let template = PodTemplateConfig::from_value(&json!({
            "env": [
                {"name": "AIPERF_CACHE_DIR", "value": "/first"},
                {"name": "AIPERF_CACHE_DIR", "value": "/second"},
            ]
        }));
        let env = build_controller_container_env_vars("bench", "ns", &template, 9090);
        assert_eq!(
            single_env_value(&env, "AIPERF_CACHE_DIR"),
            json!({"name": "AIPERF_CACHE_DIR", "value": "/second"})
        );
        assert_eq!(
            env.iter()
                .filter(|item| item.get("name").and_then(Value::as_str) == Some("AIPERF_CACHE_DIR"))
                .count(),
            1
        );
    }
}
