// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native Kubernetes API transport for AIPerf custom resources.
//!
//! This module is the native Kubernetes client layer: typed access to
//! `AIPerfJob`/`AIPerfSweep`, credential resolution and process supervision,
//! watch and log streaming, preflight probes, and the redaction every
//! diagnostic/display copy rides. It sits below the command peers that drive
//! cluster runs, so none of them owns a second copy of the transport.

pub mod benchmark_diagnosis;
pub mod config;
mod credential;
mod direct;
pub mod foreground;
pub mod inline_records;
pub(crate) mod lifecycle;
pub mod operator_projection;
pub mod pod_results;
mod preflight;
pub mod results_policy;
pub mod retained_results;
mod sweep_children;
pub mod watchdog;

use aiperf_core::kubernetes_contracts::{AIPerfJob, AIPerfSweep};
use anyhow::{Context, Result, ensure};
use futures::AsyncReadExt;
use k8s_openapi::api::apps::v1::Deployment;
use k8s_openapi::api::core::v1::{
    Endpoints, Event, LimitRange, Node, Pod, ResourceQuota, Secret, Service, ServiceAccount,
};
use kube::api::{
    ApiResource, DeleteParams, DynamicObject, ListParams, LogParams, Patch, PatchParams,
    PostParams, Preconditions, WatchEvent, WatchParams,
};
use kube::core::GroupVersionKind;
use kube::{Api, Client, Config};
use serde_json::Value;
use std::sync::Arc;
use std::time::Duration;
use std::{error::Error as StdError, fmt};
use tokio::net::TcpStream;

const GROUP: &str = "aiperf.nvidia.com";
const VERSION: &str = "v1alpha1";
const API_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_DASHBOARD_CONNECTIONS: usize = 16;
const MAX_CONTROLLER_API_RESPONSE_BYTES: u64 = 64 * 1024;
const MAX_DEBUG_PODS: usize = 32;
const MAX_DEBUG_CONTAINERS_PER_POD: usize = 8;
const MAX_DEBUG_LOG_BYTES: usize = 64 * 1024;
/// Read size for both pod-log paths. A chunk boundary may fall inside a log
/// line or a UTF-8 code point, so consumers carry the remainder.
const POD_LOG_CHUNK_BYTES: usize = 64 * 1024;
const MAX_DEBUG_EVENTS: u32 = 256;
const MAX_DEBUG_NODES: u32 = 256;
const MAX_WATCH_EVENTS_PER_WINDOW: u32 = 1024;
const MAX_WATCH_RECORD_BYTES: usize = 256 * 1024;
const MAX_WATCH_TRANSFER_BYTES: usize = 16 * 1024 * 1024;
/// Discovery page size for inventory re-baselines and complete CLI snapshots.
/// A larger inventory is paged through with continuation tokens; it is never
/// refused or silently truncated, because a healthy cluster's inventory size is
/// not an error.
const MAX_INVENTORY_PAGE: u32 = 1000;
/// Concurrent direct-JobSet projections while seeding a baseline. Each
/// projection issues its own Pod LIST, so the fan-out is bounded to keep a
/// large inventory from opening unbounded requests; `buffered` preserves
/// listing order, so the emitted baseline stays deterministic.
const MAX_INVENTORY_PROJECTION_CONCURRENCY: usize = 8;
/// Consecutive expired-resourceVersion re-baselines tolerated before refusing:
/// a freshly seeded resourceVersion that expires again immediately cannot be
/// recovered by retrying.
const MAX_CONSECUTIVE_RESYNCS: u32 = 5;
const ATTACH_MAX_RETRIES: u32 = 10;
const ATTACH_MAX_BACKOFF_SECONDS: u64 = 30;
const JOBSET_GROUP: &str = "jobset.x-k8s.io";
const JOBSET_VERSION: &str = "v1alpha2";

/// Redact a diagnostic/display copy of cluster-derived objects (get, list,
/// watch and attach output). Every use of this function is a display copy —
/// never a publication path — so it also tombstones any `spec.inlineRecords`
/// carrier: the exact records text and its binding digest are not display
/// data, and the copy is non-replayable.
fn redact_kubernetes_output(mut value: Value) -> Value {
    fn walk(value: &mut Value) {
        match value {
            Value::Object(map) => {
                // The inline-records tombstone runs in this same traversal
                // rather than as a second full walk of the finished copy: it
                // touches only `metadata.annotations[...]` and
                // `spec.inlineRecords`, neither of which this walk's
                // secret-key redaction replaces, so the order is immaterial.
                crate::client::inline_records::tombstone_inline_records_at(map);
                for (key, child) in map.iter_mut() {
                    let normalized = key.to_ascii_lowercase();
                    if normalized.contains("apikey")
                        || normalized.contains("api_key")
                        || normalized.contains("token")
                        || normalized.contains("password")
                        || normalized.contains("secret")
                        || normalized.contains("authorization")
                    {
                        *child = Value::String("<redacted>".to_owned());
                    } else {
                        walk(child);
                    }
                }
            }
            Value::Array(values) => values.iter_mut().for_each(walk),
            _ => {}
        }
    }
    walk(&mut value);
    redact_diagnostic_url_strings(&mut value);
    value
}

/// Scrub URL credentials echoed in diagnostic messages, annotations and env/args.
/// Call only on non-replayable copies, after tombstoning exact-byte carriers.
pub fn redact_diagnostic_url_strings(value: &mut Value) {
    match value {
        Value::Object(fields) => fields.values_mut().for_each(redact_diagnostic_url_strings),
        Value::Array(values) => values.iter_mut().for_each(redact_diagnostic_url_strings),
        Value::String(text) => *text = aiperf_core::model::exchange::redact::redact_url(text),
        _ => {}
    }
}

fn quantity_value(raw: &str) -> Option<f64> {
    if raw.is_empty() || raw.len() > 128 {
        return None;
    }
    let suffix = [
        "Ki", "Mi", "Gi", "Ti", "Pi", "Ei", "n", "u", "m", "k", "K", "M", "G", "T", "P", "E",
    ]
    .into_iter()
    .find(|suffix| raw.ends_with(suffix))
    .unwrap_or("");
    let numeric = raw.strip_suffix(suffix)?;
    let number = numeric.parse::<f64>().ok()?;
    if !number.is_finite() || number < 0.0 {
        return None;
    }
    // Match the producer's bounded Decimal grammar before using an approximate
    // float for capacity diagnostics; underflow must not become a zero request.
    let (mantissa, exponent) = numeric
        .find(['e', 'E'])
        .map_or(Some((numeric, 0_i64)), |index| {
            Some((&numeric[..index], numeric[index + 1..].parse::<i64>().ok()?))
        })?;
    let mantissa = mantissa.trim_start_matches(['+', '-']);
    let decimal = mantissa.find('.').unwrap_or(mantissa.len());
    let digits: Vec<_> = mantissa.bytes().filter(|byte| *byte != b'.').collect();
    if digits.is_empty() || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let adjusted = match digits.iter().position(|byte| *byte != b'0') {
        Some(first) => exponent.checked_add(decimal as i64 - first as i64 - 1)?,
        None => exponent.checked_sub((digits.len() - decimal) as i64)?,
    };
    if !(-128..=128).contains(&adjusted) {
        return None;
    }
    let multiplier = match suffix {
        "" => 1.0,
        "n" => 0.000_000_001,
        "u" => 0.000_001,
        "m" => 0.001,
        "k" | "K" => 1_000.0,
        "M" => 1_000_000.0,
        "G" => 1_000_000_000.0,
        "T" => 1_000_000_000_000.0,
        "P" => 1_000_000_000_000_000.0,
        "E" => 1_000_000_000_000_000_000.0,
        "Ki" => 1024.0,
        "Mi" => 1024.0 * 1024.0,
        "Gi" => 1024.0 * 1024.0 * 1024.0,
        "Ti" => 1024.0 * 1024.0 * 1024.0 * 1024.0,
        "Pi" => 1024.0 * 1024.0 * 1024.0 * 1024.0 * 1024.0,
        "Ei" => 1024.0 * 1024.0 * 1024.0 * 1024.0 * 1024.0 * 1024.0,
        _ => return None,
    };
    Some(number * multiplier)
}

fn parse_image_reference(image: &str) -> Option<(Option<&str>, &str)> {
    if image.is_empty() || image.len() > 255 || image.chars().any(char::is_whitespace) {
        return None;
    }
    let (name, digest) = image
        .split_once('@')
        .map_or((image, None), |(name, digest)| (name, Some(digest)));
    if image.matches('@').count() > 1
        || name.is_empty()
        || name.starts_with('/')
        || name.ends_with('/')
    {
        return None;
    }
    if let Some(digest) = digest
        && (digest.len() != 71
            || !digest.starts_with("sha256:")
            || !digest[7..]
                .chars()
                .all(|character| character.is_ascii_hexdigit()))
    {
        return None;
    }
    let mut components = name.split('/');
    let first = components.next()?;
    // Docker/OCI reference grammar: the first component is a registry only
    // when a path separator follows it — a single-component reference is a
    // docker.io library image, never a registry. Without the separator check,
    // `aiperf:latest` would misparse as registry:port and be rejected.
    let has_registry = components.clone().next().is_some()
        && (first == "localhost" || first.contains('.') || first.contains(':'));
    let registry = has_registry.then_some(first);
    if has_registry {
        let (host, port) = first
            .rsplit_once(':')
            .map_or((first, None), |(host, port)| (host, Some(port)));
        if host.is_empty()
            || host.starts_with('.')
            || host.ends_with('.')
            || host.contains("..")
            || host
                .split('.')
                .any(|label| label.is_empty() || label.starts_with('-') || label.ends_with('-'))
            || !host.chars().all(|character| {
                character.is_ascii_lowercase()
                    || character.is_ascii_digit()
                    || ".-".contains(character)
            })
            || port.is_some_and(|port| {
                port.is_empty()
                    || !port.chars().all(|character| character.is_ascii_digit())
                    || port.parse::<u16>().ok().is_none_or(|port| port == 0)
            })
        {
            return None;
        }
    }
    let repository = std::iter::once(if has_registry {
        components.next()?
    } else {
        first
    })
    .chain(components)
    .collect::<Vec<_>>();
    let last = *repository.last()?;
    let (repo, tag) = last
        .rsplit_once(':')
        .map_or((last, None), |(repo, tag)| (repo, Some(tag)));
    let mut names = repository;
    *names.last_mut()? = repo;
    if names.is_empty()
        || names.iter().any(|component| {
            component.is_empty()
                || component.chars().any(|character| {
                    !character.is_ascii_lowercase()
                        && !character.is_ascii_digit()
                        && !".-_".contains(character)
                })
                || component.starts_with(['.', '-', '_'])
                || component.ends_with(['.', '-', '_'])
                || component.contains("..")
        })
    {
        return None;
    }
    if last.matches(':').count() > 1
        || repo.is_empty()
        || tag.is_some_and(|tag| {
            tag.is_empty()
                || tag.len() > 128
                || !tag
                    .chars()
                    .all(|character| character.is_ascii_alphanumeric() || ".-_".contains(character))
                || !tag
                    .chars()
                    .next()
                    .is_some_and(|character| character.is_ascii_alphanumeric() || character == '_')
        })
    {
        return None;
    }
    if digest.is_none() && tag.is_none() {
        return None;
    }
    Some((registry, image))
}

fn image_reference_valid(image: &str) -> bool {
    parse_image_reference(image).is_some()
}

fn image_registry(image: &str) -> Option<&str> {
    parse_image_reference(image).and_then(|(registry, _)| registry)
}

fn secret_is_registry(secret: &Secret) -> bool {
    let secret_type = secret.type_.as_deref().unwrap_or_default();
    if !matches!(
        secret_type,
        "kubernetes.io/dockerconfigjson" | "kubernetes.io/dockercfg"
    ) {
        return false;
    }
    let key = if secret_type == "kubernetes.io/dockerconfigjson" {
        ".dockerconfigjson"
    } else {
        ".dockercfg"
    };
    secret
        .data
        .as_ref()
        .and_then(|data| data.get(key))
        .is_some_and(|value| !value.0.is_empty())
}

fn secret_matches_registry(secret: &Secret, registry: &str) -> bool {
    if !secret_is_registry(secret) {
        return false;
    }
    let key = if secret.type_.as_deref() == Some("kubernetes.io/dockerconfigjson") {
        ".dockerconfigjson"
    } else {
        ".dockercfg"
    };
    let Some(raw) = secret.data.as_ref().and_then(|data| data.get(key)) else {
        return false;
    };
    let Ok(value) = serde_json::from_slice::<Value>(&raw.0) else {
        return false;
    };
    let normalized = registry
        .strip_prefix("https://")
        .unwrap_or(registry)
        .trim_end_matches('/');
    value
        .get("auths")
        .and_then(Value::as_object)
        .is_some_and(|auths| {
            auths.keys().any(|key| {
                let key = key
                    .strip_prefix("https://")
                    .unwrap_or(key)
                    .trim_end_matches('/');
                key == normalized || (normalized == "docker.io" && key == "index.docker.io")
            })
        })
        || value.as_object().is_some_and(|object| {
            object.keys().any(|key| {
                let key = key
                    .strip_prefix("https://")
                    .unwrap_or(key)
                    .trim_end_matches('/');
                key == normalized || (normalized == "docker.io" && key == "index.docker.io")
            })
        })
}

/// All pod specs of a rendered workload resource: every replicated Job's pod
/// template for a JobSet, the single pod template for a batch Job.
/// `imagePullSecrets` and `serviceAccountName` live at this level — never on
/// the workload's top-level `spec` (operator JobSets put them in
/// the pod spec).
fn rendered_pod_specs(resource: &Value) -> Vec<&Value> {
    let spec = &resource["spec"];
    if let Some(replicated) = spec.get("replicatedJobs").and_then(Value::as_array) {
        return replicated
            .iter()
            .filter_map(|job| job.pointer("/template/spec/template/spec"))
            .collect();
    }
    spec.pointer("/template/spec").into_iter().collect()
}

fn rendered_containers(resource: &Value) -> Vec<&Value> {
    let mut containers = Vec::new();
    for pod in rendered_pod_specs(resource) {
        for key in ["containers", "initContainers"] {
            if let Some(values) = pod.get(key).and_then(Value::as_array) {
                containers.extend(values);
            }
        }
    }
    if let Some(spec) = resource.get("spec")
        && spec.get("image").and_then(Value::as_str).is_some()
    {
        containers.push(spec);
    }
    containers
}

fn quantities_well_formed(resource: &Value) -> bool {
    fn check(value: &Value) -> bool {
        match value {
            Value::Object(map) => map.iter().all(|(key, child)| {
                if key == "requests" || key == "limits" || key == "hard" || key == "used" {
                    child.as_object().is_some_and(|entries| {
                        entries.values().all(|value| {
                            value
                                .as_str()
                                .is_some_and(|raw| quantity_value(raw).is_some())
                        })
                    })
                } else {
                    check(child)
                }
            }),
            Value::Array(values) => values.iter().all(check),
            _ => true,
        }
    }
    check(resource)
}

fn correlated_jobsets<'a>(
    jobs: &[DynamicObject],
    sweeps: &[DynamicObject],
    jobsets: &'a [DynamicObject],
) -> Vec<&'a Value> {
    let names = jobs
        .iter()
        .chain(sweeps.iter())
        .filter_map(|resource| resource.metadata.name.as_deref())
        .collect::<std::collections::HashSet<_>>();
    jobsets
        .iter()
        .filter(|jobset| {
            jobset
                .metadata
                .labels
                .as_ref()
                .and_then(|labels| labels.get("aiperf.nvidia.com/job-id"))
                .is_some_and(|id| names.contains(id.as_str()))
        })
        .map(|jobset| &jobset.data)
        .collect()
}

fn requests_fit_node(
    requests: &std::collections::BTreeMap<String, f64>,
    allocatable: &std::collections::BTreeMap<String, f64>,
) -> bool {
    requests.iter().all(|(key, value)| {
        allocatable
            .get(key)
            .is_some_and(|capacity| capacity >= value)
    })
}

fn endpoint_matches_service(
    url: &str,
    namespace: &str,
    service: &Service,
    endpoints: &Endpoints,
) -> bool {
    let Ok(parsed) = url::Url::parse(url) else {
        return false;
    };
    let Some(service_name) = service.metadata.name.as_deref() else {
        return false;
    };
    let host_parts = parsed
        .host_str()
        .unwrap_or_default()
        .split('.')
        .collect::<Vec<_>>();
    if host_parts.first().copied() != Some(service_name)
        || host_parts.get(1).copied() != Some(namespace)
        || host_parts.get(2).copied() != Some("svc")
        || service.metadata.namespace.as_deref() != Some(namespace)
        || endpoints.metadata.namespace.as_deref() != Some(namespace)
    {
        return false;
    }
    let port = parsed.port_or_known_default().unwrap_or(80) as i32;
    if !service
        .spec
        .as_ref()
        .and_then(|spec| spec.ports.as_ref())
        .is_some_and(|ports| ports.iter().any(|item| item.port == port))
    {
        return false;
    }
    endpoints.metadata.name.as_deref() == Some(service_name)
        && endpoints.subsets.as_ref().is_some_and(|subsets| {
            subsets.iter().any(|subset| {
                subset
                    .addresses
                    .as_ref()
                    .is_some_and(|addresses| !addresses.is_empty())
                    && subset
                        .ports
                        .as_ref()
                        .is_some_and(|ports| ports.iter().any(|item| item.port == port))
            })
        })
}

/// Collect endpoint URLs referenced by admitted AIPerf custom resources for
/// the operator-view preflight. The CRD prunes a singular `endpoint.url` on
/// admission, so live CRs carry only the canonical `endpoint.urls`
/// list; reading the singular key yields nothing on a real cluster.
fn collect_cr_endpoint_urls<'a>(resources: impl Iterator<Item = &'a DynamicObject>) -> Vec<String> {
    resources
        .filter_map(|resource| resource.data.pointer("/spec/benchmark/endpoint/urls"))
        .filter_map(Value::as_array)
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .take(8)
        .collect()
}

/// Validate the exact direct-mode JobSet projection before it is submitted.
pub fn validate_direct_documents(documents: &[Value]) -> Result<()> {
    let jobset = documents
        .iter()
        .find(|document| document.get("kind").and_then(Value::as_str) == Some("JobSet"))
        .context("direct submission is missing its JobSet projection")?;
    ensure!(
        quantities_well_formed(jobset),
        "direct JobSet contains malformed or negative resource quantities"
    );
    let containers = rendered_containers(jobset);
    ensure!(
        !containers.is_empty(),
        "direct JobSet contains no pod containers"
    );
    for container in containers {
        let image = container
            .get("image")
            .and_then(Value::as_str)
            .context("direct JobSet container has no image")?;
        ensure!(
            image_reference_valid(image),
            "direct JobSet container image reference {image:?} is malformed or unpinned"
        );
    }
    let replicas_valid = jobset
        .pointer("/spec/replicatedJobs")
        .and_then(Value::as_array)
        .is_some_and(|jobs| {
            jobs.iter().all(|job| {
                job.get("replicas")
                    .and_then(Value::as_u64)
                    .is_some_and(|replicas| replicas > 0)
            })
        });
    ensure!(replicas_valid, "direct JobSet has invalid replica counts");
    Ok(())
}

fn pod_failure_classification(pod: &Pod) -> String {
    let Some(status) = pod.status.as_ref() else {
        return "unknown".to_owned();
    };
    let readiness = status.conditions.as_ref().and_then(|conditions| {
        conditions
            .iter()
            .find(|condition| condition.type_ == "Ready")
    });
    if !matches!(status.phase.as_deref(), Some("Succeeded" | "Failed"))
        && readiness.is_some_and(|condition| condition.status == "False")
    {
        return "probe_unhealthy".to_owned();
    }
    if status
        .container_statuses
        .as_ref()
        .is_some_and(|containers| {
            containers
                .iter()
                .any(|container| container.restart_count >= 3)
        })
    {
        return "restart_loop".to_owned();
    }
    for container in status.container_statuses.as_deref().unwrap_or_default() {
        if let Some(terminated) = container
            .state
            .as_ref()
            .and_then(|state| state.terminated.as_ref())
        {
            if terminated.reason.as_deref() == Some("OOMKilled") {
                return "oom_killed".to_owned();
            }
            if terminated.exit_code != 0 {
                return "exit_nonzero".to_owned();
            }
        }
        if let Some(waiting) = container
            .state
            .as_ref()
            .and_then(|state| state.waiting.as_ref())
            && matches!(
                waiting.reason.as_deref(),
                Some("ImagePullBackOff" | "ErrImagePull")
            )
        {
            return "image_pull".to_owned();
        }
    }
    match status.phase.as_deref() {
        Some("Pending") => "scheduling_pending".to_owned(),
        Some("Running") => {
            if readiness.is_some_and(|condition| condition.status == "True") {
                "running".to_owned()
            } else {
                // Missing and Unknown readiness are not failures, but they
                // cannot support a healthy claim either.
                "readiness_unknown".to_owned()
            }
        }
        Some("Succeeded") => "succeeded".to_owned(),
        Some("Failed") => "failed".to_owned(),
        // A missing or unrecognized phase is indeterminate, not healthy.
        _ => "unknown".to_owned(),
    }
}

/// Healthy labels emitted by [`pod_failure_classification`]: lowercase
/// taxonomy values — deliberately not Kubernetes phase casing — for pods that
/// are Ready and running or completed successfully.
fn is_healthy_pod_classification(classification: &str) -> bool {
    matches!(classification, "running" | "succeeded")
}

/// Whether a pod `failure_classification` is indeterminate rather than healthy
/// or a genuine failure. The debug summary reports these labels separately as
/// `indeterminate`; this predicate keeps that count aligned with the kube
/// crate's taxonomy.
pub fn is_pod_indeterminate_classification(classification: &str) -> bool {
    matches!(classification, "unknown" | "readiness_unknown")
}

/// Whether a pod `failure_classification` value is a genuine failure for the
/// debug summary's `classified_failures` count. Healthy and unknown labels are
/// excluded from that count; any other string, including unfamiliar values and
/// Kubernetes phase casing such as `Running`, is counted so taxonomy drift
/// fails loudly instead of silently dropping failures. This is the
/// single owner of the exclusion; callers must not re-derive it.
pub fn is_pod_failure_classification(classification: &str) -> bool {
    !is_healthy_pod_classification(classification)
        && !is_pod_indeterminate_classification(classification)
}

const NODE_PRESSURE_CONDITION_TYPES: [&str; 3] = ["MemoryPressure", "DiskPressure", "PIDPressure"];

/// Classify node pressure without treating missing or Unknown conditions as
/// healthy. A concrete True condition wins over uncertainty elsewhere.
fn node_pressure_classification(node: &Node) -> String {
    let conditions = node
        .status
        .as_ref()
        .and_then(|status| status.conditions.as_deref())
        .unwrap_or_default();
    let mut has_unknown = false;
    for pressure_type in NODE_PRESSURE_CONDITION_TYPES {
        match conditions
            .iter()
            .find(|condition| condition.type_ == pressure_type)
        {
            Some(condition) if condition.status == "True" => return pressure_type.to_owned(),
            Some(condition) if condition.status == "False" => {}
            _ => has_unknown = true,
        }
    }
    if has_unknown {
        "unknown".to_owned()
    } else {
        "none".to_owned()
    }
}

async fn endpoint_tcp_ready(endpoint: &str) -> bool {
    let Ok(url) = url::Url::parse(endpoint) else {
        return false;
    };
    let Some(host) = url.host_str() else {
        return false;
    };
    let port = url.port_or_known_default().unwrap_or(80);
    // Exact IP-literal bracket strip at the getaddrinfo boundary
    // (`aiperf_core::fsio::net` canonical rule, shared with the seam).
    let Ok(addresses) = tokio::net::lookup_host((
        aiperf_core::fsio::net::strip_ip_literal_brackets(host),
        port,
    ))
    .await
    else {
        return false;
    };
    for address in addresses.take(4) {
        if tokio::time::timeout(Duration::from_secs(2), TcpStream::connect(address))
            .await
            .is_ok_and(|result| result.is_ok())
        {
            return true;
        }
    }
    false
}

async fn endpoint_http_ready(endpoint: &str) -> bool {
    let Ok(client) = reqwest::Client::builder()
        .timeout(Duration::from_secs(3))
        .build()
    else {
        return false;
    };
    client
        .get(endpoint)
        .send()
        .await
        .is_ok_and(|response| response.status().is_success() || response.status().is_redirection())
}

#[derive(Debug)]
pub(crate) struct MissingLogTarget {
    /// How the selection resolved. `targets` is always zero here; the pod
    /// counts tell an absent job, a `--pod` filter that matched no pod, and a
    /// `--container` filter that matched no container apart — each needs a
    /// different diagnostic.
    pub selection: PodLogs,
}

impl fmt::Display for MissingLogTarget {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("no matching pod/container targets")
    }
}

impl StdError for MissingLogTarget {}

/// The selection carried by a [`MissingLogTarget`], if this is one.
pub fn missing_log_target_selection(error: &anyhow::Error) -> Option<PodLogs> {
    error
        .downcast_ref::<MissingLogTarget>()
        .map(|target| target.selection)
}

pub fn is_not_found_error(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause
            .downcast_ref::<kube::Error>()
            .is_some_and(|error| matches!(error, kube::Error::Api(status) if status.code == 404))
    })
}

#[derive(Debug)]
struct MissingController;

impl fmt::Display for MissingController {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("no non-deleting controller Pod is available")
    }
}

impl StdError for MissingController {}

pub fn is_missing_controller(error: &anyhow::Error) -> bool {
    error.downcast_ref::<MissingController>().is_some() || is_not_found_error(error)
}

#[cfg(test)]
fn controller_pod_name(pods: Vec<Pod>) -> Result<String> {
    lifecycle::select(&pods)
        .and_then(|pod| pod.metadata.name.clone())
        .context("expected a non-deleting controller pod, found 0")
}

/// Request orderly shutdown through the controller's pod-local API. Kubernetes
/// port-forward keeps the request inside the selected cluster trust boundary.
pub fn shutdown_controller(job_id: &str, namespace: Option<&str>) -> Result<()> {
    pod_results::Session::open(job_id, namespace)?.shutdown()
}

/// Benchmark truth carried by a terminal progress frame, or local detachment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ControllerOutcome {
    Completed,
    Failed,
    Cancelled,
    Detached,
}

/// Terminal progress and the exact controller used for subsequent collection.
pub struct AttachedController {
    pub outcome: ControllerOutcome,
    pub session: Option<pod_results::Session>,
}

/// Stream controller progress after bounded Running-phase startup observation.
pub fn attach_controller(
    job_id: &str,
    namespace: Option<&str>,
    missing_ok: bool,
) -> Result<ControllerOutcome> {
    Ok(attach_controller_session(job_id, namespace, missing_ok)?.outcome)
}

pub fn attach_controller_session(
    job_id: &str,
    namespace: Option<&str>,
    missing_ok: bool,
) -> Result<AttachedController> {
    if let Some(namespace) = namespace {
        ensure_dns_label(namespace, "namespace")?;
    }
    let namespace = resolve_benchmark_namespace(namespace)?;
    let runtime = tokio::runtime::Runtime::new().context("create Kubernetes client runtime")?;
    runtime.block_on(async move {
        let config = load_client_config().await?;
        attach_with_config(config, namespace, job_id, missing_ok, false).await
    })
}

async fn attach_with_config(
    config: config::Loaded,
    namespace: String,
    job_id: &str,
    missing_ok: bool,
    provisional_terminal: bool,
) -> Result<AttachedController> {
    ensure_dns_label(&namespace, "namespace")?;
    let client = create_scoped_kubernetes_client(config.clone())?;
    let detached = || AttachedController {
        outcome: ControllerOutcome::Detached,
        session: None,
    };
    // A job ID is an accepted CR name: a DNS subdomain, as in the lifecycle,
    // results, and shutdown gates; the Pod selector guard stays label-scoped.
    ensure_dns_subdomain(job_id, "job ID")?;
    if lifecycle::wait(client.clone(), &namespace, job_id, missing_ok)
        .await?
        .is_none()
    {
        return Ok(detached());
    }
    let mut retries = 0;
    loop {
        let attempt = tokio::select! {
            signal = tokio::signal::ctrl_c() => {
                signal.context("listen for attach detachment")?;
                return Ok(detached());
            }
            outcome = attach_once(client.clone(), &namespace, job_id, provisional_terminal) => outcome,
        };
        match attempt {
            Ok(Some((outcome, pod))) => {
                return Ok(AttachedController {
                    outcome,
                    session: Some(pod_results::Session::from_pod(config, namespace, &pod)?),
                });
            }
            Ok(None) => tracing::debug!(job_id, retries, "controller progress stream ended"),
            Err(error) => {
                tracing::debug!(%error, job_id, retries, "controller progress stream failed")
            }
        }
        retries += 1;
        anyhow::ensure!(
            retries < ATTACH_MAX_RETRIES,
            "controller progress stream ended without terminal state after {ATTACH_MAX_RETRIES} trials"
        );
        tokio::select! {
            signal = tokio::signal::ctrl_c() => {
                signal.context("listen for attach detachment")?;
                return Ok(detached());
            }
            _ = tokio::time::sleep(attach_backoff(retries)) => {}
        }
    }
}

fn attach_backoff(retry: u32) -> Duration {
    Duration::from_secs((1_u64 << retry.saturating_sub(1).min(5)).min(ATTACH_MAX_BACKOFF_SECONDS))
}

fn terminal_progress_frame(text: &str) -> bool {
    serde_json::from_str::<Value>(text)
        .ok()
        .is_some_and(|frame| {
            frame["message_type"] == "system_state"
                && matches!(
                    frame["state"].as_str(),
                    Some("completed" | "failed" | "cancelled")
                )
        })
}

fn terminal_progress_outcome(text: &str) -> Option<ControllerOutcome> {
    if !terminal_progress_frame(text) {
        return None;
    }
    match serde_json::from_str::<Value>(text).ok()?["state"].as_str()? {
        "completed" => Some(ControllerOutcome::Completed),
        "failed" => Some(ControllerOutcome::Failed),
        "cancelled" => Some(ControllerOutcome::Cancelled),
        _ => None,
    }
}

async fn attach_once(
    client: Client,
    namespace: &str,
    job_id: &str,
    provisional_terminal: bool,
) -> Result<Option<(ControllerOutcome, Pod)>> {
    use futures::{SinkExt, StreamExt};
    use tokio_tungstenite::tungstenite::Message;

    let (_, pod, mut forwarder, port) = controller_port_forward(client, namespace, job_id).await?;
    let stream = forwarder
        .take_stream(port)
        .context("controller port-forward returned no API stream")?;
    let mut websocket = tokio_tungstenite::tungstenite::protocol::WebSocketConfig::default();
    websocket.max_message_size = Some(MAX_WATCH_RECORD_BYTES);
    websocket.max_frame_size = Some(MAX_WATCH_RECORD_BYTES);
    let (mut socket, _) =
        tokio_tungstenite::client_async_with_config("ws://localhost/ws", stream, Some(websocket))
            .await
            .with_context(|| {
                format!(
                    "upgrade controller progress WebSocket for {}",
                    pod.metadata.name.as_deref().unwrap_or("<unnamed>")
                )
            })?;
    socket
        .send(Message::Text(
            "{\"type\":\"subscribe\",\"message_types\":[]}".into(),
        ))
        .await
        .context("subscribe to controller progress")?;
    let mut terminal = None;
    while let Some(frame) = socket.next().await {
        match frame.context("read controller progress frame")? {
            Message::Text(text) => {
                terminal = terminal_progress_outcome(&text);
                if provisional_terminal && terminal.is_some() {
                    let mut frame: Value = serde_json::from_str(&text)?;
                    frame["source"] = Value::String("controller".to_owned());
                    frame["provisional"] = Value::Bool(true);
                    aiperf_core::terminal::output::emit(&format!("{frame}\n"))?;
                } else {
                    aiperf_core::terminal::output::emit(&format!("{text}\n"))?;
                }
                if terminal.is_some() {
                    break;
                }
            }
            Message::Close(_) => break,
            Message::Ping(payload) => socket.send(Message::Pong(payload)).await?,
            _ => {}
        }
    }
    forwarder.abort();
    Ok(terminal.map(|outcome| (outcome, pod)))
}

/// Native pod-log request options retained by the Kubernetes API boundary.
pub struct PodLogOptions<'a> {
    pub pod: Option<&'a str>,
    pub container: Option<&'a str>,
    pub follow: bool,
    pub tail_lines: Option<i64>,
    pub previous: bool,
    pub timestamps: bool,
    /// Order the selected targets by pod name, then container name, instead of
    /// the API's listing order.
    ///
    /// The retained `--output` writer has always grouped a pod's containers by
    /// name, so its file contents must be built in that order. Stdout keeps the
    /// API order the buffered reader emitted.
    pub sort_targets: bool,
}

/// One event in a streamed pod-log walk.
///
/// Bytes are intentionally never decoded before the public command writes them
/// to stdout or a retained output descriptor, so a chunk boundary can fall
/// inside a UTF-8 code point or a log line.
pub enum PodLogEvent<'a> {
    /// A target was selected. `total` is the number of targets this request
    /// selected, so a caller can label multiple streams without buffering them
    /// first. Every `Begin` is followed by zero or more `Chunk` events and
    /// exactly one `End`.
    Begin {
        pod: &'a str,
        container: &'a str,
        total: usize,
    },
    /// Raw bytes from the target's stream. Never empty.
    Chunk {
        pod: &'a str,
        container: &'a str,
        bytes: &'a [u8],
    },
    /// The target's stream ended.
    End { pod: &'a str, container: &'a str },
}

/// Resolve the `(pod, container)` pairs to read logs from, in API order.
///
/// The names come from the API server's Pod list, not from the caller, and
/// `aiperf kube logs --output` uses the pod name as the leaf filename
/// `{pod}.log` beneath the output directory. A real Pod name is a Kubernetes
/// DNS subdomain and a real container name a DNS label, so an entry carrying a
/// path separator, a NUL, or a `.`/`..` component can only come from a broken
/// or hostile peer — and `..` would redirect the write outside the caller's
/// directory, which `open_log_output_file`'s `O_NOFOLLOW` does not stop. Refuse
/// at the boundary the listing crosses, so every consumer (both `logs` and
/// `logs --follow`) is covered; the result-download path already validates
/// remote filenames the same way (`is_safe_result_name`).
fn pod_log_targets(
    pods: &[Pod],
    pod_filter: Option<&str>,
    container_filter: Option<&str>,
    _follow: bool,
) -> Result<Vec<(String, String)>> {
    let mut targets = Vec::new();
    for pod in pods {
        let Some(name) = pod.metadata.name.as_deref() else {
            continue;
        };
        if pod_filter.is_some_and(|filter| filter != name) {
            continue;
        }
        for container in pod.spec.iter().flat_map(|spec| spec.containers.iter()) {
            if container_filter.is_some_and(|filter| filter != container.name) {
                continue;
            }
            ensure_kubernetes_dns_subdomain(name, "pod name returned by the cluster")?;
            ensure_dns_label(&container.name, "container name returned by the cluster")?;
            targets.push((name.to_owned(), container.name.clone()));
        }
    }
    Ok(targets)
}

/// Order targets the way the retained `--output` writer always has: pod name,
/// then container name.
///
/// The buffered writer grouped logs by pod and sorted each pod's containers by
/// name before writing. The streaming walk visits targets in the API's listing
/// order, so the retained path applies this ordering first to keep its file
/// contents byte-identical. Stdout keeps the listing order.
fn order_pod_log_targets(mut targets: Vec<(String, String)>, sort: bool) -> Vec<(String, String)> {
    if sort {
        targets.sort();
    }
    targets
}

/// One direct-mode controller result advertised by its native sidecar.
pub struct PodResultFile {
    pub name: String,
    pub size: u64,
}

/// A direct-mode controller result listing: the advertised files plus the
/// prefix-aware summary/console names the sidecar resolved from the run's
/// recorded `artifacts.prefix` (`None` when that artifact is absent).
pub struct PodResultListing {
    pub files: Vec<PodResultFile>,
    pub summary_filename: Option<String>,
    pub console_filename: Option<String>,
}

struct ControllerForwarder(kube::api::Portforwarder);

impl std::ops::Deref for ControllerForwarder {
    type Target = kube::api::Portforwarder;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for ControllerForwarder {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Drop for ControllerForwarder {
    fn drop(&mut self) {
        self.0.abort();
    }
}

fn controller_pod_selector(job_id: &str) -> String {
    format!(
        "app=aiperf,aiperf.nvidia.com/job-id={job_id},jobset.sigs.k8s.io/replicatedjob-name=controller"
    )
}

/// The controller API port a Pod advertises, or the documented default.
///
/// The operator renders the resolved `AIPERF_K8S_PORT_API_SERVICE` onto the
/// controller Pod as `prometheus.io/port`, so that annotation is the one
/// in-cluster statement of the port the role binds. A Pod without it (direct
/// mode renders no annotation) binds the 9090 default. A malformed annotation
/// also falls back to the default: a scrape annotation must not be able to stop
/// the CLI from reaching a controller whose port it cannot otherwise learn.
///
/// # Version skew
///
/// The CLI and operator ship from one chart and one binary; run them at the
/// same version.
#[must_use]
pub fn controller_api_port(pod: &Pod) -> u16 {
    // Mirrors `aiperf_core::kubernetes_contracts::vocabulary::ports::DEFAULT_API_SERVICE_PORT`.
    // This crate has no edge to the operator-objects crate, and the fallback
    // only fires when the operator rendered no annotation (direct mode), where
    // the role's own default is the same value.
    const DEFAULT_CONTROLLER_API_PORT: u16 = 9090;
    pod.metadata
        .annotations
        .as_ref()
        .and_then(|annotations| annotations.get("prometheus.io/port"))
        .and_then(|raw| raw.trim().parse::<u16>().ok())
        .filter(|port| *port >= 1)
        .unwrap_or(DEFAULT_CONTROLLER_API_PORT)
}

async fn controller_port_forward(
    client: Client,
    namespace: &str,
    job_id: &str,
) -> Result<(kube::Api<Pod>, Pod, ControllerForwarder, u16)> {
    // A job ID is an accepted CR name (DNS subdomain); label values admit
    // dots, so the controller-Pod selector stays honest for dotted names.
    ensure_dns_subdomain(job_id, "job ID")?;
    let pods: Api<Pod> = Api::namespaced(client, namespace);
    let listed = pods
        .list(&ListParams::default().labels(&controller_pod_selector(job_id)))
        .await
        .with_context(|| format!("list controller pods for {job_id} in namespace {namespace}"))?;
    ensure!(
        listed
            .metadata
            .continue_
            .as_ref()
            .is_none_or(String::is_empty),
        "controller progress discovery truncated"
    );
    let pod = lifecycle::select(&listed.items)
        .context("no non-deleting controller Pod is available")?
        .clone();
    let name = pod
        .metadata
        .name
        .as_deref()
        .context("controller has no Pod name")?;
    let port = controller_api_port(&pod);
    let forwarder = pods
        .portforward(name, &[port])
        .await
        .with_context(|| format!("port-forward controller pod {name}"))?;
    Ok((pods, pod, ControllerForwarder(forwarder), port))
}

/// Resolve one client authority for a synchronous public command lifecycle.
pub fn pin_configuration() -> Result<config::PinnedConfigGuard> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    Ok(config::pin(runtime.block_on(load_client_config())?))
}

pub fn create_kubernetes_client(config: Config) -> Result<Client> {
    Client::try_from(config).map_err(|error| {
        // Drop the original source: alternate error-chain formatting must not
        // expose proxy credentials from the SDK's configuration diagnostics.
        anyhow::anyhow!(
            "create Kubernetes API client: {}",
            aiperf_core::model::exchange::redact::redact_error_detail(&error.to_string())
        )
    })
}

/// Build a resolved authority with owned, bounded credential-provider execution.
/// Provider refresh precedes each first attempt; only the resolver's captured
/// local reload source enables interactive credential recovery, never mutations.
pub fn create_scoped_kubernetes_client(loaded: config::Loaded) -> Result<Client> {
    credential::retry::client(loaded)
}

/// Preserve safe credential diagnostics for consumers whose error vocabulary
/// deliberately discards transport details (foreground eval task custody).
/// Only concrete provider conditions are emitted, never arbitrary service text.
pub fn create_scoped_kubernetes_client_with_diagnostics(loaded: config::Loaded) -> Result<Client> {
    let client = create_scoped_kubernetes_client(loaded)?;
    let namespace = client.default_namespace().to_owned();
    let service = tower::service_fn(move |request| {
        let client = client.clone();
        async move {
            let result = client.send(request).await;
            if let Err(kube::Error::Service(source)) = &result {
                let diagnostic = source
                    .downcast_ref::<credential::process::CredentialTimedOut>()
                    .map(ToString::to_string)
                    .or_else(|| {
                        source
                            .downcast_ref::<credential::process::ProviderConfigurationError>()
                            .map(ToString::to_string)
                    });
                if let Some(diagnostic) = diagnostic {
                    let _ = aiperf_core::terminal::output::emit_err(&format!("{diagnostic}\n"));
                }
            }
            result
        }
    });
    Ok(Client::new(service, namespace))
}

/// Whether an error is a terminal local provider condition, not a transient
/// cluster failure. Keep this structural: provider paths may contain text that
/// resembles an authentication or transport error.
pub(crate) fn is_terminal_provider_error(error: &kube::Error) -> bool {
    clone_terminal_provider_error(error).is_some()
}

/// Clone only concrete terminal provider conditions for an invocation-local
/// refusal latch. The private credential types never escape their owner.
pub(crate) fn clone_terminal_provider_error(error: &kube::Error) -> Option<kube::Error> {
    let kube::Error::Service(source) = error else {
        return None;
    };
    if let Some(error) = source.downcast_ref::<credential::process::CredentialTimedOut>() {
        return Some(kube::Error::Service(Box::new(error.clone())));
    }
    source
        .downcast_ref::<credential::process::ProviderConfigurationError>()
        .map(|error| kube::Error::Service(Box::new(error.clone())))
}

tokio::task_local! {
    /// Captured only by clients prepared under an invocation cancellation owner.
    static PROVIDER_CANCELLATION: tokio::sync::watch::Receiver<bool>;
}

/// Bind operator-owned cancellation while capturing provider execution
/// authority. The captured receiver follows later SDK-buffered refreshes too;
/// other client routes retain their existing Ctrl-C handling.
pub(crate) async fn with_provider_cancellation<T>(
    cancellation: tokio::sync::watch::Receiver<bool>,
    operation: impl std::future::Future<Output = T>,
) -> T {
    PROVIDER_CANCELLATION.scope(cancellation, operation).await
}

/// Prepare the first bounded provider execution before returning a client.
/// Explicit eval and operator startup use this to keep credential refusal ahead
/// of local side effects; later expiry refresh retains the captured provider.
pub async fn prepare_scoped_kubernetes_client(loaded: config::Loaded) -> Result<Client> {
    prepare_scoped_kubernetes_client_with_request_timeout(loaded, API_TIMEOUT).await
}

/// Prepare a client with an explicit absolute allowance for each GET/LIST send
/// and response body, independent of connector idle timeouts.
pub async fn prepare_scoped_kubernetes_client_with_request_timeout(
    loaded: config::Loaded,
    request_timeout: Duration,
) -> Result<Client> {
    credential::retry::prepared_client_with_timeout(loaded, request_timeout).await
}

async fn load_client_config() -> Result<config::Loaded> {
    let mut config = config::infer()
        .await
        .context("load Kubernetes client configuration")?;
    // Do not let kubeconfig disable deadlines for control-plane operations.
    // Long-lived public streams reconnect at their command layer instead.
    config.config.connect_timeout = Some(API_TIMEOUT);
    config.config.read_timeout = Some(API_TIMEOUT);
    config.config.write_timeout = Some(API_TIMEOUT);
    Ok(config)
}

/// Resolve the namespace a namespaced kube leaf targets, oracle-shaped
/// (pinned ai-dynamo/aiperf @ 62510dc2b `resolve_benchmark_namespace`,
/// introduced by Python AIPerf commit c3066adff
/// "require an explicit or inherited namespace"): the flag wins, then the
/// invocation-pinned authority's namespace, then the selected kubeconfig
/// context's namespace. Without any of them the command refuses — there is
/// deliberately no fallback, neither kube-rs's `default` nor a product
/// namespace: a benchmark that lands somewhere the user did not name
/// scatters pods and results into a namespace nobody is watching and fails
/// RBAC mid-run instead of at submit time. Every namespaced leaf resolves
/// through this one contract so no consumer can silently diverge.
pub fn resolve_benchmark_namespace(namespace: Option<&str>) -> Result<String> {
    if let Some(namespace) = namespace {
        return Ok(namespace.to_owned());
    }
    if let Some(namespace) = config::pinned_namespace() {
        return Ok(namespace);
    }
    let (kubeconfig, options) = config::selected_local()
        .context("no Kubernetes namespace given; inspect the selected kubeconfig/context or pass --namespace <ns>")?;
    let current = options
        .context
        .as_deref()
        .or(kubeconfig.current_context.as_deref());
    let context_namespace = current.and_then(|current| {
        kubeconfig
            .contexts
            .iter()
            .find(|named| named.name == current)
            .and_then(|named| {
                named
                    .context
                    .as_ref()
                    .and_then(|context| context.namespace.clone())
            })
    });
    context_namespace.ok_or_else(|| {
        anyhow::anyhow!(
            "no Kubernetes namespace given and the active kubeconfig context does not set one; pass --namespace <ns>"
        )
    })
}

async fn client_and_namespace(namespace: Option<&str>) -> Result<(Client, String)> {
    if let Some(namespace) = namespace {
        ensure_dns_label(namespace, "namespace")?;
    }
    let namespace = resolve_benchmark_namespace(namespace)?;
    ensure_dns_label(&namespace, "namespace")?;
    let config = load_client_config().await?;
    Ok((create_scoped_kubernetes_client(config)?, namespace))
}

/// Build a client for operations that carry no benchmark namespace: operator
/// discovery and the operator results proxy resolve the operator install
/// namespace themselves, and the all-namespaces list scopes nothing. These
/// paths must not resolve (or guess) a benchmark namespace at all. The
/// loaded configuration's namespace is still validated: a kubeconfig context
/// carrying an invalid namespace is malformed input and must be refused
/// before any cluster contact rather than surfacing as an apiserver
/// rejection later.
async fn cluster_client() -> Result<Client> {
    let config = load_client_config().await?;
    ensure_dns_label(&config.config.default_namespace, "namespace")?;
    create_scoped_kubernetes_client(config)
}

/// Resolve the namespace selected by the native Kubernetes configuration.
///
/// The public `list --no-all-namespaces` spelling must remain meaningful even
/// when the caller did not provide `--namespace`: it is deliberately distinct
/// from an all-namespaces list and must use the kubeconfig-selected
/// namespace. Like every scoped leaf it refuses when no namespace is
/// selected rather than guessing `default` (`_resolve_list_namespace`:
/// "a scoped list never falls back to `default`").
pub fn default_namespace() -> Result<String> {
    resolve_benchmark_namespace(None)
}

/// The URL the browser opens: the operator UI at the results-server root,
/// matching the oracle's `kube dashboard`. The optional dashboard
/// sidecar stays reachable through the results server's `/dashboard/` proxy.
fn dashboard_url(port: u16) -> String {
    format!("http://127.0.0.1:{port}/")
}

/// Hold a loopback-only native port-forward to the results-server port of the
/// one ready operator pod selected by the installed operator Service.
///
/// Kubernetes port-forward is a pod subresource, not a Service subresource.
/// Resolving through the Service selector makes the selected workload explicit
/// and rejects ambiguous or unready backing pods instead of forwarding to an
/// arbitrary pod in the namespace.
pub fn forward_dashboard(
    operator_namespace: Option<&str>,
    requested_port: Option<u16>,
    open_browser: bool,
) -> Result<()> {
    let runtime = tokio::runtime::Runtime::new().context("create Kubernetes client runtime")?;
    runtime.block_on(async move {
        let client = cluster_client().await?;
        let operator_namespace = operator_namespace.map(str::to_owned);
        dashboard_target(client.clone(), operator_namespace.as_deref()).await?;
        let listener = tokio::net::TcpListener::bind((
            std::net::Ipv4Addr::LOCALHOST,
            requested_port.unwrap_or(0),
        ))
        .await
        .context("bind loopback dashboard port-forward listener")?;
        let port = listener
            .local_addr()
            .context("read loopback dashboard listener address")?
            .port();
        let url = dashboard_url(port);
        println!("Dashboard available at {url}");
        if open_browser {
            open_dashboard(&url)?;
        }
        let permits = Arc::new(tokio::sync::Semaphore::new(MAX_DASHBOARD_CONNECTIONS));
        loop {
            let permit = permits
                .clone()
                .acquire_owned()
                .await
                .context("acquire dashboard connection permit")?;
            let (mut local, _) = listener
                .accept()
                .await
                .context("accept dashboard loopback connection")?;
            let client = client.clone();
            let operator_namespace = operator_namespace.clone();
            tokio::spawn(async move {
                let _permit = permit;
                let (pods, pod, port) =
                    match dashboard_target(client, operator_namespace.as_deref()).await {
                        Ok(target) => target,
                        Err(error) => {
                            tracing::warn!(%error, "resolve dashboard port-forward target");
                            return;
                        }
                    };
                let mut forwarder = match pods.portforward(&pod, &[port]).await {
                    Ok(forwarder) => forwarder,
                    Err(error) => {
                        tracing::warn!(%error, %pod, port, "start dashboard port-forward");
                        return;
                    }
                };
                let Some(mut remote) = forwarder.take_stream(port) else {
                    tracing::warn!(%pod, port, "dashboard port-forward returned no stream");
                    forwarder.abort();
                    return;
                };
                if let Err(error) = tokio::io::copy_bidirectional(&mut local, &mut remote).await {
                    tracing::debug!(%error, %pod, "dashboard port-forward connection ended");
                }
                forwarder.abort();
            });
        }
    })
}

async fn dashboard_target(
    client: Client,
    operator_namespace: Option<&str>,
) -> Result<(Api<Pod>, String, u16)> {
    let (namespace, service_name, _) =
        discover_operator_service(client.clone(), operator_namespace).await?;
    let services: Api<Service> = Api::namespaced(client.clone(), &namespace);
    let service = services
        .get(&service_name)
        .await
        .with_context(|| format!("read operator Service {namespace}/{service_name}"))?;
    let selector = service
        .spec
        .and_then(|spec| spec.selector)
        .filter(|selector| !selector.is_empty())
        .context("operator Service has no pod selector")?;
    let selector = selector
        .iter()
        .map(|(key, value)| format!("{key}={value}"))
        .collect::<Vec<_>>()
        .join(",");
    let pods: Api<Pod> = Api::namespaced(client, &namespace);
    let ready = pods
        .list(&ListParams::default().labels(&selector).limit(100))
        .await
        .with_context(|| format!("list dashboard pods in namespace {namespace}"))?
        .items
        .into_iter()
        .filter(|pod| {
            pod.status.as_ref().is_some_and(|status| {
                status.phase.as_deref() == Some("Running")
                    && status.conditions.as_ref().is_some_and(|conditions| {
                        conditions.iter().any(|condition| {
                            condition.type_ == "Ready" && condition.status == "True"
                        })
                    })
            })
        })
        .collect::<Vec<_>>();
    let pod = match ready.as_slice() {
        [pod] => pod,
        [] => anyhow::bail!(
            "no ready dashboard pod backs operator Service {namespace}/{service_name}"
        ),
        _ => anyhow::bail!(
            "multiple ready dashboard pods back operator Service {namespace}/{service_name}"
        ),
    };
    let name = pod
        .metadata
        .name
        .clone()
        .context("ready dashboard pod has no name")?;
    let port = pod
        .spec
        .as_ref()
        .and_then(|spec| results_server_port(&spec.containers))
        .context("ready operator pod has no valid results-server port")?;
    Ok((pods, name, port))
}

fn open_dashboard(url: &str) -> Result<()> {
    #[cfg(target_os = "macos")]
    let command = ("open", url);
    #[cfg(all(unix, not(target_os = "macos")))]
    let command = ("xdg-open", url);
    #[cfg(windows)]
    let command = ("cmd", url);
    let status = std::process::Command::new(command.0)
        .arg(command.1)
        .status()
        .with_context(|| format!("open dashboard URL {url}"))?;
    anyhow::ensure!(status.success(), "open dashboard URL {url}");
    Ok(())
}

fn results_server_port(containers: &[k8s_openapi::api::core::v1::Container]) -> Option<u16> {
    containers
        .iter()
        .find(|container| container.name == "results-server")
        .and_then(|container| container.ports.as_ref())
        .and_then(|ports| {
            ports
                .iter()
                .find(|port| port.name.as_deref() == Some("results"))
        })
        .and_then(|port| u16::try_from(port.container_port).ok())
}

/// The results-sidecar port a controller Pod declares, or the documented
/// default.
///
/// The JobSet renders the operator's resolved `AIPERF_RESULTS_SIDECAR_PORT`
/// onto the sidecar container as the `results` container port, and the role
/// binds that same value. Reading the declared port is therefore reading the
/// resolved setting: an override moves the bind and the dial together instead
/// of leaving result downloads on a dead literal. A Pod that declares no
/// usable `results` port (a hand-built Pod) keeps the default.
#[must_use]
pub fn results_sidecar_port(pod: &Pod) -> u16 {
    pod.spec
        .as_ref()
        .and_then(|spec| {
            spec.containers.iter().find_map(|container| {
                container
                    .ports
                    .as_ref()?
                    .iter()
                    // Match on the port name across every container on
                    // purpose: operator mode names the container
                    // `results-sidecar` and direct mode names it
                    // `results-server`, and only one container ever declares
                    // a `results` port. Scoping by container name here would
                    // silently break one of the two modes.
                    .find(|port| port.name.as_deref() == Some("results"))
                    .and_then(|port| u16::try_from(port.container_port).ok())
                    .filter(|port| *port >= 1)
            })
        })
        .unwrap_or(
            aiperf_core::kubernetes_contracts::vocabulary::ports::DEFAULT_RESULTS_SIDECAR_PORT,
        )
}

/// The `ApiResource` for one kind this client reads by name.
///
/// Core kinds live in the EMPTY group at `v1`; everything else read through
/// [`get`] is an AIPerf custom resource. Building a `ConfigMap` in the AIPerf
/// group asks the apiserver for `configmaps.aiperf.nvidia.com`, which no RBAC
/// rule can grant — the request 403s and the caller sees a bare
/// "is forbidden" with no hint that the group, not the permission, is wrong.
fn resource(kind: &str) -> ApiResource {
    let (group, version) = match kind {
        "ConfigMap" | "Secret" | "Event" | "Pod" | "Node" | "Namespace" => ("", "v1"),
        _ => (GROUP, VERSION),
    };
    ApiResource::from_gvk(&GroupVersionKind::gvk(group, version, kind))
}

fn jobset_resource() -> ApiResource {
    ApiResource::from_gvk(&GroupVersionKind::gvk(
        JOBSET_GROUP,
        JOBSET_VERSION,
        "JobSet",
    ))
}

fn crd_resource() -> ApiResource {
    ApiResource::from_gvk(&GroupVersionKind::gvk(
        "apiextensions.k8s.io",
        "v1",
        "CustomResourceDefinition",
    ))
}

fn access_review_resource() -> ApiResource {
    ApiResource::from_gvk(&GroupVersionKind::gvk(
        "authorization.k8s.io",
        "v1",
        "SelfSubjectAccessReview",
    ))
}

fn resource_from_document(document: &Value) -> Result<ApiResource> {
    let api_version = document
        .get("apiVersion")
        .and_then(Value::as_str)
        .context("direct Kubernetes resource has no apiVersion")?;
    let kind = document
        .get("kind")
        .and_then(Value::as_str)
        .context("direct Kubernetes resource has no kind")?;
    let (group, version) = api_version
        .split_once('/')
        .map_or(("", api_version), |(group, version)| (group, version));
    Ok(ApiResource::from_gvk(&GroupVersionKind::gvk(
        group, version, kind,
    )))
}

fn resource_identity(document: &Value) -> Result<(String, String)> {
    Ok((
        document
            .get("kind")
            .and_then(Value::as_str)
            .context("direct Kubernetes resource has no kind")?
            .to_owned(),
        document
            .pointer("/metadata/name")
            .and_then(Value::as_str)
            .context("direct Kubernetes resource has no metadata.name")?
            .to_owned(),
    ))
}

fn controller_owner_identity(document: &Value) -> Option<(String, String, String, String)> {
    document
        .pointer("/metadata/ownerReferences")
        .and_then(Value::as_array)?
        .iter()
        .find(|owner| owner.get("controller").and_then(Value::as_bool) == Some(true))
        .and_then(|owner| {
            Some((
                owner.get("apiVersion")?.as_str()?.to_owned(),
                owner.get("kind")?.as_str()?.to_owned(),
                owner.get("name")?.as_str()?.to_owned(),
                owner.get("uid")?.as_str()?.to_owned(),
            ))
        })
}

fn is_exact_controller_owned(desired: &Value, existing: &Value) -> bool {
    const PRIVATE_ANNOTATIONS: &[&str] = &[
        "aiperf.nvidia.com/private-sweep-child",
        "aiperf.nvidia.com/private-run-config",
        "aiperf.nvidia.com/private-run-digest",
        "aiperf.nvidia.com/private-sweep-uid",
        "aiperf.nvidia.com/private-sweep-generation",
        "aiperf.nvidia.com/private-worker-replicas",
        "aiperf.nvidia.com/private-total-workers",
        aiperf_core::kubernetes_contracts::vocabulary::private_annotations::REMOTE_DATASET,
    ];

    let private_identity_matches = PRIVATE_ANNOTATIONS.iter().all(|key| {
        desired
            .pointer(&format!("/metadata/annotations/{}", key.replace('/', "~1")))
            .and_then(Value::as_str)
            .is_some_and(|expected| {
                existing
                    .pointer(&format!("/metadata/annotations/{}", key.replace('/', "~1")))
                    .and_then(Value::as_str)
                    == Some(expected)
            })
    });
    let payload_matches = match desired.get("kind").and_then(Value::as_str) {
        Some("ConfigMap") => {
            desired.get("immutable") == Some(&Value::Bool(true))
                && existing.get("immutable") == Some(&Value::Bool(true))
                && desired.pointer("/data/run_config.json")
                    == existing.pointer("/data/run_config.json")
        }
        Some("AIPerfJob") => {
            let key = "aiperf.nvidia.com/private-child-spec-digest";
            desired
                .pointer(&format!("/metadata/annotations/{}", key.replace('/', "~1")))
                .and_then(Value::as_str)
                .is_some_and(|expected| {
                    existing
                        .pointer(&format!("/metadata/annotations/{}", key.replace('/', "~1")))
                        .and_then(Value::as_str)
                        == Some(expected)
                })
        }
        _ => false,
    };
    controller_owner_identity(desired).is_some()
        && controller_owner_identity(desired) == controller_owner_identity(existing)
        && private_identity_matches
        && payload_matches
        && existing
            .pointer("/metadata/deletionTimestamp")
            .and_then(Value::as_str)
            .is_none()
}

/// Bound the actual carrier create shape before public mode discovery or
/// client construction, including defaults/metadata added by DTO normalization
/// and DynamicObject serialization. Publication privacy remains the producer's
/// typed-run/slot-classifier obligation, not a claim made by this size helper.
pub fn validate_inline_custom_resource(document: &Value) -> Result<Value> {
    aiperf_core::kubernetes_contracts::inline_records::validate_outgoing_cr(document)?;
    ensure!(
        document.get("kind").and_then(Value::as_str) == Some("AIPerfJob"),
        "inline records carriage is not supported for sweeps"
    );
    // Propagate the typed refusal rather than re-rendering it as text: the
    // diagnostic layer maps `InlineRecordsError` to the `spec.inlineRecords`
    // path and code, which a bare message would lose.
    ensure!(
        crate::client::inline_records::carrier(&document["spec"])?.is_some(),
        "inline records carrier is missing"
    );
    let normalized = validate_admitted_custom_resource(document.clone(), "AIPerfJob")
        .map_err(|_| anyhow::anyhow!("invalid inline records Kubernetes job contract"))?;
    let object: DynamicObject = serde_json::from_value(normalized)
        .map_err(|_| anyhow::anyhow!("invalid inline records Kubernetes object"))?;
    let wire = serde_json::to_value(object)?;
    aiperf_core::kubernetes_contracts::inline_records::validate_outgoing_cr(&wire)?;
    Ok(wire)
}

/// Submit one admitted AIPerf custom resource through the Kubernetes API.
pub fn submit(document: Value, namespace: Option<&str>, has_explicit_name: bool) -> Result<Value> {
    preflight::require_unexpired_datasets(&document)?;
    let kind = document
        .get("kind")
        .and_then(Value::as_str)
        .context("submitted Kubernetes resource has no kind")?
        .to_owned();
    // The typed/unstructured envelope boundary: kube-rs's DynamicObject holds
    // `serde_json::Value` data and the apiserver's unstructured decode reads
    // integers as i64, then f64 (never u64), so a recorded identifier beyond
    // the signed 64-bit domain would narrow at the storage boundary and
    // silently collapse distinct ids. Refuse fail-closed BEFORE any cluster
    // contact (a missing kubeconfig must not mask the known-invalid
    // document). The native `aiperf profile` execution path does not cross
    // this boundary.
    if aiperf_core::kubernetes_contracts::contains_int_beyond_i64(&document) {
        // The remedy is capability-specific: only `kube profile` (a single
        // job) has a `--no-operator` direct mode; a sweep has no such flag.
        let remedy = if kind == "AIPerfSweep" {
            "run the workload with native `aiperf profile` instead (wide-identifier sweeps are \
             not operator-supported)"
        } else {
            "re-run with --no-operator (direct mode), which does not cross the operator storage \
             boundary"
        };
        return Err(aiperf_core::terminal::output::usage_error(format!(
            "the operator submission path cannot carry recorded identifiers beyond the signed \
             64-bit integer domain (they would narrow at the operator/apiserver storage \
             boundary); {remedy}"
        )));
    }
    let has_carrier = document.pointer("/spec/inlineRecords").is_some();
    let document = if has_carrier {
        validate_inline_custom_resource(&document)?
    } else {
        document
    };
    let runtime = tokio::runtime::Runtime::new().context("create Kubernetes client runtime")?;
    runtime.block_on(async move {
        let (client, namespace) = client_and_namespace(namespace).await?;
        let document = if has_carrier { document } else { validate_admitted_custom_resource(document, &kind)? };
        preflight::require_remote_dataset_credentials(&document).await?;
        // Readiness is advisory, not routing authority: even a missing or
        // unverifiable reconciler must never switch an operator submission
        // into direct execution.
        let readiness = operator_readiness_check(client.clone()).await;
        if readiness["ok"] != true {
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "WARN AIPerf Operator: {}\n",
                readiness["message"]
                    .as_str()
                    .unwrap_or("readiness not verified")
            ));
        }
        let api: Api<DynamicObject> = Api::namespaced_with(client, &namespace, &resource(&kind));
        let object: DynamicObject = serde_json::from_value(document)
            .context("decode submitted Kubernetes custom resource")?;
        let name = object
            .metadata
            .name
            .as_deref()
            .context("submitted Kubernetes resource has no name")?;
        let prior_removed = if kind == "AIPerfJob" {
            replace_terminal_job(&api, name, &namespace, has_explicit_name, has_carrier.then_some(&object)).await?
        } else {
            false
        };
        let prior_removal = if has_carrier && prior_removed {
            " The prior UID-fenced terminal job was removed."
        } else {
            ""
        };
        let response = if has_carrier {
            strict_carrier_create(&api, &object, false).await
        } else {
            api.create(&PostParams::default(), &object).await
        };
        let created = match response {
            Ok(created) => created,
            Err(kube::Error::Api(error)) if error.code == 409 => {
                let carrier_effect = if has_carrier {
                    " Strict inline records create rejected (HTTP 409); no resource was created by this request and no fallback was attempted."
                } else {
                    ""
                };
                anyhow::bail!(
                    "Cannot create {kind} {namespace}/{name}: the name is already in use \
                     or its prior resource is still deleting. Pass --name to choose \
                     a different name, or delete the existing CR first. \
                     No existing resource was adopted.{carrier_effect}{prior_removal}"
                );
            }
            Err(error) if has_carrier => {
                let effects = match &error {
                    kube::Error::Api(status) if (400..500).contains(&status.code) && status.code != 408 =>
                        "request rejected; no resource was created by this request",
                    _ => "creation effects may be indeterminate",
                };
                anyhow::bail!("Strict inline records create failed ({}); {effects}.{prior_removal} Inspect the exact name before retrying; no existing resource was adopted and no fallback was attempted", carrier_error_class(&error));
            }
            Err(error) => {
                return Err(error).with_context(|| format!("create {kind} {namespace}/{name}"));
            }
        };
        if has_carrier {
            verify_created_carrier(&api, &object, &created, &namespace)
                .await
                .map_err(|error| if prior_removed {
                    error.context("the prior UID-fenced terminal job was removed")
                } else {
                    error
                })?;
        }
        serde_json::to_value(created).context("encode Kubernetes API response")
    })
}

fn carrier_error_class(error: &kube::Error) -> String {
    match error {
        kube::Error::Api(status) => format!("HTTP {}", status.code),
        _ => "transport or response failure".to_owned(),
    }
}

fn carrier_api_context(error: kube::Error, carrier: bool, action: &'static str) -> anyhow::Error {
    if carrier {
        anyhow::anyhow!(
            "{action} failed ({}); inspect resource state before retrying",
            carrier_error_class(&error)
        )
    } else {
        anyhow::Error::new(error)
    }
}

/// kube 0.98 PostParams has no field-validation member. Build the same
/// namespaced create request and add the required query directive explicitly;
/// using PATCH instead would require new authority and hit immutability.
fn strict_carrier_create_request(
    resource_url: &str,
    object: &DynamicObject,
    dry_run: bool,
) -> std::result::Result<http::Request<Vec<u8>>, kube::Error> {
    let bytes = serde_json::to_vec(object).map_err(kube::Error::SerdeError)?;
    if bytes.len() > aiperf_core::kubernetes_contracts::inline_records::MAX_INLINE_RECORDS_CR_BYTES
    {
        return Err(kube::Error::BuildRequest(
            kube::core::request::Error::Validation(
                "inline records outgoing resource exceeds carriage budget".to_owned(),
            ),
        ));
    }
    let mut request = kube::core::Request::new(resource_url)
        .create(
            &PostParams {
                dry_run,
                ..PostParams::default()
            },
            bytes,
        )
        .map_err(kube::Error::BuildRequest)?;
    // kube-core 0.98 initializes its form serializer with a trailing `?`,
    // so its first populated pair has a leading `&`. Remove that empty
    // component while retaining every actual typed PostParams directive.
    let query = request
        .uri()
        .query()
        .map(|query| query.trim_start_matches('&'))
        .filter(|query| !query.is_empty())
        .map(|query| format!("{query}&"))
        .unwrap_or_default();
    let uri = format!("{}?{query}fieldValidation=Strict", request.uri().path())
        .parse()
        .map_err(|_| {
            kube::Error::BuildRequest(kube::core::request::Error::Validation(
                "invalid Strict create URI".to_owned(),
            ))
        })?;
    *request.uri_mut() = uri;
    request.extensions_mut().insert("create");
    Ok(request)
}

async fn strict_carrier_create(
    api: &Api<DynamicObject>,
    object: &DynamicObject,
    dry_run: bool,
) -> std::result::Result<DynamicObject, kube::Error> {
    let request = strict_carrier_create_request(api.resource_url(), object, dry_run)?;
    send_carrier_request(&api.clone().into_client(), request, API_TIMEOUT).await
}

fn unverified_carrier_response() -> kube::Error {
    kube::Error::BuildRequest(kube::core::request::Error::Validation(
        "inline records response could not be verified".to_owned(),
    ))
}

/// Client.request logs raw malformed bodies and API Status details upstream.
/// Use its same pinned transport without those decoders: one send/read deadline,
/// checked 4 MiB aggregate response cap, and exclusively closed diagnostics.
async fn send_carrier_request<T: serde::de::DeserializeOwned>(
    client: &Client,
    request: http::Request<Vec<u8>>,
    timeout: Duration,
) -> std::result::Result<T, kube::Error> {
    use http_body_util::BodyExt as _;
    tokio::time::timeout(timeout, async {
        let response = client
            .send(request.map(kube::client::Body::from))
            .await
            .map_err(|_| unverified_carrier_response())?;
        let status = response.status();
        if !status.is_success() {
            // Headers establish the HTTP class; error bodies provide no needed
            // authority and may echo private carrier text. Drop, never log them.
            return Err(kube::Error::Api(kube::core::ErrorResponse {
                status: "Failure".to_owned(),
                code: status.as_u16(),
                reason: "RequestRejected".to_owned(),
                message: "inline records request rejected".to_owned(),
            }));
        }
        let mut body = response.into_body();
        let mut bytes = Vec::new();
        while let Some(frame) = body.frame().await {
            let frame = frame.map_err(|_| unverified_carrier_response())?;
            if let Ok(data) = frame.into_data() {
                if data.len() > (4 * 1024 * 1024_usize).saturating_sub(bytes.len()) {
                    return Err(unverified_carrier_response());
                }
                bytes.extend_from_slice(&data);
            }
        }
        serde_json::from_slice(&bytes).map_err(|_| unverified_carrier_response())
    })
    .await
    .map_err(|_| unverified_carrier_response())?
}

async fn replacement_get(
    api: &Api<DynamicObject>,
    name: &str,
    carrier: bool,
) -> std::result::Result<Option<DynamicObject>, kube::Error> {
    if !carrier {
        return api.get_opt(name).await;
    }
    let request = kube::core::Request::new(api.resource_url())
        .get(name, &kube::api::GetParams::default())
        .map_err(kube::Error::BuildRequest)?;
    match send_carrier_request(&api.clone().into_client(), request, API_TIMEOUT).await {
        Err(kube::Error::Api(status)) if status.code == 404 => Ok(None),
        result => result.map(Some),
    }
}

async fn replacement_delete(
    api: &Api<DynamicObject>,
    name: &str,
    params: &DeleteParams,
    carrier: bool,
) -> std::result::Result<(), kube::Error> {
    if !carrier {
        return api.delete(name, params).await.map(|_| ());
    }
    let request = kube::core::Request::new(api.resource_url())
        .delete(name, params)
        .map_err(kube::Error::BuildRequest)?;
    send_carrier_request::<Value>(&api.clone().into_client(), request, API_TIMEOUT)
        .await
        .map(|_| ())
}

fn exact_carrier_echo(expected: &DynamicObject, response: &DynamicObject) -> bool {
    let expected = expected.data.pointer("/spec/inlineRecords");
    expected.is_some() && expected == response.data.pointer("/spec/inlineRecords")
}

async fn probe_carrier_admission(
    api: &Api<DynamicObject>,
    object: &DynamicObject,
    generated_name: bool,
) -> Result<()> {
    let mut probe = object.clone();
    if generated_name {
        probe.metadata.name = None;
        probe.metadata.generate_name = Some("aiperf-inline-probe-".to_owned());
    }
    aiperf_core::kubernetes_contracts::inline_records::validate_outgoing_cr(
        &serde_json::to_value(&probe)?,
    )?;
    for attempt in 0..3 {
        match strict_carrier_create(api, &probe, true).await {
            Ok(response) => {
                ensure!(
                    exact_carrier_echo(object, &response),
                    "Strict inline records dry-run did not echo the exact carrier; no terminal resource was deleted and no real create was attempted"
                );
                return Ok(());
            }
            Err(kube::Error::Api(error)) if generated_name && error.code == 409 && attempt < 2 => {
                continue;
            }
            Err(error) => anyhow::bail!(
                "Strict inline records dry-run refused or could not be verified ({}); inspect schema/admission support. No terminal resource was deleted and no real create was attempted",
                carrier_error_class(&error)
            ),
        }
    }
    anyhow::bail!("Strict inline records dry-run probe exhausted; no replacement attempted")
}

async fn verify_created_carrier(
    api: &Api<DynamicObject>,
    expected: &DynamicObject,
    created: &DynamicObject,
    namespace: &str,
) -> Result<()> {
    let identity = created.metadata.name.as_deref() == expected.metadata.name.as_deref()
        && created.metadata.namespace.as_deref() == Some(namespace);
    let uid = created
        .metadata
        .uid
        .as_deref()
        .filter(|value| !value.is_empty());
    let version = created
        .metadata
        .resource_version
        .as_deref()
        .filter(|value| !value.is_empty());
    ensure!(
        identity && uid.is_some() && version.is_some(),
        "Strict inline records create acknowledgment has no trustworthy exact identity; effects are indeterminate. No name-only cleanup or fallback was attempted"
    );
    if exact_carrier_echo(expected, created) {
        return Ok(());
    }
    let name = created
        .metadata
        .name
        .as_deref()
        .context("missing acknowledged name")?;
    let params = DeleteParams {
        preconditions: Some(Preconditions {
            uid: uid.map(str::to_owned),
            resource_version: version.map(str::to_owned),
        }),
        ..DeleteParams::default()
    };
    match replacement_delete(api, name, &params, true).await {
        Ok(_) => anyhow::bail!(
            "Strict inline records create changed or dropped the carrier; UID/resourceVersion-fenced rollback requested, not confirmed complete. Reconciliation may have raced; inspect effects before retrying. No fallback was attempted"
        ),
        Err(_) => anyhow::bail!(
            "Strict inline records create changed or dropped the carrier; fenced rollback failed and effects are indeterminate. Inspect effects before retrying; no fallback was attempted"
        ),
    }
}

async fn replace_terminal_job(
    api: &Api<DynamicObject>,
    name: &str,
    namespace: &str,
    has_explicit_name: bool,
    carrier_object: Option<&DynamicObject>,
) -> Result<bool> {
    let Some(existing) = replacement_get(api, name, carrier_object.is_some())
        .await
        .map_err(|error| {
            carrier_api_context(error, carrier_object.is_some(), "read prior AIPerfJob")
        })
        .with_context(|| format!("read prior AIPerfJob {namespace}/{name}"))?
    else {
        if let Some(object) = carrier_object {
            probe_carrier_admission(api, object, false).await?;
        }
        return Ok(false);
    };
    if carrier_object.is_some() {
        ensure!(
            existing.metadata.name.as_deref() == Some(name)
                && existing.metadata.namespace.as_deref() == Some(namespace)
                && existing
                    .metadata
                    .uid
                    .as_deref()
                    .is_some_and(|value| !value.is_empty())
                && existing
                    .metadata
                    .resource_version
                    .as_deref()
                    .is_some_and(|value| !value.is_empty())
                && existing.metadata.deletion_timestamp.is_none(),
            "prior inline records job has no trustworthy exact identity; refusing probe or replacement"
        );
    }
    // The fixed native default can collide across unrelated configurations.
    // Until naming is resolved, only user-chosen names authorize replacement.
    ensure!(
        has_explicit_name,
        "AIPerfJob {namespace}/{name} already exists under the fixed default name. \
         Pass --name to choose a different name, or delete the existing CR first \
         using the same Kubernetes context. Unnamed jobs are never replaced."
    );
    let phase = existing
        .data
        .pointer("/status/phase")
        .and_then(Value::as_str);
    let phase_label = phase
        .filter(|phase| !phase.is_empty())
        .unwrap_or("present without a reported phase")
        .chars()
        .take(64)
        .map(|character| {
            if character.is_ascii_graphic() || character == ' ' {
                character
            } else {
                '?'
            }
        })
        .collect::<String>();
    let phase_label = if carrier_object.is_some() {
        [
            "Pending",
            "Queued",
            "Initializing",
            "Running",
            "Completed",
            "Failed",
            "Cancelled",
        ]
        .into_iter()
        .find(|known| phase.is_some_and(|phase| phase.eq_ignore_ascii_case(known)))
        .unwrap_or("unknown/unsupported")
    } else {
        phase_label.as_str()
    };
    ensure!(
        phase.is_some_and(|phase| ["Completed", "Failed", "Cancelled"]
            .iter()
            .any(|terminal| phase.eq_ignore_ascii_case(terminal))),
        "AIPerfJob {name} is already {phase_label}. Delete it first: \
         kubectl delete aiperfjob {name} -n {namespace} \
         (use the same Kubernetes context)"
    );
    let uid = existing
        .metadata
        .uid
        .context("prior AIPerfJob has no UID; refusing replacement")?;
    let version = existing
        .metadata
        .resource_version
        .context("prior AIPerfJob has no resourceVersion; refusing replacement")?;
    if let Some(object) = carrier_object {
        probe_carrier_admission(api, object, true).await?;
    }
    // Fence both identity and status so a concurrent replacement or transition
    // cannot turn a terminal-only resubmit into deletion of a running job.
    let params = DeleteParams {
        preconditions: Some(Preconditions {
            uid: Some(uid.clone()),
            resource_version: Some(version),
        }),
        ..DeleteParams::default()
    };
    replacement_delete(api, name, &params, carrier_object.is_some())
        .await
        .map_err(|error| {
            carrier_api_context(
                error,
                carrier_object.is_some(),
                "delete prior terminal AIPerfJob",
            )
        })
        .with_context(|| {
            format!(
                "replace terminal AIPerfJob {namespace}/{name}; resource changed \
             or deletion was denied, inspect it before retrying"
            )
        })?;
    let _ =
        aiperf_core::terminal::output::emit_err(&format!("Replacing terminal AIPerfJob {name}\n"));
    tokio::time::timeout(API_TIMEOUT, async {
        loop {
            match replacement_get(api, name, carrier_object.is_some())
                .await
                .map_err(|error| {
                    carrier_api_context(
                        error,
                        carrier_object.is_some(),
                        "wait for prior AIPerfJob deletion",
                    )
                })
                .with_context(|| format!("wait for prior AIPerfJob {namespace}/{name} deletion"))?
            {
                None => return Ok(()),
                Some(current) => ensure!(
                    current.metadata.uid.as_deref() == Some(uid.as_str()),
                    "AIPerfJob {namespace}/{name} was concurrently replaced; refusing resubmit"
                ),
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    })
    .await
    .context("terminal AIPerfJob is still deleting; inspect finalizers before retrying")??;
    Ok(true)
}

/// Probe the cluster for the AIPerfJob CRD to select operator versus direct
/// mode for a real run with no explicit mode flag. `Ok(true)`
/// selects operator mode; `Ok(false)` falls back to direct mode. A 403 or
/// any other probe failure aborts the run with a named remedy — the
/// execution mode must never silently downgrade on an ambiguous answer.
pub fn operator_available() -> Result<bool> {
    const AIPERF_JOB_CRD: &str = "aiperfjobs.aiperf.nvidia.com";
    let runtime = tokio::runtime::Runtime::new().context("create Kubernetes client runtime")?;
    runtime.block_on(async move {
        let client = cluster_client().await?;
        let crds: Api<DynamicObject> = Api::all_with(client, &crd_resource());
        match crds.get(AIPERF_JOB_CRD).await {
            Ok(_) => {
                let _ = aiperf_core::terminal::output::emit_err(
                    "AIPerfJob CRD detected, using operator mode\n",
                );
                Ok(true)
            }
            Err(kube::Error::Api(response)) if response.code == 404 => {
                let _ = aiperf_core::terminal::output::emit_err(
                    "AIPerfJob CRD not found, deploying directly (no operator)\n",
                );
                Ok(false)
            }
            Err(kube::Error::Api(response)) if response.code == 403 => {
                anyhow::bail!(
                    "Cannot determine operator presence: reading the AIPerfJob CRD \
                     ({AIPERF_JOB_CRD}) was denied (HTTP 403). The operator may be \
                     installed but your RBAC lacks 'customresourcedefinitions get'. \
                     Re-run with --operator to force operator deploy, --no-operator \
                     to force direct deploy, or grant CRD-read access."
                )
            }
            Err(error) => {
                let detail = match &error {
                    kube::Error::Api(response) => format!("HTTP {}", response.code),
                    other => other.to_string(),
                };
                anyhow::bail!(
                    "Cannot determine operator presence: reading the AIPerfJob CRD \
                     ({AIPERF_JOB_CRD}) failed ({detail}). Re-run with --operator \
                     to force operator deploy, --no-operator to force direct deploy, \
                     or retry once the apiserver is healthy."
                )
            }
        }
    })
}

fn validate_admitted_custom_resource(document: Value, kind: &str) -> Result<Value> {
    let bytes = serde_json::to_vec(&document).context("encode Kubernetes custom resource")?;
    match kind {
        "AIPerfJob" => {
            let resource = AIPerfJob::decode(&bytes).context("validate AIPerfJob contract")?;
            serde_json::to_value(resource).context("encode validated AIPerfJob contract")
        }
        "AIPerfSweep" => {
            let resource = AIPerfSweep::decode(&bytes).context("validate AIPerfSweep contract")?;
            serde_json::to_value(resource).context("encode validated AIPerfSweep contract")
        }
        _ => anyhow::bail!("unsupported AIPerf custom-resource kind {kind:?}"),
    }
}

/// The caller whose resource lifecycle determines conflict remediation.
#[derive(Clone, Copy)]
pub enum SubmissionContext {
    Direct,
    SweepChild,
}

/// Create a direct-mode manifest stream or an operator sweep's private children.
/// A later creation failure removes exactly the resources created by this call
/// in reverse order. On an apiserver 409, an already-existing resource is
/// adopted only when its controller owner, private identity annotations, and
/// immutable/configuration projection match the requested object.
pub fn submit_documents(
    documents: &[Value],
    namespace: Option<&str>,
    context: SubmissionContext,
) -> Result<Vec<Value>> {
    let runtime = tokio::runtime::Runtime::new().context("create Kubernetes client runtime")?;
    runtime.block_on(async move {
        let (client, namespace) = client_and_namespace(namespace).await?;
        if matches!(context, SubmissionContext::Direct) {
            return direct::submit(client, &namespace, documents).await;
        }
        sweep_children::submit(client, &namespace, documents).await
    })
}

/// One pod-log selection: the pods the job label matched, the pods the
/// `--pod` filter kept, and the targets the `--container` filter then selected.
///
/// The counts are kept separate because an empty selection means different
/// things: zero `pods_matched` is the routine garbage-collected case (or an
/// absent job), zero `pods_selected` is a `--pod` filter that matched no pod,
/// and zero `targets` with selected pods is a `--container` filter that matched
/// no container (`logs.py:238-241` @ `a56e9873`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PodLogs {
    /// Pods the job label matched, before any filter.
    pub pods_matched: usize,
    /// Of those, the named pods the `--pod` filter kept (all named pods
    /// without one).
    pub pods_selected: usize,
    /// `(pod, container)` targets selected after both filters.
    pub targets: usize,
}

/// Count the named pods a `--pod` filter keeps, mirroring the pod-level skip
/// in [`pod_log_targets`]: filtering is pod-first, so this is what tells a pod
/// typo apart from a container typo when no target survives.
fn count_selected_pods(pods: &[Pod], pod_filter: Option<&str>) -> usize {
    pods.iter()
        .filter_map(|pod| pod.metadata.name.as_deref())
        .filter(|name| pod_filter.is_none_or(|filter| filter == *name))
        .count()
}

/// Collect a complete LIST without truncating a healthy large inventory.
/// `missing_is_empty` preserves the CRD-absent inventory contract; a later
/// page failing remains an error rather than returning a partial collection.
async fn list_all_pages<K>(
    api: &Api<K>,
    list_params: &ListParams,
    description: &str,
    missing_is_empty: bool,
) -> Result<Vec<K>>
where
    K: Clone + serde::de::DeserializeOwned + fmt::Debug,
{
    let mut items = Vec::new();
    let mut continue_token: Option<String> = None;
    let mut seen_continue_tokens = std::collections::HashSet::new();
    loop {
        let params = match &continue_token {
            Some(token) => list_params.clone().continue_token(token),
            None => list_params.clone(),
        };
        let listed = match api.list(&params).await {
            Ok(listed) => listed,
            Err(kube::Error::Api(response))
                if response.code == 404 && missing_is_empty && continue_token.is_none() =>
            {
                return Ok(Vec::new());
            }
            Err(error) => return Err(error.into()),
        };
        items.extend(listed.items);
        match listed.metadata.continue_.filter(|token| !token.is_empty()) {
            Some(next) => {
                // No continuation token may recur, even as part of a cycle
                // spanning multiple distinct tokens.
                ensure!(
                    seen_continue_tokens.insert(next.clone()),
                    "{description} LIST repeated a continuation token; the collection cannot be paged"
                );
                continue_token = Some(next);
            }
            None => return Ok(items),
        }
    }
}

/// Select benchmark pods through the accepted owner label and stream their raw
/// log bytes to `sink`, without invoking `kubectl` or decoding the bytes as
/// UTF-8.
///
/// Each target is read in fixed-size chunks and handed to `sink` as it arrives,
/// so peak memory is one chunk rather than the sum of every selected pod's log.
/// A sink error stops the walk and is returned unchanged.
///
/// `preflight` receives the whole ordered selection before the first stream is
/// opened, so a caller that writes one file per target can refuse a name it
/// cannot represent before it changes any file. Validating lazily per target
/// instead would surface a late bad name only after an earlier target's output
/// had already been written.
///
/// The returned [`PodLogs`] carries both the number of pods the job label
/// matched and the number of targets the filters selected; `targets == 0` means
/// nothing was streamed, which the caller reports rather than treating as
/// success.
pub fn pod_logs<F, P>(
    job_id: &str,
    namespace: Option<&str>,
    options: PodLogOptions<'_>,
    preflight: P,
    sink: F,
) -> Result<PodLogs>
where
    P: FnOnce(&[(String, String)]) -> Result<()>,
    F: FnMut(PodLogEvent<'_>) -> Result<()>,
{
    ensure_dns_subdomain(job_id, "job ID")?;
    if let Some(pod) = options.pod {
        ensure_dns_label(pod, "pod")?;
    }
    if let Some(container) = options.container {
        ensure_dns_label(container, "container")?;
    }
    let runtime = tokio::runtime::Runtime::new().context("create Kubernetes client runtime")?;
    runtime.block_on(async move {
        let (client, namespace) = client_and_namespace(namespace).await?;
        let pods: Api<Pod> = Api::namespaced(client, &namespace);
        let listed = list_all_pages(
            &pods,
            &ListParams::default()
                .labels(&format!("aiperf.nvidia.com/job-id={job_id}"))
                .limit(MAX_INVENTORY_PAGE),
            "pods",
            false,
        )
        .await
        .with_context(|| format!("list pods for {job_id} in namespace {namespace}"))?;
        let targets = pod_log_targets(&listed, options.pod, options.container, options.follow)?;
        let targets = order_pod_log_targets(targets, options.sort_targets);
        let total = targets.len();
        let pods = &pods;
        let options = &options;
        let namespace = &namespace;
        stream_selected_targets(
            &targets,
            preflight,
            |name, container| {
                let name = name.to_owned();
                let container = container.to_owned();
                Box::pin(async move {
                    let stream = pods
                        .log_stream(
                            &name,
                            &LogParams {
                                container: Some(container.clone()),
                                follow: options.follow,
                                tail_lines: options.tail_lines,
                                previous: options.previous,
                                timestamps: options.timestamps,
                                ..LogParams::default()
                            },
                        )
                        .await
                        .with_context(|| {
                            format!(
                                "stream logs for pod {name}/{container} in namespace {namespace}"
                            )
                        })?;
                    Ok(Box::new(stream) as Box<dyn futures::AsyncRead + Unpin + '_>)
                })
            },
            sink,
        )
        .await?;
        Ok(PodLogs {
            pods_matched: listed.len(),
            pods_selected: count_selected_pods(&listed, options.pod),
            targets: total,
        })
    })
}

/// A stream opened for one selected target, boxed so [`stream_selected_targets`]
/// can stay generic over the API's stream type.
type OpenedLogStream<'a> = Box<dyn futures::AsyncRead + Unpin + 'a>;

/// The future that opens one target's log stream.
type OpenLogStream<'a> =
    std::pin::Pin<Box<dyn std::future::Future<Output = Result<OpenedLogStream<'a>>> + 'a>>;

/// Stream every selected target into `sink`, after handing the whole ordered
/// selection to `preflight`.
///
/// Split out from [`pod_logs`] so the ordering property is testable without an
/// API server: `preflight` sees every selected name before the first stream is
/// opened, so a caller can refuse a name before any of its files are changed.
async fn stream_selected_targets<'a, P, O, F>(
    targets: &[(String, String)],
    preflight: P,
    mut open: O,
    mut sink: F,
) -> Result<()>
where
    P: FnOnce(&[(String, String)]) -> Result<()>,
    O: FnMut(&str, &str) -> OpenLogStream<'a>,
    F: FnMut(PodLogEvent<'_>) -> Result<()>,
{
    preflight(targets)?;
    let total = targets.len();
    for (name, container) in targets {
        let mut stream: OpenedLogStream<'a> = open(name, container).await?;
        sink(PodLogEvent::Begin {
            pod: name,
            container,
            total,
        })?;
        stream_log(&mut stream, name, container, MAX_POD_LOG_BYTES, &mut sink).await?;
        sink(PodLogEvent::End {
            pod: name,
            container,
        })?;
    }
    Ok(())
}

/// The most bytes a single pod log may deliver before the read is refused.
///
/// This is the same 2 GiB the result-artifact transports use
/// ([`results_policy::MAX_ARTIFACT_BYTES`]), and the same refusal the single-target
/// case. Streaming means the bound no longer protects memory — one chunk is live
/// at a time — so it is now a deliberate per-target *policy* limit rather than an
/// out-of-memory guard. The refusal names the alternatives so a legitimate large
/// log is still reachable through `--tail` or `--follow`.
const MAX_POD_LOG_BYTES: u64 = results_policy::MAX_ARTIFACT_BYTES;

/// Stream one target's log into `sink` in [`POD_LOG_CHUNK_BYTES`] chunks,
/// refusing a response past `maximum` bytes.
///
/// Split out from [`pod_logs`] so both properties are testable without an API
/// server: a buffering implementation would not call `sink` until the stream
/// ended, and the byte bound is checked as the bytes arrive rather than against
/// a prior `metadata().len()`.
async fn stream_log<R, F>(
    stream: &mut R,
    name: &str,
    container: &str,
    maximum: u64,
    sink: &mut F,
) -> Result<()>
where
    R: futures::AsyncRead + Unpin,
    F: FnMut(PodLogEvent<'_>) -> Result<()>,
{
    let mut buffer = [0_u8; POD_LOG_CHUNK_BYTES];
    let mut total = 0_u64;
    loop {
        let count = stream
            .read(&mut buffer)
            .await
            .with_context(|| format!("read log stream for pod {name}/{container}"))?;
        if count == 0 {
            return Ok(());
        }
        total += count as u64;
        ensure!(
            total <= maximum,
            "pod log for {name}/{container} exceeds the {maximum} byte read limit; use --tail or --follow"
        );
        sink(PodLogEvent::Chunk {
            pod: name,
            container,
            bytes: &buffer[..count],
        })?;
    }
}

/// Incrementally follow selected pod logs. Chunks are bounded to 64 KiB and
/// delivered as raw bytes; Ctrl-C cancels all active streams and propagates
/// stream errors to the caller.
pub fn follow_pod_logs<F>(
    job_id: &str,
    namespace: Option<&str>,
    options: PodLogOptions<'_>,
    mut on_chunk: F,
) -> Result<i32>
where
    F: FnMut(&str, &str, &[u8]) -> Result<()>,
{
    ensure_dns_subdomain(job_id, "job ID")?;
    if let Some(pod) = options.pod {
        ensure_dns_label(pod, "pod")?;
    }
    if let Some(container) = options.container {
        ensure_dns_label(container, "container")?;
    }
    let runtime = tokio::runtime::Runtime::new().context("create Kubernetes client runtime")?;
    runtime.block_on(async move {
        let (client, namespace) = client_and_namespace(namespace).await?;
        let pods: Api<Pod> = Api::namespaced(client, &namespace);
        let listed = list_all_pages(
            &pods,
            &ListParams::default()
                .labels(&format!("aiperf.nvidia.com/job-id={job_id}"))
                .limit(MAX_INVENTORY_PAGE),
            "pods",
            false,
        )
        .await
        .with_context(|| format!("list pods for {job_id} in namespace {namespace}"))?;
        let targets = pod_log_targets(&listed, options.pod, options.container, true)?;
        if targets.is_empty() {
            return Err(anyhow::Error::new(MissingLogTarget {
                selection: PodLogs {
                    pods_matched: listed.len(),
                    pods_selected: count_selected_pods(&listed, options.pod),
                    targets: 0,
                },
            }));
        }
        if targets.len() > 1 {
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "warning: following first target {}/{} of {} matches; use --pod and --container to select explicitly\n",
                targets[0].0,
                targets[0].1,
                targets.len(),
            ));
        }
        let (name, container) = &targets[0];
        let mut stream = pods
            .log_stream(
                name,
                &LogParams {
                    container: Some(container.clone()),
                    follow: true,
                    tail_lines: options.tail_lines,
                    previous: options.previous,
                    timestamps: options.timestamps,
                    ..LogParams::default()
                },
            )
            .await
            .with_context(|| format!("stream logs for pod {name}/{container} in namespace {namespace}"))?;
        let mut buffer = [0_u8; POD_LOG_CHUNK_BYTES];
        loop {
            tokio::select! {
                result = stream.read(&mut buffer) => {
                    let count = result.with_context(|| format!("read log stream for pod {name}/{container}"))?;
                    if count == 0 {
                        break;
                    }
                    on_chunk(name, container, &buffer[..count])?;
                }
                _ = tokio::signal::ctrl_c() => {
                    return Ok(130);
                }
            }
        }
        on_chunk(name, container, &[])?;
        Ok(0)
    })
}

/// Whether an addressed benchmark resource still exists after its pods have
/// been garbage-collected. AIPerfJob, AIPerfSweep, and direct-mode JobSet
/// targets all remain valid log targets even when no pod is left to query.
pub fn benchmark_exists(job_id: &str, namespace: Option<&str>) -> Result<bool> {
    ensure_dns_subdomain(job_id, "job ID")?;
    let runtime = tokio::runtime::Runtime::new().context("create Kubernetes client runtime")?;
    runtime.block_on(async move {
        let (client, namespace) = client_and_namespace(namespace).await?;
        for kind in ["AIPerfJob", "AIPerfSweep"] {
            let api: Api<DynamicObject> =
                Api::namespaced_with(client.clone(), &namespace, &resource(kind));
            if api
                .get_opt(job_id)
                .await
                .with_context(|| format!("check {kind} {job_id} in namespace {namespace}"))?
                .is_some()
            {
                return Ok(true);
            }
        }
        let jobsets: Api<DynamicObject> =
            Api::namespaced_with(client.clone(), &namespace, &jobset_resource());
        let selector = format!("aiperf.nvidia.com/job-id={job_id}");
        match jobsets.list(&ListParams::default().labels(&selector)).await {
            Ok(listed) if !listed.items.is_empty() => return Ok(true),
            Ok(_) => {}
            Err(kube::Error::Api(error)) if error.code == 404 => {}
            Err(error) => {
                return Err(error)
                    .with_context(|| format!("check JobSet {job_id} in namespace {namespace}"));
            }
        }
        match jobsets
            .list(&ListParams::default().fields(&format!("metadata.name={job_id}")))
            .await
        {
            Ok(listed) => Ok(!listed.items.is_empty()),
            Err(kube::Error::Api(error)) if error.code == 404 => Ok(false),
            Err(error) => Err(error)
                .with_context(|| format!("check JobSet {job_id} in namespace {namespace}")),
        }
    })
}

/// Query the epoch-pinned results API through the Kubernetes Service proxy.
/// The proxy keeps the client on the current cluster trust boundary: an
/// untrusted CR annotation can never redirect it to another host or pod.
pub fn result_runs(
    job_namespace: &str,
    job_id: &str,
    operator_namespace: Option<&str>,
) -> Result<Value> {
    ensure_dns_label(job_namespace, "result namespace")?;
    ensure_dns_subdomain(job_id, "result job ID")?;
    let runtime = tokio::runtime::Runtime::new().context("create Kubernetes client runtime")?;
    runtime.block_on(async move {
        let client = cluster_client().await?;
        let (service_namespace, service_name, service_port) =
            discover_operator_service(client.clone(), operator_namespace).await?;
        let path = result_proxy_path(
            &service_namespace,
            &service_name,
            service_port,
            &format!("/api/v1/results/{job_namespace}/{job_id}/runs"),
        );
        let request = kube::core::Request::new(path)
            .list(&ListParams::default())
            .context("build results Service-proxy request")?;
        client
            .request(request)
            .await
            .with_context(|| format!("query retained runs for {job_namespace}/{job_id}"))
    })
}

/// Read a bounded operator results endpoint through the selected Service proxy.
/// Callers construct routes only from validated resource names, epochs and paths.
pub fn operator_result_bytes(
    endpoint: &str,
    operator_namespace: Option<&str>,
    maximum: u64,
) -> Result<Vec<u8>> {
    ensure!(
        endpoint.starts_with("/api/v1/")
            && !endpoint.contains("..")
            && endpoint.len() <= 4096
            && endpoint.bytes().all(|byte| byte.is_ascii_alphanumeric()
                || matches!(byte, b'/' | b'-' | b'_' | b'.' | b'?' | b'=')),
        "unsafe operator results endpoint"
    );
    read_operator_result_bytes(endpoint, operator_namespace, maximum)
}

fn read_operator_result_bytes(
    endpoint: &str,
    operator_namespace: Option<&str>,
    maximum: u64,
) -> Result<Vec<u8>> {
    anyhow::ensure!(
        maximum <= results_policy::MAX_ARTIFACT_BYTES,
        "operator result bound exceeds artifact limit"
    );
    let policy = results_policy::Policy::load()?;
    let runtime = tokio::runtime::Runtime::new().context("create operator results runtime")?;
    runtime.block_on(async {
        let transfer = async {
            let client = cluster_client().await?;
            let (namespace, service, port) = discover_operator_service(client.clone(), operator_namespace).await?;
            let path = result_proxy_path(&namespace, &service, port, endpoint);
            let request = http::Request::get(path).body(Vec::new())?;
            let stream = client.request_stream(request).await?;
            let mut bytes = Vec::new();
            stream.take(maximum + 1).read_to_end(&mut bytes).await?;
            ensure!(bytes.len() as u64 <= maximum, "operator result response exceeded its byte bound");
            Ok(bytes)
        };
        tokio::select! {
            signal = tokio::signal::ctrl_c() => {
                signal?;
                Err(std::io::Error::new(std::io::ErrorKind::Interrupted, "result collection detached; benchmark was not cancelled").into())
            }
            result = tokio::time::timeout(policy.download, transfer) => result.context("operator result request deadline exceeded")?,
        }
    })
}

/// Download one sweep artifact without treating its logical name as URL syntax.
pub fn download_sweep_result_file(
    namespace: &str,
    name: &str,
    epoch: &str,
    filename: &str,
    operator_namespace: Option<&str>,
    maximum: u64,
) -> Result<Vec<u8>> {
    let endpoint = sweep_artifact_endpoint(namespace, name, epoch, filename)?;
    read_operator_result_bytes(&endpoint, operator_namespace, maximum)
}

/// Results-service route for one sweep artifact, with each segment of the
/// logical name percent-encoded once.
///
/// The results service decodes the path exactly once before validating it, so
/// spaces and Unicode round-trip and a literal `%2F` remains data rather than
/// becoming a separator.
///
/// # Errors
///
/// When the namespace, sweep name or epoch is not route-safe, or the logical
/// name is not an addressable artifact path.
pub fn sweep_artifact_endpoint(
    namespace: &str,
    name: &str,
    epoch: &str,
    filename: &str,
) -> Result<String> {
    ensure_dns_label(namespace, "result namespace")?;
    ensure_dns_subdomain(name, "result sweep ID")?;
    ensure_decimal_epoch(epoch)?;
    let filename = encoded_artifact_path(filename)?;
    Ok(format!(
        "/api/v1/sweeps/{namespace}/{name}/epochs/{epoch}/artifacts/{filename}"
    ))
}

fn encoded_artifact_path(filename: &str) -> Result<String> {
    ensure_artifact_path(filename)?;
    const PATH: &percent_encoding::AsciiSet = &percent_encoding::NON_ALPHANUMERIC
        .remove(b'/')
        .remove(b'-')
        .remove(b'_')
        .remove(b'.')
        .remove(b'~');
    Ok(percent_encoding::utf8_percent_encode(filename, PATH).to_string())
}

/// Decode a bounded operator metadata response.
pub fn operator_result_json(endpoint: &str, operator_namespace: Option<&str>) -> Result<Value> {
    serde_json::from_slice(&operator_result_bytes(
        endpoint,
        operator_namespace,
        16 * 1024 * 1024,
    )?)
    .context("decode operator results response")
}

/// List the validated artifact entries for one pinned result epoch.
pub fn result_files(
    job_namespace: &str,
    job_id: &str,
    epoch: &str,
    operator_namespace: Option<&str>,
) -> Result<Value> {
    retained_files(job_namespace, job_id, epoch, operator_namespace, false)
}

/// Wait for the exact operator epoch's durable ready marker, never latest.
pub fn wait_result_files(
    job_namespace: &str,
    job_id: &str,
    epoch: &str,
    operator_namespace: Option<&str>,
) -> Result<Value> {
    retained_files(job_namespace, job_id, epoch, operator_namespace, true)
}

fn retained_files(
    job_namespace: &str,
    job_id: &str,
    epoch: &str,
    operator_namespace: Option<&str>,
    wait_ready: bool,
) -> Result<Value> {
    ensure_dns_label(job_namespace, "result namespace")?;
    ensure_dns_subdomain(job_id, "result job ID")?;
    ensure_decimal_epoch(epoch)?;
    let policy = results_policy::Policy::load()?;
    let runtime = tokio::runtime::Runtime::new().context("create Kubernetes client runtime")?;
    runtime.block_on(async move {
        let client = cluster_client().await?;
        let (service_namespace, service_name, service_port) =
            discover_operator_service(client.clone(), operator_namespace).await?;
        let path = result_proxy_path(
            &service_namespace,
            &service_name,
            service_port,
            &format!("/api/v1/results/{job_namespace}/{job_id}/runs/{epoch}"),
        );
        let query = async {
            loop {
                let request = kube::core::Request::new(path.clone()).list(&ListParams::default())
                    .context("build result-file Service-proxy request")?;
                let value: Value = client.request(request).await
                    .with_context(|| format!("list retained files for {job_namespace}/{job_id}/{epoch}"))?;
                if !wait_ready || value.get("ready") == Some(&Value::Bool(true)) { return Ok(value) }
                ensure!(value.get("ready") == Some(&Value::Bool(false)), "operator result listing has no readiness verdict");
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        };
        tokio::select! {
            signal = tokio::signal::ctrl_c() => {
                signal?;
                Err(std::io::Error::new(std::io::ErrorKind::Interrupted, "result collection detached; benchmark was not cancelled").into())
            }
            result = tokio::time::timeout(policy.request, query) => result.context("operator result readiness deadline exceeded")?,
        }
    })
}

/// Download one listed artifact as raw bytes.  Both its route component and
/// size cap are validated before the request so a compromised results service
/// cannot turn an archive row into an arbitrary proxy path or unbounded read.
pub fn download_result_file(
    job_namespace: &str,
    job_id: &str,
    epoch: &str,
    filename: &str,
    maximum_bytes: u64,
    operator_namespace: Option<&str>,
) -> Result<Vec<u8>> {
    ensure_dns_label(job_namespace, "result namespace")?;
    ensure_dns_subdomain(job_id, "result job ID")?;
    ensure_decimal_epoch(epoch)?;
    let encoded_filename = encoded_artifact_path(filename)?;
    use results_policy::MAX_ARTIFACT_BYTES;
    anyhow::ensure!(
        maximum_bytes <= MAX_ARTIFACT_BYTES,
        "result artifact exceeds {MAX_ARTIFACT_BYTES} byte limit"
    );
    let policy = results_policy::Policy::load()?;
    let runtime = tokio::runtime::Runtime::new().context("create Kubernetes client runtime")?;
    runtime.block_on(async move {
        let transfer = async move {
        let client = cluster_client().await?;
        let (service_namespace, service_name, service_port) =
            discover_operator_service(client.clone(), operator_namespace).await?;
        let path = result_proxy_path(
            &service_namespace,
            &service_name,
            service_port,
            &format!("/api/v1/results/{job_namespace}/{job_id}/runs/{epoch}/{encoded_filename}"),
        );
        let request = kube::core::Request::new(path)
            .list(&ListParams::default())
            .context("build result-download Service-proxy request")?;
        let stream = client.request_stream(request).await.with_context(|| {
            result_download_context(filename, job_namespace, job_id, epoch)
        })?;
        // `size_bytes` is the on-disk size and may be compressed. The results
        // server serves identity bytes by default, so a zstd artifact can
        // legitimately expand beyond its advertised storage size.
        let mut bytes = Vec::with_capacity(MAX_ARTIFACT_BYTES.min(1024 * 1024) as usize);
        let mut bounded_stream = stream.take(MAX_ARTIFACT_BYTES + 1);
        bounded_stream
            .read_to_end(&mut bytes)
            .await
            .context("read result-download response")?;
        anyhow::ensure!(
            bytes.len() as u64 <= MAX_ARTIFACT_BYTES,
            "result download exceeded the artifact size limit"
        );
        Ok(bytes)
        };
        tokio::select! {
            signal = tokio::signal::ctrl_c() => {
                signal?;
                Err(std::io::Error::new(std::io::ErrorKind::Interrupted, "result collection detached; benchmark was not cancelled").into())
            }
            result = tokio::time::timeout(policy.download, transfer) => result.context("operator result download deadline exceeded")?,
        }
    })
}

fn result_download_context(filename: &str, namespace: &str, job: &str, epoch: &str) -> String {
    // Redact before display escaping changes Unicode whitespace/token boundaries.
    let redacted = aiperf_core::model::exchange::redact::redact_diagnostic(filename);
    format!(
        "download retained file {} for {namespace}/{job}/{epoch}",
        aiperf_core::fsio::text::terminal_safe(&redacted)
    )
}

fn result_proxy_path(
    service_namespace: &str,
    service_name: &str,
    service_port: u16,
    endpoint: &str,
) -> String {
    format!(
        "/api/v1/namespaces/{service_namespace}/services/{service_name}:{service_port}/proxy{endpoint}"
    )
}

/// The chart's default operator install namespace. `--operator-namespace`
/// auto-detection compares against it to decide whether the resolved namespace
/// is worth announcing to the user.
pub const DEFAULT_OPERATOR_NAMESPACE: &str = "aiperf-system";

/// Resolve the operator namespace the results Service discovery selects.
///
/// `None` auto-detects across the cluster and fails closed when the result is
/// ambiguous (native refuses where the oracle silently picks one); an explicit
/// value is validated and returned unchanged. Callers that only need to report
/// *where* the operator was found use this; the results readers resolve it
/// internally on every request.
pub fn resolve_operator_namespace(operator_namespace: Option<&str>) -> Result<String> {
    let runtime = tokio::runtime::Runtime::new().context("create Kubernetes client runtime")?;
    runtime.block_on(async move {
        let client = cluster_client().await?;
        Ok(discover_operator_service(client, operator_namespace)
            .await?
            .0)
    })
}

async fn discover_operator_service(
    client: Client,
    operator_namespace: Option<&str>,
) -> Result<(String, String, u16)> {
    let selector = "app.kubernetes.io/name=aiperf-operator";
    let services = if let Some(namespace) = operator_namespace {
        ensure_dns_label(namespace, "operator namespace")?;
        Api::<Service>::namespaced(client, namespace)
            .list(&ListParams::default().labels(selector))
            .await
            .with_context(|| format!("discover operator Service in namespace {namespace}"))?
            .items
    } else {
        Api::<Service>::all(client)
            .list(&ListParams::default().labels(selector))
            .await
            .context("discover operator Service across namespaces")?
            .items
    };
    let matches = services
        .into_iter()
        .filter_map(|service| operator_service_target(service).ok())
        .collect::<Vec<_>>();
    match matches.as_slice() {
        [(namespace, name, port)] => Ok((namespace.clone(), name.clone(), *port)),
        [] => anyhow::bail!("no AIPerf operator Service found"),
        _ => anyhow::bail!(
            "multiple AIPerf operator Services found; pass --operator-namespace to select one"
        ),
    }
}

fn operator_service_target(service: Service) -> Result<(String, String, u16)> {
    let namespace = service
        .metadata
        .namespace
        .context("operator Service has no namespace")?;
    let name = service
        .metadata
        .name
        .context("operator Service has no name")?;
    let port = service
        .spec
        .and_then(|spec| spec.ports)
        .unwrap_or_default()
        .into_iter()
        .find(|port| port.name.as_deref() == Some("results"))
        .and_then(|port| u16::try_from(port.port).ok())
        .filter(|port| *port != 0)
        .context("operator Service has no valid results port")?;
    Ok((namespace, name, port))
}

fn ensure_dns_label(value: &str, field: &str) -> Result<()> {
    anyhow::ensure!(
        !value.is_empty()
            && value.len() <= 63
            && !value.starts_with('-')
            && !value.ends_with('-')
            && value
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-'),
        "{field} must be a Kubernetes DNS label"
    );
    Ok(())
}

/// Validate a cluster-supplied name against Kubernetes' `IsDNS1123Subdomain`.
///
/// Kubernetes bounds the total length at 253 bytes and applies
/// `[a-z0-9]([-a-z0-9]*[a-z0-9])?` to each dot-separated label with **no**
/// per-label length limit, so a single 64-byte label is a valid Pod name. A
/// stricter per-label cap here would refuse a name the API server accepted,
/// and one such Pod would block every other matching Pod's logs too. The
/// empty-segment rejection still refuses `.` and `..`, and the charset
/// excludes `/`, `\`, and NUL, so an accepted name cannot escape the log
/// output directory.
fn ensure_kubernetes_dns_subdomain(value: &str, field: &str) -> Result<()> {
    anyhow::ensure!(
        !value.is_empty()
            && value.len() <= 253
            && value.split('.').all(|segment| {
                !segment.is_empty()
                    && !segment.starts_with('-')
                    && !segment.ends_with('-')
                    && segment.bytes().all(|byte| {
                        byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-'
                    })
            }),
        "{field} must be a Kubernetes DNS subdomain"
    );
    Ok(())
}

/// Validate an AIPerf-authored job ID, which is also used as a label value.
///
/// This is [`ensure_kubernetes_dns_subdomain`] plus a per-label 63-byte cap.
/// Job IDs are authored by AIPerf and selected by label, so the tighter bound
/// is intentional there; cluster-supplied names use the Kubernetes-matching
/// validator instead.
fn ensure_dns_subdomain(value: &str, field: &str) -> Result<()> {
    ensure_kubernetes_dns_subdomain(value, field)?;
    anyhow::ensure!(
        value.split('.').all(|segment| segment.len() <= 63),
        "{field} must be a Kubernetes DNS subdomain"
    );
    Ok(())
}

/// Validate an epoch received from the operator before routing or local output.
pub fn ensure_decimal_epoch(value: &str) -> Result<()> {
    anyhow::ensure!(
        !value.is_empty() && value.len() <= 20 && value.bytes().all(|byte| byte.is_ascii_digit()),
        "result epoch must be a bounded decimal value"
    );
    Ok(())
}

fn ensure_artifact_path(value: &str) -> Result<()> {
    anyhow::ensure!(
        aiperf_results::results_layout::artifact_path::is_addressable_artifact_path(value),
        "result artifact path is not a safe relative path"
    );
    Ok(())
}

/// List both admitted AIPerf custom-resource kinds in one namespace.
pub fn list(namespace: Option<&str>) -> Result<Vec<Value>> {
    let runtime = tokio::runtime::Runtime::new().context("create Kubernetes client runtime")?;
    runtime.block_on(async move {
        let (client, namespace) = client_and_namespace(namespace).await?;
        let mut resources = Vec::new();
        for kind in ["AIPerfJob", "AIPerfSweep"] {
            let api: Api<DynamicObject> =
                Api::namespaced_with(client.clone(), &namespace, &resource(kind));
            // Oracle parity (pinned ai-dynamo/aiperf @ 62510dc2b): a kind whose
            // CRD — or the whole namespace — is absent lists as empty,
            // not as a command failure.
            let listed = list_all_pages(
                &api,
                &ListParams::default().limit(MAX_INVENTORY_PAGE),
                kind,
                true,
            )
            .await
            .with_context(|| format!("list {kind} in namespace {namespace}"))?;
            resources.extend(
                listed
                    .into_iter()
                    .map(serde_json::to_value)
                    .collect::<std::result::Result<Vec<_>, _>>()?,
            );
        }
        resources.extend(direct::inventory(client, Some(&namespace)).await?);
        Ok(resources)
    })
}

/// Read one exact admitted custom resource without widening to a namespace or
/// cluster-wide list operation.
pub fn get(kind: &str, name: &str, namespace: &str) -> Result<Value> {
    let runtime = tokio::runtime::Runtime::new().context("create Kubernetes client runtime")?;
    runtime.block_on(async move {
        let (client, _) = client_and_namespace(Some(namespace)).await?;
        let api: Api<DynamicObject> = Api::namespaced_with(client, namespace, &resource(kind));
        let object = api
            .get(name)
            .await
            .with_context(|| format!("get {kind} {name} in namespace {namespace}"))?;
        serde_json::to_value(object).context("encode Kubernetes API response")
    })
}

/// Read one exact custom resource, treating a concurrent absence as a normal
/// reconciliation outcome without widening to a list operation.
pub fn get_opt(kind: &str, name: &str, namespace: &str) -> Result<Option<Value>> {
    let runtime = tokio::runtime::Runtime::new().context("create Kubernetes client runtime")?;
    runtime.block_on(async move {
        let (client, _) = client_and_namespace(Some(namespace)).await?;
        let api: Api<DynamicObject> = Api::namespaced_with(client, namespace, &resource(kind));
        api.get_opt(name)
            .await
            .with_context(|| format!("get {kind} {name} in namespace {namespace}"))?
            .map(serde_json::to_value)
            .transpose()
            .context("encode Kubernetes API response")
    })
}

/// One staging Secret owner reference, flattened for identity comparison.
/// The acting controller must prove the Secret belongs to its exact sweep
/// incarnation before it may trust or mutate the data.
#[derive(Clone, Debug)]
pub struct SecretOwner {
    pub api_version: String,
    pub kind: String,
    pub name: String,
    pub uid: String,
    pub controller: bool,
}

/// One staging Secret's resource version, exact owners, and decoded data.
pub type StagingSecretSnapshot = (
    String,
    Vec<SecretOwner>,
    std::collections::BTreeMap<String, Vec<u8>>,
);

/// Read one mutable staging Secret's decoded data, owner references, and
/// resourceVersion. The workload Role allows `get` on this exact name only;
/// an absent Secret is a startup race with the operator's precreation, not
/// an error. Callers must re-validate the owners against their own sweep
/// incarnation before every mutation; data alone never proves ownership.
pub fn get_secret_data(namespace: &str, name: &str) -> Result<Option<StagingSecretSnapshot>> {
    let runtime = tokio::runtime::Runtime::new().context("create Kubernetes client runtime")?;
    runtime.block_on(async move {
        let (client, _) = client_and_namespace(Some(namespace)).await?;
        let api: Api<Secret> = Api::namespaced(client, namespace);
        let Some(secret) = api
            .get_opt(name)
            .await
            .with_context(|| format!("get Secret {name} in namespace {namespace}"))?
        else {
            return Ok(None);
        };
        let resource_version = secret
            .metadata
            .resource_version
            .context("staging Secret has no resourceVersion")?;
        let owners = secret
            .metadata
            .owner_references
            .unwrap_or_default()
            .into_iter()
            .map(|owner| SecretOwner {
                api_version: owner.api_version,
                kind: owner.kind,
                name: owner.name,
                uid: owner.uid,
                controller: owner.controller.unwrap_or(false),
            })
            .collect();
        let data = secret
            .data
            .unwrap_or_default()
            .into_iter()
            .map(|(key, value)| (key, value.0))
            .collect();
        Ok(Some((resource_version, owners, data)))
    })
}

/// Apply one optimistic-concurrency merge patch to a staging Secret: set the
/// given keys to their decoded bytes, null out the pruned keys, and report
/// `Ok(false)` when the resourceVersion moved under us (a concurrent
/// controller incarnation raced this pass). The apiserver enforces the
/// precondition that `metadata.resourceVersion` still matches.
pub fn patch_secret_data(
    namespace: &str,
    name: &str,
    resource_version: &str,
    set: &std::collections::BTreeMap<String, Vec<u8>>,
    remove: &[String],
) -> Result<bool> {
    let mut data = serde_json::Map::new();
    for (key, value) in set {
        data.insert(
            key.clone(),
            Value::String(base64::Engine::encode(
                &base64::engine::general_purpose::STANDARD,
                value,
            )),
        );
    }
    for key in remove {
        data.insert(key.clone(), Value::Null);
    }
    let patch = serde_json::json!({
        "metadata": {"resourceVersion": resource_version},
        "data": Value::Object(data),
    });
    let runtime = tokio::runtime::Runtime::new().context("create Kubernetes client runtime")?;
    runtime.block_on(async move {
        let (client, _) = client_and_namespace(Some(namespace)).await?;
        let api: Api<Secret> = Api::namespaced(client, namespace);
        match api
            .patch(name, &PatchParams::default(), &Patch::Merge(&patch))
            .await
        {
            Ok(_) => Ok(true),
            Err(kube::Error::Api(status)) if status.code == 409 => Ok(false),
            Err(error) => {
                Err(error).with_context(|| format!("patch Secret {name} in namespace {namespace}"))
            }
        }
    })
}

/// List both admitted AIPerf custom-resource kinds across every namespace.
/// This is intentionally a separate call from [`list`] because management
/// commands default cluster-wide while mutation commands remain namespaced.
pub fn list_all_namespaces() -> Result<Vec<Value>> {
    let runtime = tokio::runtime::Runtime::new().context("create Kubernetes client runtime")?;
    runtime.block_on(async move {
        let client = cluster_client().await?;
        let mut resources = Vec::new();
        for kind in ["AIPerfJob", "AIPerfSweep"] {
            let api: Api<DynamicObject> = Api::all_with(client.clone(), &resource(kind));
            let listed = list_all_pages(
                &api,
                &ListParams::default().limit(MAX_INVENTORY_PAGE),
                kind,
                true,
            )
            .await
            .with_context(|| format!("list {kind} across namespaces"))?;
            resources.extend(
                listed
                    .into_iter()
                    .map(serde_json::to_value)
                    .collect::<std::result::Result<Vec<_>, _>>()?,
            );
        }
        resources.extend(direct::inventory(client, None).await?);
        Ok(resources)
    })
}

/// An empty resource list for a captured API failure (kube's ObjectList has
/// no Default and its `types` field must be initialized).
fn empty_object_list<T: Clone>() -> kube::core::ObjectList<T> {
    kube::core::ObjectList {
        types: Default::default(),
        metadata: Default::default(),
        items: Vec::new(),
    }
}

/// The reason the SDK gives a Status it synthesized from an error body that
/// was not a structured Kubernetes Status.
const UNSTRUCTURED_STATUS_REASON: &str = "Failed to parse error data";

/// The displayable message of an apiserver Status, before redaction.
///
/// A Status the SDK synthesized from an unstructured upstream body carries a
/// debug-escaped copy of that body, which redaction cannot reliably scan, so it
/// is replaced by a fixed note. Returns `None` when the Status has no message.
pub fn api_status_text(status: &kube::core::ErrorResponse) -> Option<&str> {
    if status.reason == UNSTRUCTURED_STATUS_REASON {
        Some("upstream body omitted because it was not a structured Kubernetes Status")
    } else if status.message.is_empty() {
        None
    } else {
        Some(&status.message)
    }
}

/// Format a captured API error for a check's `error` note or an aggregated
/// refusal, leading with the HTTP status code when the apiserver returned one.
///
/// The note can carry remote text, so it is redacted and then made
/// terminal-safe here; callers that keep a single error should instead keep the
/// typed `kube::Error` as the source.
fn api_error_note(error: &kube::Error) -> String {
    let note = match error {
        kube::Error::Api(status) => match api_status_text(status) {
            Some(message) => format!("HTTP {}: {message}", status.code),
            None => format!("HTTP {}", status.code),
        },
        other => other.to_string(),
    };
    aiperf_core::fsio::text::terminal_safe(
        &aiperf_core::model::exchange::redact::redact_diagnostic(note),
    )
}

fn normalize_preflight_outcomes(checks: &mut [Value]) {
    for check in checks {
        if check.get("outcome").is_none() {
            check["outcome"] = serde_json::json!(if check.get("skipped").is_some() {
                "not_evaluated"
            } else if check["ok"] == true {
                "pass"
            } else if check.get("error").is_some_and(|error| !error.is_null()) {
                "unknown"
            } else {
                "fail"
            });
        }
    }
}

/// Diagnose the AIPerf reconciler independently of JobSet and CRD establishment.
/// Failures are advisory and value-free: an inaccessible pod inventory does not
/// establish either absence or readiness.
async fn operator_readiness_check(client: Client) -> Value {
    let outcome = tokio::time::timeout(API_TIMEOUT, async {
        let crds: Api<DynamicObject> = Api::all_with(client.clone(), &crd_resource());
        match crds.get_opt("aiperfjobs.aiperf.nvidia.com").await {
            Ok(Some(_)) => {}
            Ok(None) => return (false, "AIPerfJob CRD not found; install the operator or explicitly select direct mode", None),
            Err(kube::Error::Api(error)) => return (false, "AIPerfJob CRD could not be verified", Some(error.code)),
            Err(_) => return (false, "AIPerfJob CRD could not be verified", None),
        }
        let pods: Api<k8s_openapi::api::core::v1::Pod> = Api::all(client);
        let listed = pods.list(&ListParams::default()
            .labels("app.kubernetes.io/name=aiperf-operator").limit(500)).await;
        match listed {
            Ok(list) => {
                let ready = list.items.iter().any(|pod| {
                    pod.metadata.deletion_timestamp.is_none()
                        && !pod.metadata.annotations.as_ref().is_some_and(|annotations| annotations.contains_key("helm.sh/hook"))
                        && !pod.metadata.labels.as_ref().is_some_and(|labels| labels.get("app.kubernetes.io/component").is_some_and(|component| component == "test"))
                        && pod.spec.as_ref().is_some_and(|spec| spec.containers.iter().any(|container| container.name == "operator"))
                        && pod.status.as_ref().is_some_and(|status| {
                            status.phase.as_deref() == Some("Running")
                                && status.conditions.as_ref().is_some_and(|conditions| {
                                    conditions.iter().any(|condition| condition.type_ == "Ready" && condition.status == "True")
                                })
                        })
                });
                let message = if ready {
                    "AIPerf operator pod is Running and Ready, and is not deleting"
                } else if list.metadata.continue_.as_ref().is_some_and(|token| !token.is_empty()) {
                    "Operator readiness not verified: bounded pod inventory is incomplete"
                } else if list.items.is_empty() {
                    "AIPerfJob CRD installed but no operator pod found; CRs may never be reconciled"
                } else {
                    "No non-deleting Running and Ready AIPerf operator pod; CRs may never be reconciled"
                };
                (ready, message, None)
            }
            Err(kube::Error::Api(error)) if error.code == 403 =>
                (false, "AIPerfJob CRD installed; operator pod not verified (cluster-wide pod list forbidden)", Some(403)),
            Err(kube::Error::Api(error)) =>
                (false, "AIPerfJob CRD installed; operator pod could not be verified", Some(error.code)),
            Err(_) => (false, "AIPerfJob CRD installed; operator pod could not be verified", None),
        }
    }).await.unwrap_or((false, "Operator readiness could not be verified before the API deadline", None));
    serde_json::json!({"name":"aiperf_operator", "severity":"warn", "ok":outcome.0,
        "message":outcome.1, "http_status":outcome.2})
}

/// Run the operator-view preflight checks against the namespace in documented
/// order. Only the explicit `kube preflight` leaf reaches this — the direct
/// submit path runs no cluster preflight.
/// Authored workload projection checked without requiring an existing CR.
pub struct PreflightPlan {
    pub documents: Vec<Value>,
    pub endpoints: Vec<String>,
    pub operator: Option<operator_projection::Input>,
}

pub fn preflight_checks(
    namespace: Option<&str>,
    plan: Option<&PreflightPlan>,
    mode: &str,
) -> Result<Vec<Value>> {
    let runtime = tokio::runtime::Runtime::new().context("create Kubernetes client runtime")?;
    runtime.block_on(async move {
        let (client, selected) = client_and_namespace(namespace).await?;
        let remote_spec = plan.and_then(|plan| plan.operator.as_ref().map(|input| &input.spec)
            .or_else(|| plan.documents.iter().find_map(|document| document.get("spec").filter(|spec| spec.get("benchmark").is_some()))));
        let remote_check = preflight::remote_dataset_check(remote_spec.unwrap_or(&Value::Null)).await;
        let mut checks = Vec::new();
        let core: Api<k8s_openapi::api::core::v1::Namespace> = Api::all(client.clone());
        let version_outcome = client.apiserver_version().await;
        let version = version_outcome.as_ref().ok().map(|info| {
            let parse_component = |value: &str| {
                let digits: String = value.chars().filter(|c| c.is_ascii_digit()).collect();
                digits.parse::<u32>().ok()
            };
            (
                parse_component(&info.major),
                parse_component(&info.minor),
            )
        });
        let version_ok = version.is_some_and(|(major, minor)| {
            matches!((major, minor), (Some(1), Some(24..)) | (Some(2..), Some(_)))
        });
        let sidecar_warning = version.is_some_and(|(major, minor)| {
            major == Some(1) && minor.is_some_and(|minor| (24..29).contains(&minor))
        });
        let git_version = version_outcome
            .as_ref()
            .ok()
            .map(|info| info.git_version.as_str())
            .unwrap_or("unknown");
        let (version_message, version_hints) = if version_outcome.is_err() {
            ("Kubernetes version was not observed".to_owned(), Vec::new())
        } else if sidecar_warning {
            (
                format!("Kubernetes {git_version} supports runs with server metrics disabled; server metrics failure isolation requires Kubernetes 1.29+."),
                vec!["Upgrade to Kubernetes 1.29+ or set serverMetrics.enabled=false"],
            )
        } else if version_ok {
            (format!("Kubernetes {git_version} (1.24+ required)"), Vec::new())
        } else {
            (
                format!("Kubernetes {git_version} is below minimum 1.24"),
                vec!["Upgrade your Kubernetes cluster to version 1.24 or later"],
            )
        };
        checks.push(serde_json::json!({
            "name":"connectivity","severity":"error","ok":version_outcome.is_ok(),
            "error": version_outcome.as_ref().err().map(api_error_note),
        }));
        checks.push(serde_json::json!({
            "name":"kubernetes_version",
            "severity": if sidecar_warning { "warn" } else { "error" },
            "ok":version_ok && !sidecar_warning,
            "version": version_outcome.as_ref().ok().map(|info| info.git_version.clone()),
            "message": version_message,
            "hints": version_hints,
        }));
        checks.push(remote_check);
        // When the initial connection fails, the report must still print —
        // connectivity false with the real error, and every later check
        // present but honestly marked unrun. The oracle's dispatcher never
        // dies on a single check failure (`_run_check`), so no later check may
        // abort the report.
        if version_outcome.is_err() {
            checks[1]["skipped"] = serde_json::json!("cluster unreachable; version not observed");
            for name in [
                "namespace",
                "aiperf_crd_access",
                "jobset_access",
                "crd_definitions",
                "controller_projection",
                "aiperf_operator",
                "rbac_required_verbs",
                "jobset_controller",
                "coredns_controller",
                "network_policies",
                "schedulable_nodes",
                "workload_visibility",
                "quota_capacity",
                "limit_range",
                "referenced_secrets",
                "image_pull_projection",
                "request_fit",
                "endpoint_projection",
                "endpoint_readiness",
                "endpoint_reachability",
                "endpoint_http_readiness",
                "target_endpoint_binding",
            ] {
                checks.push(serde_json::json!({
                    "name": name, "severity": if name == "aiperf_operator" { "warn" } else { "error" }, "ok": false,
                    "skipped": "cluster unreachable",
                }));
            }
            normalize_preflight_outcomes(&mut checks);
            return Ok(checks);
        }
        // Every later API call is captured on its own check with the real
        // error — never a fabricated connectivity failure,
        // never an abort (B2).
        let namespace_outcome = core.get_opt(&selected).await;
        let namespace_ok = namespace_outcome.as_ref().is_ok_and(|ns| ns.is_some());
        checks.push(serde_json::json!({
            "name":"namespace","severity":if matches!(&namespace_outcome, Err(kube::Error::Api(status)) if status.code == 403) {"warn"} else {"error"},"ok":namespace_ok,"namespace":selected,
            "outcome":match &namespace_outcome { Ok(Some(_)) => "exists", Ok(None) => "missing", Err(kube::Error::Api(status)) if status.code == 403 => "forbidden", Err(_) => "unknown" },
            "error": namespace_outcome.as_ref().err().map(api_error_note),
        }));
        // The list outcomes are reported as their own checks rather than
        // collapsing the whole report or passing vacuously.
        let jobs: Api<DynamicObject> =
            Api::namespaced_with(client.clone(), &selected, &resource("AIPerfJob"));
        let sweeps: Api<DynamicObject> =
            Api::namespaced_with(client.clone(), &selected, &resource("AIPerfSweep"));
        let job_list = jobs.list(&ListParams::default()).await;
        let sweep_list = sweeps.list(&ListParams::default()).await;
        let crd_ok = job_list.is_ok() && sweep_list.is_ok();
        // A missing AIPerf operator CRD set (404 NotFound on both
        // lists) is advisory — direct mode runs without the operator CRDs and
        // the oracle WARNs. Any other failure
        // (RBAC, 500, ...) stays error-severity: the demotion is 404-scoped.
        let aiperf_crds_absent = [&job_list, &sweep_list]
            .iter()
            .all(|outcome| matches!(outcome, Err(kube::Error::Api(status)) if status.code == 404));
        let crd_access_error = [&job_list, &sweep_list]
            .iter()
            .find_map(|outcome| outcome.as_ref().err().map(api_error_note));
        let job_items = job_list.map(|list| list.items).unwrap_or_default();
        let sweep_items = sweep_list.map(|list| list.items).unwrap_or_default();
        checks.push(serde_json::json!({
            "name":"aiperf_crd_access",
            "severity": if aiperf_crds_absent { "warn" } else { "error" },
            "ok": crd_ok,
            "error": crd_access_error,
            "note": aiperf_crds_absent.then_some(
                "AIPerf operator CRDs not installed; direct mode is unaffected"
            ),
        }));
        let jobsets: Api<DynamicObject> = Api::namespaced_with(client.clone(), &selected, &jobset_resource());
        let jobset_list = jobsets.list(&ListParams::default()).await;
        let jobset_ok = jobset_list.is_ok();
        let jobset_items = jobset_list.map(|list| list.items).unwrap_or_default();
        let crds: Api<DynamicObject> = Api::all_with(client.clone(), &crd_resource());
        let required_crd_names: &[&str] = &[
            "aiperfjobs.aiperf.nvidia.com",
            "aiperfsweeps.aiperf.nvidia.com",
            "jobsets.jobset.x-k8s.io",
        ];
        let mut crd_defs = Vec::with_capacity(required_crd_names.len());
        let mut crd_get_error = None;
        for name in required_crd_names {
            match crds.get_opt(name).await {
                Ok(def) => crd_defs.push(def),
                Err(error) => {
                    crd_get_error = Some(api_error_note(&error));
                    crd_defs.push(None);
                }
            }
        }
        let operator_binding_account = plan.and_then(|plan| plan.operator.as_ref())
            .map(|input| input.spec.pointer("/podTemplate/serviceAccountName").and_then(Value::as_str)
                .filter(|name| !name.is_empty()).unwrap_or("default").to_owned());
        let mut operator_projection_unknown = false;
        let effective_operator_plan = if let Some(input) = plan.and_then(|plan| plan.operator.as_ref()) {
            let settings = if input.spec["resourceMode"] == "none" { Ok(operator_projection::Settings::omitted()) }
                else { operator_projection::resolve(client.clone()).await };
            let projection = settings.and_then(|settings| {
                let effective = input.with_admission_defaults(crd_defs[0].as_ref())?;
                operator_projection::project(&effective, &settings)
            });
            let documents = match projection {
                Ok(document) => {
                    checks.push(serde_json::json!({"name":"operator_projection","severity":"info","ok":true,"source":if input.spec["resourceMode"] == "none" {"regular resources omitted by authored mode"} else {"effective producer health probe"},"note":"Diagnostic geometry only; no registry, admission or runtime execution proof"}));
                    // Schema-known reference keys only: no bootstrap bytes or executable Secret.
                    vec![document, serde_json::json!({"kind":"Secret","metadata":{"name":"aiperf-aiperf-preflight-bootstrap"},"data":{"controller":null,"worker":null}})]
                }
                Err(error) => {
                    operator_projection_unknown = true;
                    let forbidden = error.chain().any(|source| source.downcast_ref::<kube::Error>().is_some_and(|error| matches!(error, kube::Error::Api(status) if status.code == 403)));
                    checks.push(serde_json::json!({"name":"operator_projection","severity":"warn","ok":false,"outcome":if forbidden {"forbidden"} else {"unknown"},"note":"Effective operator settings or final diagnostic projection could not be established; no direct-mode resource estimate was substituted"}));
                    Vec::new()
                }
            };
            Some(PreflightPlan { documents, endpoints:plan.map(|plan| plan.endpoints.clone()).unwrap_or_default(), operator:None })
        } else { None };
        let plan = effective_operator_plan.as_ref().or(plan);
        let projected_resources: Vec<&Value> = match plan {
            Some(plan) => plan.documents.iter().filter(|document| document["kind"] == "JobSet").collect(),
            None => correlated_jobsets(&job_items, &sweep_items, &jobset_items),
        };
        let has_projection = !projected_resources.is_empty();
        checks.push(serde_json::json!({"name":"jobset_access","severity":"error","ok":jobset_ok}));
        let crd_defs_ok = crd_get_error.is_none() && crd_defs.iter().all(Option::is_some);
        // When the only missing CRDs are the AIPerf operator pair, the
        // check is advisory (the JobSet CRD is present, so direct mode still
        // runs); a missing JobSet CRD or a real API error stays error.
        let only_aiperf_crds_missing = crd_get_error.is_none()
            && (crd_defs[0].is_none() || crd_defs[1].is_none())
            && crd_defs[2].is_some();
        let crd_defs_severity = if only_aiperf_crds_missing {
            "warn"
        } else {
            "error"
        };
        checks.push(serde_json::json!({
            "name":"crd_definitions","severity":crd_defs_severity,"ok":crd_defs_ok,
            "error": crd_get_error,
        }));
        let established_at = |index: usize| {
            crd_defs[index].as_ref().is_some_and(|crd| {
                crd.data.pointer("/status/conditions")
                    .and_then(Value::as_array)
                    .is_some_and(|conditions| {
                        conditions.iter().any(|condition| {
                            condition["type"] == "Established" && condition["status"] == "True"
                        })
                    })
            })
        };
        let established = (0..required_crd_names.len()).all(established_at);
        // Same advisory scope — the JobSet CRD Established with only the
        // AIPerf pair missing/unestablished is a warn, not an error.
        let projection_severity = if established {
            "error"
        } else if established_at(2)
            && crd_get_error.is_none()
            && (!established_at(0) || !established_at(1))
            && crd_defs[2].is_some()
        {
            "warn"
        } else {
            "error"
        };
        checks.push(serde_json::json!({"name":"controller_projection","severity":projection_severity,"ok":established}));
        checks.push(operator_readiness_check(client.clone()).await);
        let access_reviews: Api<DynamicObject> = Api::all_with(client.clone(), &access_review_resource());
        let mut rbac_ok = true;
        let mut rbac_unknown = false;
        let mut rbac_details = Vec::new();
        let mut required_verbs = vec![
            ("", "configmaps", None, "get"),
            ("", "configmaps", None, "list"),
            ("", "configmaps", None, "watch"),
            ("", "services", None, "get"),
            ("", "services", None, "list"),
            ("", "services", None, "watch"),
            ("", "endpoints", None, "get"),
            ("", "endpoints", None, "list"),
            ("", "endpoints", None, "watch"),
            ("", "events", None, "get"),
            ("", "events", None, "list"),
            ("", "events", None, "watch"),
            ("", "pods", None, "get"),
            ("", "pods", None, "list"),
            ("", "pods", None, "watch"),
            ("", "pods", Some("log"), "get"),
            ("batch", "jobs", None, "get"),
            ("batch", "jobs", None, "list"),
            ("batch", "jobs", None, "watch"),
            (JOBSET_GROUP, "jobsets", None, "get"),
            (JOBSET_GROUP, "jobsets", None, "list"),
            (JOBSET_GROUP, "jobsets", None, "watch"),
            (JOBSET_GROUP, "jobsets", None, "patch"),
            (JOBSET_GROUP, "jobsets", Some("status"), "get"),
            (JOBSET_GROUP, "jobsets", Some("status"), "list"),
            (JOBSET_GROUP, "jobsets", Some("status"), "watch"),
            (JOBSET_GROUP, "jobsets", Some("status"), "patch"),
        ];
        if mode == "direct" {
            required_verbs.extend([
                ("", "configmaps", None, "create"),
                ("", "secrets", None, "create"),
                ("rbac.authorization.k8s.io", "roles", None, "create"),
                ("rbac.authorization.k8s.io", "rolebindings", None, "create"),
                (JOBSET_GROUP, "jobsets", None, "create"),
            ]);
        } else {
            required_verbs.extend([
                (GROUP, "aiperfjobs", None, "create"),
                (GROUP, "aiperfsweeps", None, "create"),
            ]);
        }
        for (group, resource_name, subresource, verb) in required_verbs {
            let review = serde_json::json!({
                "apiVersion": "authorization.k8s.io/v1",
                "kind": "SelfSubjectAccessReview",
                "spec": {"resourceAttributes": {
                    "group": group,
                    "resource": resource_name,
                    "subresource": subresource,
                    "verb": verb,
                    "namespace": selected,
                }}
            });
            let outcome = access_reviews
                .create(&PostParams::default(), &serde_json::from_value(review)?)
                .await;
            let allowed = outcome.as_ref().ok().and_then(|response: &DynamicObject| {
                if response.data.pointer("/status/evaluationError").and_then(Value::as_str).is_some_and(|value| !value.is_empty()) {
                    None
                } else { response.data.pointer("/status/allowed").and_then(Value::as_bool) }
            });
            rbac_ok &= allowed != Some(false);
            rbac_unknown |= allowed.is_none();
            rbac_details.push(serde_json::json!({
                "group":group,"resource":resource_name,"subresource":subresource,"verb":verb,
                "outcome":match allowed { Some(true) => "allowed", Some(false) => "denied", None => "unknown" },
                "error":outcome.as_ref().err().map(api_error_note),
            }));
        }
        checks.push(serde_json::json!({
            "name":"rbac_required_verbs","severity":if !rbac_ok {"error"} else if rbac_unknown {"warn"} else {"info"},
            "ok":rbac_ok && !rbac_unknown,"mode":mode,"permissions":rbac_details,
            "outcome":if !rbac_ok {"denied"} else if rbac_unknown {"unknown"} else {"allowed"},
        }));
        checks.extend(preflight::infrastructure_checks(client.clone(), &selected).await);
        let nodes: Api<Node> = Api::all(client.clone());
        let node_outcome = nodes.list(&ListParams::default().limit(MAX_DEBUG_NODES)).await;
        let node_error = node_outcome.as_ref().err().map(api_error_note);
        let node_list = node_outcome.unwrap_or_else(|_| empty_object_list());
        let schedulable = node_list.items.iter().filter(|node| preflight::node_ready(node)).count();
        checks.push(serde_json::json!({
            "name":"schedulable_nodes","severity":"error","ok":node_error.is_none() && schedulable > 0,
            "count":schedulable, "error": node_error,
        }));
        checks.push(serde_json::json!({"name":"workload_visibility","severity":"error","ok":jobset_ok && schedulable > 0}));
        let quotas: Api<ResourceQuota> = Api::namespaced(client.clone(), &selected);
        let quota_outcome = quotas.list(&ListParams::default()).await;
        let quota_error = quota_outcome.as_ref().err().map(api_error_note);
        let quota_list = quota_outcome.unwrap_or_else(|_| empty_object_list());
        let limits: Api<LimitRange> = Api::namespaced(client.clone(), &selected);
        let limit_outcome = limits.list(&ListParams::default()).await;
        let limit_error = limit_outcome.as_ref().err().map(api_error_note);
        let mut admission_projection: Vec<Value> = projected_resources.iter().map(|resource| (*resource).clone()).collect();
        let defaulting = if let Ok(list) = limit_outcome.as_ref() {
            admission_projection.iter_mut().try_for_each(|document| preflight::apply_limit_defaults(document, &list.items))
        } else { Err(anyhow::anyhow!("LimitRange admission defaults are unverified")) };
        let projected_resources: Vec<&Value> = admission_projection.iter().collect();
        let quota_evaluation = if defaulting.is_ok() { preflight::quota_capacity(&projected_resources, &quota_list.items) }
            else { Err(anyhow::anyhow!("cannot establish quota demand without verified admission defaults")) };
        let quota_unknown = quota_error.is_some() || quota_evaluation.is_err();
        let quota_ok = !quota_unknown && matches!(quota_evaluation, Ok(true));
        checks.push(serde_json::json!({
            "name":"quota_capacity","severity":if quota_unknown {"warn"} else {"error"},"ok":quota_ok,
            "outcome":if quota_unknown {"unknown"} else if quota_ok {"within_snapshot"} else {"exceeded"},
            "error": quota_error.or_else(|| quota_evaluation.as_ref().err().map(|error| error.to_string())),
            "note":"Reconciled unscoped resource requests, limits and Pod-count snapshot only; scoped, storage and other object-count dimensions remain unknown. No reservation or admission guarantee",
        }));
        let limit_validation = limit_outcome.as_ref().ok()
            .map(|list| preflight::within_limit_ranges(&projected_resources, &list.items));
        let limit_unknown = limit_error.is_some() || defaulting.is_err()
            || limit_validation.as_ref().is_some_and(Result::is_err);
        let limit_ok = has_projection && !limit_unknown
            && limit_validation.as_ref().is_some_and(|result| matches!(result, Ok(true)));
        checks.push(serde_json::json!({
            "name":"limit_range","severity":if limit_unknown {"warn"} else {"error"},"ok":limit_ok,
            "error":limit_error.or_else(|| defaulting.as_ref().err().map(|error| error.to_string()))
                .or_else(|| limit_validation.as_ref().and_then(|result| result.as_ref().err()).map(|error| error.to_string())),
        }));
        let secrets: Api<Secret> = Api::namespaced(client.clone(), &selected);
        let service_accounts: Api<ServiceAccount> = Api::namespaced(client.clone(), &selected);
        let secret_outcome = secrets.list(&ListParams::default()).await;
        let service_account_outcome = service_accounts.list(&ListParams::default()).await;
        let secret_read_error = secret_outcome.as_ref().err().map(api_error_note);
        let service_account_read_error = service_account_outcome.as_ref().err().map(api_error_note);
        let secret_list = secret_outcome.unwrap_or_else(|_| empty_object_list());
        let service_account_list =
            service_account_outcome.unwrap_or_else(|_| empty_object_list());
        let service_account_names = service_account_list
            .items
            .iter()
            .filter_map(|account| account.metadata.name.as_deref())
            .collect::<std::collections::HashSet<_>>();
        let secret_names = secret_list
            .items
            .iter()
            .filter_map(|secret| secret.metadata.name.as_deref())
            .collect::<std::collections::HashSet<_>>();
        let rendered_resources = projected_resources;
        let selected_accounts: Vec<&str> = rendered_resources.iter().flat_map(|resource| rendered_pod_specs(resource))
            .map(|pod| pod.get("serviceAccountName").and_then(Value::as_str).filter(|name| !name.is_empty()).unwrap_or("default")).collect();
        let accounts_exist = selected_accounts.iter().all(|name| service_account_names.contains(name));
        let binding_matches = operator_binding_account.as_ref().is_none_or(|bound| selected_accounts.iter().all(|name| *name == bound.as_str()));
        let account_unknown = service_account_read_error.is_some() || operator_projection_unknown;
        checks.push(serde_json::json!({
            "name":"service_account_projection","severity":if account_unknown {"warn"} else if !has_projection {"info"} else {"error"},
            "ok":has_projection && !account_unknown && accounts_exist && binding_matches,
            "outcome":if account_unknown {"unknown"} else if !has_projection {"not_evaluated"} else if !accounts_exist {"missing"} else if !binding_matches {"binding_mismatch"} else {"present"},
            "error":service_account_read_error,
            "note":"Final Pod service-account existence and operator typed-template RoleBinding subject alignment only; permissions are not proven"
        }));
        let referenced_secrets_ok = preflight::referenced_secrets_exist(
            &rendered_resources, &secret_list.items,
            plan.map(|plan| plan.documents.as_slice()).unwrap_or(&[]),
        );
        checks.push(serde_json::json!({
            "name":"referenced_secrets","severity":if secret_read_error.is_some() {"warn"} else {"error"},
            "ok":has_projection && secret_read_error.is_none() && referenced_secrets_ok,
            "error":secret_read_error.clone(),
            "note":"Referenced Secret and key existence only; no secret values or registry authentication are tested",
        }));
        let projection_valid = !rendered_resources.is_empty() && rendered_resources.iter().all(|resource| quantities_well_formed(resource));
        let image_pull_projection = projection_valid && rendered_resources.iter().all(|resource| {
            let pod_specs = rendered_pod_specs(resource);
            let referenced_secrets: Vec<&str> = pod_specs
                .iter()
                .flat_map(|pod_spec| {
                    pod_spec
                        .get("imagePullSecrets")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                        .filter_map(|reference| reference.get("name").and_then(Value::as_str))
                })
                .collect();
            let pulls_ok = referenced_secrets.iter().all(|name| {
                secret_names.contains(name)
                    && secret_list.items.iter().find(|secret| secret.metadata.name.as_deref() == Some(*name)).is_some_and(secret_is_registry)
            });
            let containers = rendered_containers(resource);
            let images_ok = containers.iter().all(|container| {
                container.get("image").and_then(Value::as_str).is_some_and(|image| {
                    image_reference_valid(image)
                        && container.get("imagePullPolicy").and_then(Value::as_str).is_none_or(|policy| matches!(policy, "Always" | "IfNotPresent" | "Never"))
                })
            });
            let legacy_image_ok = resource["spec"].get("image").and_then(Value::as_str).is_none_or(image_reference_valid);
            pulls_ok && images_ok && legacy_image_ok
        });
        let matching_registry_documents = rendered_resources.iter().flat_map(|resource| rendered_containers(resource))
            .filter_map(|container| container.get("image").and_then(Value::as_str).and_then(image_registry))
            .filter(|registry| secret_list.items.iter().any(|secret| secret_matches_registry(secret, registry))).count();
        checks.push(serde_json::json!({
            "name":"image_pull_projection","severity":if secret_read_error.is_some() {"warn"} else {"error"},
            "ok":secret_read_error.is_none() && image_pull_projection,
            "error": secret_read_error,
            "matching_registry_documents":matching_registry_documents,
            "registry_authentication":"not_tested",
            "note":"Image syntax, pull-policy and referenced pull-Secret metadata only; public registries need not have a credential document",
        }));
        let pods: Api<DynamicObject> = Api::all_with(client.clone(), &ApiResource::from_gvk(&GroupVersionKind::gvk("", "v1", "Pod")));
        let running_pods = pods.list(&ListParams::default().limit(10_000)).await;
        let complete_inventory = node_list.metadata.continue_.as_ref().is_none_or(String::is_empty)
            && running_pods.as_ref().is_ok_and(|list| list.metadata.continue_.as_ref().is_none_or(String::is_empty));
        let fit = running_pods.as_ref().ok().filter(|_| complete_inventory)
            .map(|pods| preflight::free_capacity_from_inventory(&rendered_resources, &node_list.items, &pods.items));
        let request_fit = defaulting.is_ok() && projection_valid && node_error.is_none()
            && fit.as_ref().is_some_and(|result| matches!(result, Ok(true)));
        let unknown = !complete_inventory || node_error.is_some() || defaulting.is_err() || fit.as_ref().is_some_and(Result::is_err);
        checks.push(serde_json::json!({
            "name":"request_fit","severity":if request_fit {"info"} else {"warn"},"ok":request_fit,
            "outcome":if unknown {"unknown"} else if request_fit {"placement_found"} else {"no_placement_found"},
            "error":running_pods.as_ref().err().map(api_error_note)
                .or_else(|| fit.as_ref().and_then(|result| result.as_ref().err()).map(|error| error.to_string())),
            "note":"First-fit placement witness against Ready, uncordoned nodes after active Pod requests and admission defaults; failure to find a witness is advisory, not proof that no feasible packing exists. No reservation or scheduler guarantee",
        }));
        // Endpoint-liveness checks run only here, on the standalone
        // `kube preflight` operator view: the direct-submit path performs no
        // client-side endpoint check, matching the oracle's direct mode
        // (`del skip_endpoint_check`; the
        // oracle deploys an unreachable endpoint with exit 0; the
        // operator side defers to the server via spec.skipEndpointCheck).
        {
            let services: Api<Service> = Api::namespaced(client.clone(), &selected);
            let endpoint_projection = services.list(&ListParams::default()).await.is_ok();
            let endpoints: Api<Endpoints> = Api::namespaced(client.clone(), &selected);
            let endpoint_outcome = endpoints.list(&ListParams::default()).await;
            let endpoint_error = endpoint_outcome.as_ref().err().map(api_error_note);
            let endpoint_list = endpoint_outcome.unwrap_or_else(|_| empty_object_list());
            let endpoint_ready = endpoint_list.items.iter().any(|endpoint| {
                endpoint
                    .subsets
                    .as_ref()
                    .is_some_and(|subsets| subsets.iter().any(|subset| subset.addresses.as_ref().is_some_and(|addresses| !addresses.is_empty())))
            });
            checks.push(serde_json::json!({"name":"endpoint_projection","severity":"error","ok":endpoint_projection}));
            checks.push(serde_json::json!({
                "name":"endpoint_readiness","severity":"error",
                "ok":endpoint_error.is_none() && endpoint_ready,
                "error": endpoint_error.clone(),
            }));
            let endpoint_urls = plan.map(|plan| plan.endpoints.clone())
                .unwrap_or_else(|| collect_cr_endpoint_urls(job_items.iter().chain(sweep_items.iter())));
            let endpoint_reachable = !endpoint_urls.is_empty()
                && futures::future::join_all(endpoint_urls.iter().map(|url| endpoint_tcp_ready(url)))
                    .await
                    .into_iter()
                    .all(|ready| ready);
            checks.push(serde_json::json!({"name":"endpoint_reachability","severity":"warn","ok":endpoint_reachable,"checked":endpoint_urls.len(),"scope":"CLI host; not cluster-network reachability"}));
            let endpoint_http = !endpoint_urls.is_empty()
                && futures::future::join_all(endpoint_urls.iter().map(|url| endpoint_http_ready(url)))
                    .await
                    .into_iter()
                    .all(|ready| ready);
            checks.push(serde_json::json!({"name":"endpoint_http_readiness","severity":"warn","ok":endpoint_http,"checked":endpoint_urls.len(),"scope":"CLI host; unauthenticated HTTP probe, not application or cluster readiness"}));
            let service_outcome = services.list(&ListParams::default()).await;
            let service_error = service_outcome.as_ref().err().map(api_error_note);
            let service_list = service_outcome.unwrap_or_else(|_| empty_object_list());
            let target_endpoint_bound = service_error.is_none() && endpoint_urls.iter().all(|url| {
                service_list.items.iter().any(|service| endpoint_list.iter().any(|endpoint| endpoint_matches_service(url, &selected, service, endpoint)))
            });
            // Only a DNS name can be a cluster Service target: an IP literal
            // (an IPv6 host carries no dot) is never in-cluster Service DNS.
            let internal_target = endpoint_urls.iter().any(|raw| {
                url::Url::parse(raw).ok().is_some_and(|url| match url.host() {
                    Some(url::Host::Domain(host)) => {
                        host.contains(".svc") || (!host.contains('.') && host != "localhost")
                    }
                    _ => false,
                })
            });
            checks.push(serde_json::json!({
                "name":"target_endpoint_binding","severity":if internal_target {"error"} else {"info"},
                "ok":target_endpoint_bound,"checked":endpoint_urls.len(),
                "error": service_error,
                "outcome":if internal_target {if target_endpoint_bound {"bound"} else {"unbound"}} else {"external_target_not_applicable"},
            }));
            if !internal_target
                && let Some(check) = checks.iter_mut().find(|check| check["name"] == "endpoint_readiness")
            {
                check["namespace_endpoints_ready"] = check["ok"].clone();
                check["severity"] = serde_json::json!("info");
                check["ok"] = serde_json::json!(false);
                check["skipped"] = serde_json::json!("no selected cluster Service endpoint");
            }
        }
        if !has_projection {
            for check in &mut checks {
                if matches!(check["name"].as_str(), Some("quota_capacity" | "limit_range" | "image_pull_projection" | "referenced_secrets" | "request_fit")) {
                    check["severity"] = serde_json::json!("info");
                    check["ok"] = serde_json::json!(false);
                    check["skipped"] = serde_json::json!(if operator_projection_unknown {"effective operator projection unavailable"} else {"no workload projection; pass --config for planned-input checks"});
                    check["outcome"] = serde_json::json!(if operator_projection_unknown {"unknown"} else {"not_evaluated"});
                    if operator_projection_unknown { check["severity"] = serde_json::json!("warn"); }
                }
            }
        }
        normalize_preflight_outcomes(&mut checks);
        Ok(checks)
    })
}

pub fn debug_snapshot(
    namespace: Option<&str>,
    all_namespaces: bool,
    job_id: Option<&str>,
) -> Result<Value> {
    if let Some(job_id) = job_id {
        ensure_dns_subdomain(job_id, "job ID")?;
    }
    let runtime = tokio::runtime::Runtime::new().context("create Kubernetes client runtime")?;
    runtime.block_on(async move {
        // An all-namespaces snapshot scopes nothing and must not resolve (or
        // guess) a benchmark namespace; a scoped snapshot resolves through
        // the shared contract and refuses when no namespace is selected.
        let scoped = !(all_namespaces && namespace.is_none());
        let (client, selected) = if scoped {
            client_and_namespace(namespace).await?
        } else {
            (cluster_client().await?, String::new())
        };
        collect_debug_snapshot(client, selected, !scoped, job_id).await
    })
}

/// Collect the debug snapshot through an already-resolved client.
async fn collect_debug_snapshot(
    client: Client,
    selected: String,
    cluster_wide: bool,
    job_id: Option<&str>,
) -> Result<Value> {
    let pods: Api<Pod> = if cluster_wide {
        Api::all(client.clone())
    } else {
        Api::namespaced(client.clone(), &selected)
    };
    let events: Api<Event> = if cluster_wide {
        Api::all(client.clone())
    } else {
        Api::namespaced(client.clone(), &selected)
    };
    let nodes: Api<Node> = Api::all(client.clone());
    let jobsets: Api<DynamicObject> = if cluster_wide {
        Api::all_with(client.clone(), &jobset_resource())
    } else {
        Api::namespaced_with(client.clone(), &selected, &jobset_resource())
    };
    let selector = job_id.map(|id| format!("aiperf.nvidia.com/job-id={id}"));
    let pod_list = pods
        .list(
            &ListParams::default()
                .labels(selector.as_deref().unwrap_or(""))
                .limit(MAX_DEBUG_PODS as u32),
        )
        .await?;
    let jobset_list = jobsets
        .list(
            &ListParams::default()
                .labels(selector.as_deref().unwrap_or(""))
                .limit(MAX_DEBUG_PODS as u32),
        )
        .await?;
    let event_list = events
        .list(&ListParams::default().limit(MAX_DEBUG_EVENTS))
        .await?;
    let node_list = nodes
        .list(&ListParams::default().limit(MAX_DEBUG_NODES))
        .await?;
    let mut pod_values = Vec::new();
    for pod in pod_list.items {
        let pod_name = pod.metadata.name.clone();
        let log_values = if let (Some(name), Some(spec)) = (pod_name.as_deref(), pod.spec.as_ref())
        {
            let mut values = Vec::new();
            for container in spec.containers.iter().take(MAX_DEBUG_CONTAINERS_PER_POD) {
                let params = LogParams {
                    container: Some(container.name.clone()),
                    tail_lines: Some(100),
                    timestamps: true,
                    ..LogParams::default()
                };
                let value = match pods.logs(name, &params).await {
                    Ok(log) => {
                        let bytes = log.as_bytes();
                        let end = bytes.len().min(MAX_DEBUG_LOG_BYTES);
                        serde_json::json!({
                            "container": container.name,
                            "log": String::from_utf8_lossy(&bytes[..end]),
                            "truncated": bytes.len() > end,
                        })
                    }
                    Err(error) => serde_json::json!({
                        "container": container.name,
                        "error": error.to_string(),
                    }),
                };
                values.push(value);
            }
            values
        } else {
            Vec::new()
        };
        let value = serde_json::to_value(&pod)?;
        let mut value = redact_kubernetes_output(value);
        if let Value::Object(ref mut object) = value {
            object.insert("logs".to_owned(), Value::Array(log_values));
            object.insert(
                "failure_classification".to_owned(),
                Value::String(pod_failure_classification(&pod)),
            );
        }
        pod_values.push(value);
    }
    let related_names = pod_values
        .iter()
        .filter_map(|pod| pod.pointer("/metadata/name").and_then(Value::as_str))
        .chain(job_id)
        .collect::<std::collections::HashSet<_>>();
    let event_values = event_list
        .items
        .into_iter()
        .filter_map(|event| {
            let related = event
                .involved_object
                .name
                .as_deref()
                .is_some_and(|name| related_names.is_empty() || related_names.contains(name));
            related.then(|| serde_json::to_value(event).unwrap_or(Value::Null))
        })
        .collect::<Vec<_>>();
    let node_values = node_list
        .items
        .into_iter()
        .map(|node| {
            let pressure = node_pressure_classification(&node);
            let mut value = serde_json::to_value(node).unwrap_or(Value::Null);
            if let Value::Object(ref mut object) = value {
                object.insert(
                    "pressure_classification".to_owned(),
                    Value::String(pressure),
                );
            }
            value
        })
        .collect::<Vec<_>>();
    Ok(redact_kubernetes_output(serde_json::json!({
        "namespace": selected,
        "pods": pod_values,
        "jobsets": jobset_list.items.into_iter().map(|jobset| serde_json::to_value(jobset).unwrap_or(Value::Null)).collect::<Vec<_>>(),
        "events": event_values,
        "nodes": node_values,
    })))
}

/// Consume Kubernetes watch records, reconnecting from the last observed
/// resourceVersion when the apiserver closes the bounded watch window.
/// The callback receives redacted, JSON-serializable event envelopes.
#[allow(clippy::too_many_arguments)]
pub fn watch_resources<F>(
    namespace: Option<&str>,
    all_namespaces: bool,
    job_id: Option<&str>,
    running: bool,
    completed: bool,
    failed: bool,
    interval: u64,
    on_event: F,
) -> Result<()>
where
    F: FnMut(Value) -> Result<()>,
{
    if let Some(job_id) = job_id {
        ensure_dns_subdomain(job_id, "job ID")?;
    }
    let all_namespaces = all_namespaces && namespace.is_none();
    let runtime = tokio::runtime::Runtime::new().context("create Kubernetes client runtime")?;
    runtime.block_on(async move {
        // An all-namespaces watch scopes nothing and must not resolve (or
        // guess) a benchmark namespace; a scoped watch resolves through the
        // shared contract and refuses when no namespace is selected.
        let (client, selected_namespace) = if all_namespaces {
            (cluster_client().await?, String::new())
        } else {
            client_and_namespace(namespace).await?
        };
        watch_resources_with_client(
            client,
            selected_namespace,
            all_namespaces,
            job_id,
            running,
            completed,
            failed,
            interval,
            on_event,
        )
        .await
    })
}

#[allow(clippy::too_many_arguments)]
async fn watch_resources_with_client<F>(
    client: kube::Client,
    selected_namespace: String,
    all_namespaces: bool,
    job_id: Option<&str>,
    running: bool,
    completed: bool,
    failed: bool,
    interval: u64,
    on_event: F,
) -> Result<()>
where
    F: FnMut(Value) -> Result<()>,
{
    watch_resources_with_client_and_cancel(
        client,
        selected_namespace,
        all_namespaces,
        job_id,
        running,
        completed,
        failed,
        interval,
        tokio::signal::ctrl_c(),
        on_event,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn watch_resources_with_client_and_cancel<F, C>(
    client: kube::Client,
    selected_namespace: String,
    all_namespaces: bool,
    job_id: Option<&str>,
    running: bool,
    completed: bool,
    failed: bool,
    interval: u64,
    cancel: C,
    mut on_event: F,
) -> Result<()>
where
    F: FnMut(Value) -> Result<()>,
    C: std::future::Future<Output = std::io::Result<()>>,
{
    let job_api: Api<DynamicObject> = if all_namespaces {
        Api::all_with(client.clone(), &resource("AIPerfJob"))
    } else {
        Api::namespaced_with(client.clone(), &selected_namespace, &resource("AIPerfJob"))
    };
    let sweep_api: Api<DynamicObject> = if all_namespaces {
        Api::all_with(client.clone(), &resource("AIPerfSweep"))
    } else {
        Api::namespaced_with(
            client.clone(),
            &selected_namespace,
            &resource("AIPerfSweep"),
        )
    };
    let direct_api: Api<DynamicObject> = if all_namespaces {
        Api::all_with(client.clone(), &jobset_resource())
    } else {
        Api::namespaced_with(client.clone(), &selected_namespace, &jobset_resource())
    };
    let mut direct_rv = String::new();
    let mut job_rv = String::new();
    let mut sweep_rv = String::new();
    let mut reconnects = 0_u32;
    let mut resyncs = 0_u32;
    // The first window re-baselines from a LIST. A watch opened with an empty
    // `resourceVersion` starts at "most recent" with synthetic ADDED events for
    // the current objects, but those are unmarked and are charged to the live
    // window budget; the LIST baseline is framed by barriers and is not.
    let mut seed = true;
    let mut announce_resync = false;
    // The initial baseline is marked too: without a marker its ADDED records
    // are indistinguishable from live creations, so a user tailing `--watch`
    // reads a burst of pre-existing Completed jobs as new arrivals.
    let mut initial_seed = true;
    futures::pin_mut!(cancel);
    loop {
        let timeout = interval as u32;
        let mut params = WatchParams::default().timeout(timeout);
        if let Some(job_id) = job_id {
            params = params.fields(&format!("metadata.name={job_id}"));
        }
        let label = job_id
            .map(|id| format!("aiperf.nvidia.com/job-id={id}"))
            .unwrap_or_else(|| "aiperf.nvidia.com/job-id".to_owned());
        let direct_params = WatchParams::default().timeout(timeout).labels(&label);
        use futures::StreamExt;
        let mut absent = [false; 3];
        let mut window_events = 0_u32;
        let mut window_bytes = 0_usize;
        // A 410 is a hole in the observed history that resuming cannot close.
        // Every collection is re-listed from its own snapshot and the consumer
        // is told, instead of the next watch restarting at "most recent" and
        // losing every deletion inside the gap. The three collections
        // are listed independently, so their resourceVersions do not establish
        // cross-collection consistency; RESYNC is the barrier that makes the
        // consumer discard its previous inventory.
        let mut resync = false;
        if seed {
            let mut job_list = ListParams::default().limit(MAX_INVENTORY_PAGE);
            let mut sweep_list = ListParams::default().limit(MAX_INVENTORY_PAGE);
            if let Some(job_id) = job_id {
                let fields = format!("metadata.name={job_id}");
                job_list = job_list.fields(&fields);
                sweep_list = sweep_list.fields(&fields);
            }
            let direct_list = ListParams::default()
                .limit(MAX_INVENTORY_PAGE)
                .labels(&label);
            let mut sink = InventorySink {
                client: &client,
                running,
                completed,
                failed,
                on_event: &mut on_event,
            };
            tokio::select! {
                signal = &mut cancel => {
                    signal.context("listen for inventory cancellation")?;
                    return Ok(());
                }
                result = async {
                    if announce_resync {
                        sink.emit(serde_json::json!({"type":"RESYNC"}), "inventory", false)?;
                    } else if initial_seed {
                        sink.emit(serde_json::json!({"type":"INITIAL"}), "inventory", false)?;
                    }
                    job_rv = match seed_inventory(
                        &mut sink,
                        "AIPerfJob",
                        &job_api,
                        &job_list,
                        false,
                    )
                    .await?
                    {
                        Some(resource_version) => resource_version,
                        None => {
                            absent[0] = true;
                            String::new()
                        }
                    };
                    sweep_rv = match seed_inventory(
                        &mut sink,
                        "AIPerfSweep",
                        &sweep_api,
                        &sweep_list,
                        false,
                    )
                    .await?
                    {
                        Some(resource_version) => resource_version,
                        None => {
                            absent[1] = true;
                            String::new()
                        }
                    };
                    direct_rv = match seed_inventory(
                        &mut sink,
                        "JobSet",
                        &direct_api,
                        &direct_list,
                        true,
                    )
                    .await?
                    {
                        Some(resource_version) => resource_version,
                        None => {
                            absent[2] = true;
                            String::new()
                        }
                    };
                    ensure!(
                        !absent.iter().all(|missing| *missing),
                        "no supported AIPerf or JobSet CRDs installed; inventory watch is unavailable"
                    );
                    // A completion marker lets a consumer distinguish a
                    // complete baseline from a partial one: RESYNC/INITIAL is
                    // emitted before the re-list, so without this a failed
                    // re-list would leave a truncated ADDED set with no signal.
                    sink.emit(serde_json::json!({"type":"SYNCED"}), "inventory", false)?;
                    // The baseline is not charged to the live window: the
                    // following watch window starts with fresh counters,
                    // exactly like every later window. Carrying the baseline's
                    // size over would fail the first watch event of a healthy
                    // run.
                    seed = false;
                    initial_seed = false;
                    announce_resync = false;
                    reconnects = 0;
                    Ok::<(), anyhow::Error>(())
                } => result?,
            }
        }
        let job_stream = if absent[0] {
            futures::stream::empty().boxed()
        } else {
            tokio::select! {
            signal = &mut cancel => {
                signal.context("listen for inventory cancellation")?;
                return Ok(());
            }
            stream = job_api.watch(&params, &job_rv) => match stream {
                Ok(stream) => stream.boxed(),
                Err(kube::Error::Api(status)) if status.code == 404 => {
                    absent[0] = true;
                    futures::stream::empty().boxed()
                }
                Err(error) => return Err(error).context("watch AIPerfJob resources"),
            }
            }
        };
        let sweep_stream = if absent[1] {
            futures::stream::empty().boxed()
        } else {
            tokio::select! {
            signal = &mut cancel => {
                signal.context("listen for inventory cancellation")?;
                return Ok(());
            }
            stream = sweep_api.watch(&params, &sweep_rv) => match stream {
                Ok(stream) => stream.boxed(),
                Err(kube::Error::Api(status)) if status.code == 404 => {
                    absent[1] = true;
                    futures::stream::empty().boxed()
                }
                Err(error) => return Err(error).context("watch AIPerfSweep resources"),
            }
            }
        };
        let direct_stream = if absent[2] {
            futures::stream::empty().boxed()
        } else {
            tokio::select! {
            signal = &mut cancel => {
                signal.context("listen for inventory cancellation")?;
                return Ok(());
            }
            stream = direct_api.watch(&direct_params, &direct_rv) => match stream {
                Ok(stream) => stream.boxed(),
                Err(kube::Error::Api(status)) if status.code == 404 => {
                    absent[2] = true;
                    futures::stream::empty().boxed()
                }
                Err(error) => return Err(error).context("watch direct JobSet resources"),
            }
            }
        };
        futures::pin_mut!(job_stream, sweep_stream, direct_stream);
        // kube-rs can defer HTTP Status errors until the first stream item.
        // Missing optional CRDs end only that stream; forbidden remains fatal.
        let mut job_done = false;
        let mut sweep_done = false;
        let mut direct_done = false;
        while (!job_done || !sweep_done || !direct_done) && !resync {
            tokio::select! {
                signal = &mut cancel => {
                    signal.context("listen for inventory cancellation")?;
                    return Ok(());
                }
                event = direct_stream.next(), if !direct_done => {
                    match event {
                        Some(Err(kube::Error::Api(status))) if status.code == 404 => { direct_done = true; absent[2] = true; },
                        // `request_events` returns `Ok(stream)` for an HTTP error
                        // status and yields the apiserver Status as the first
                        // *item*, so an expired resourceVersion arrives here
                        // rather than as a `WatchEvent::Error`.
                        Some(Err(kube::Error::Api(status))) if status.code == 410 => { resync = true; },
                        Some(Err(error)) => return Err(error).context("decode direct JobSet watch event"),
                        Some(Ok(WatchEvent::Error(status))) if status.code == 410 => { resync = true; },
                        Some(Ok(event)) => {
                            let (mut envelope, raw_encoded) = watch_event_envelope("JobSet", event, &mut direct_rv)?;
                            let raw_bytes = raw_encoded.len();
                            window_bytes = window_bytes.saturating_add(raw_bytes);
                            window_events += 1;
                            ensure!(window_bytes <= MAX_WATCH_TRANSFER_BYTES && window_events <= MAX_WATCH_EVENTS_PER_WINDOW, "direct watch transfer limit exceeded");
                            if envelope.get("object").is_some() && envelope["type"] != "BOOKMARK" {
                                let object: DynamicObject = serde_json::from_value(envelope["object"].clone())?;
                                // A ready stream branch does not make its projection
                                // instantaneous: keep the same pinned cancellation
                                // future live through every page and ownership GET.
                                let projected = tokio::select! {
                                    signal = &mut cancel => {
                                        signal.context("listen for inventory cancellation")?;
                                        return Ok(());
                                    }
                                    projected = direct::project(client.clone(), object) => projected?,
                                };
                                let Some(projected) = projected else { continue };
                                envelope["object"] = projected;
                            }
                            let envelope = redact_kubernetes_output(envelope);
                            let encoded = serde_json::to_vec(&envelope)?;
                            ensure!(encoded.len() <= MAX_WATCH_RECORD_BYTES, "direct watch record exceeds size limit");
                            window_bytes = window_bytes.saturating_add(encoded.len().saturating_sub(raw_bytes));
                            ensure!(window_bytes <= MAX_WATCH_TRANSFER_BYTES && window_events <= MAX_WATCH_EVENTS_PER_WINDOW, "direct watch transfer limit exceeded");
                            reconnects = 0;
                            if list_phase_matches(&envelope["object"], running, completed, failed) { on_event(envelope)?; }
                        }
                        None => direct_done = true,
                    }
                }
                event = job_stream.next(), if !job_done => {
                    match event {
                        Some(Err(kube::Error::Api(status))) if status.code == 404 => { job_done = true; absent[0] = true; },
                        Some(Err(kube::Error::Api(status))) if status.code == 410 => { resync = true; },
                        Some(Err(error)) => return Err(error).context("decode AIPerfJob watch event"),
                        Some(Ok(WatchEvent::Error(status))) if status.code == 410 => { resync = true; },
                        Some(Ok(event)) => {
                            let (envelope, _) = watch_event_envelope("AIPerfJob", event, &mut job_rv)?;
                            let envelope = redact_kubernetes_output(envelope);
                            let encoded = serde_json::to_vec(&envelope)?;
                            window_bytes = window_bytes.saturating_add(encoded.len());
                            ensure!(window_bytes <= MAX_WATCH_TRANSFER_BYTES, "Kubernetes watch transfer limit exceeded");
                            reconnects = 0;
                            window_events += 1;
                            ensure!(window_events <= MAX_WATCH_EVENTS_PER_WINDOW, "Kubernetes watch event limit exceeded");
                            if list_phase_matches(&envelope["object"], running, completed, failed) {
                                on_event(envelope)?;
                            }
                        },
                        None => job_done = true,
                    }
                }
                event = sweep_stream.next(), if !sweep_done => {
                    match event {
                        Some(Err(kube::Error::Api(status))) if status.code == 404 => { sweep_done = true; absent[1] = true; },
                        Some(Err(kube::Error::Api(status))) if status.code == 410 => { resync = true; },
                        Some(Err(error)) => return Err(error).context("decode AIPerfSweep watch event"),
                        Some(Ok(WatchEvent::Error(status))) if status.code == 410 => { resync = true; },
                        Some(Ok(event)) => {
                            let (envelope, _) = watch_event_envelope("AIPerfSweep", event, &mut sweep_rv)?;
                            let envelope = redact_kubernetes_output(envelope);
                            let encoded = serde_json::to_vec(&envelope)?;
                            window_bytes = window_bytes.saturating_add(encoded.len());
                            ensure!(window_bytes <= MAX_WATCH_TRANSFER_BYTES, "Kubernetes watch transfer limit exceeded");
                            reconnects = 0;
                            window_events += 1;
                            ensure!(window_events <= MAX_WATCH_EVENTS_PER_WINDOW, "Kubernetes watch event limit exceeded");
                            if list_phase_matches(&envelope["object"], running, completed, failed) {
                                on_event(envelope)?;
                            }
                        },
                        None => sweep_done = true,
                    }
                }
            }
        }
        ensure!(
            !absent.iter().all(|missing| *missing),
            "no supported AIPerf or JobSet CRDs installed; inventory watch is unavailable"
        );
        if resync {
            // Re-baseline each collection from its own LIST snapshot and tell
            // the consumer the history has a hole; the next window re-seeds
            // instead of resuming from an expired resourceVersion.
            resyncs = resyncs.saturating_add(1);
            ensure!(
                resyncs <= MAX_CONSECUTIVE_RESYNCS,
                "Kubernetes watch resourceVersion expired {resyncs} consecutive times; the inventory cannot be re-baselined"
            );
            seed = true;
            announce_resync = true;
        } else {
            resyncs = 0;
        }
        // A normal timeoutSeconds completion renews the unbounded watch; it
        // is not a failed reconnect. Cap only the delay for immediate-EOF
        // storms. API, stream, decode, and budget errors above remain fatal.
        reconnects = reconnects.saturating_add(1).min(3);
        tokio::select! {
            signal = &mut cancel => {
                signal.context("listen for inventory cancellation")?;
                return Ok(());
            }
            () = tokio::time::sleep(Duration::from_secs(1_u64 << reconnects)) => {}
        }
    }
}

/// Shared redacting sink for the records emitted while an inventory
/// collection is re-baselined from a LIST.
struct InventorySink<'a, F> {
    client: &'a kube::Client,
    running: bool,
    completed: bool,
    failed: bool,
    on_event: &'a mut F,
}

impl<F> InventorySink<'_, F>
where
    F: FnMut(Value) -> Result<()>,
{
    /// Emit one record. A baseline is proportional to the cluster's
    /// inventory, so its total size and record count are deliberately not
    /// bounded: a healthy inventory is not an error. Each emitted record is
    /// still redacted and must fit the per-record limit, and the page size
    /// bounds acquisition. The live watch window's event and transfer budgets
    /// apply only to the live window that follows, not to the baseline. The
    /// phase filter selects which baseline records are delivered; the
    /// `INITIAL`/`RESYNC`/`SYNCED` barrier records are emitted unfiltered so a
    /// narrow filter cannot hide them.
    fn emit(&mut self, envelope: Value, kind: &str, filtered: bool) -> Result<()> {
        let envelope = redact_kubernetes_output(envelope);
        let encoded = serde_json::to_vec(&envelope).context("encode Kubernetes watch record")?;
        ensure!(
            encoded.len() <= MAX_WATCH_RECORD_BYTES,
            "{kind} watch record exceeds {MAX_WATCH_RECORD_BYTES} byte limit"
        );
        if !filtered
            || list_phase_matches(
                &envelope["object"],
                self.running,
                self.completed,
                self.failed,
            )
        {
            (self.on_event)(envelope)?;
        }
        Ok(())
    }
}

/// Re-baseline one observed collection from a paged LIST: emit one `ADDED`
/// per listed object and return the collection `resourceVersion` the following
/// watch resumes from.
///
/// The collection is paged with continuation tokens, so an inventory larger
/// than one discovery page still seeds. Every page is served from the snapshot
/// identified by the first page's `resourceVersion`, so that value — not a
/// later page's — is the resume point: resuming from the snapshot can replay
/// events, which is safe, whereas resuming past it would drop them.
///
/// `Ok(None)` means the initial LIST found the CRD absent, exactly as a 404 on
/// its watch. A continuation-page failure is always an error.
async fn seed_inventory<F>(
    sink: &mut InventorySink<'_, F>,
    kind: &str,
    api: &Api<DynamicObject>,
    list_params: &ListParams,
    project: bool,
) -> Result<Option<String>>
where
    F: FnMut(Value) -> Result<()>,
{
    let mut resource_version: Option<String> = None;
    let mut continue_token: Option<String> = None;
    loop {
        let params = match &continue_token {
            Some(token) => list_params.clone().continue_token(token),
            None => list_params.clone(),
        };
        let listed = match api.list(&params).await {
            Ok(listed) => listed,
            // Only the initial LIST may treat 404 as an absent optional CRD.
            // Once a page has succeeded, any later failure aborts the partial
            // baseline instead of letting the caller emit SYNCED without it.
            Err(kube::Error::Api(status)) if status.code == 404 && continue_token.is_none() => {
                return Ok(None);
            }
            Err(error) => {
                return Err(error).with_context(|| {
                    format!("list {kind} resources to re-baseline the inventory watch")
                });
            }
        };
        if resource_version.is_none() {
            // Seed from the LIST's own resourceVersion: every object at or
            // before it is already represented by the ADDED records, so the
            // next watch resumes exactly there instead of jumping to "most
            // recent" and dropping the gap.
            let version = listed.metadata.resource_version.unwrap_or_default();
            ensure!(
                !version.is_empty(),
                "{kind} inventory LIST returned no resourceVersion; cannot resume without a gap"
            );
            resource_version = Some(version);
        }
        if project {
            // Project with a bounded fan-out instead of one serial Pod LIST per
            // JobSet: a large inventory would otherwise delay the first watch
            // window by N round-trips. `buffered` yields in listing order, so
            // the baseline stays deterministic.
            use futures::StreamExt;
            let client = sink.client.clone();
            let mut projected = futures::stream::iter(listed.items)
                .map(|object| {
                    let client = client.clone();
                    async move { direct::project(client, object).await }
                })
                .buffered(MAX_INVENTORY_PROJECTION_CONCURRENCY);
            while let Some(result) = projected.next().await {
                let Some(projected) = result? else {
                    continue;
                };
                sink.emit(
                    serde_json::json!({"type":"ADDED","kind":kind,"object": projected}),
                    kind,
                    true,
                )?;
            }
        } else {
            for object in listed.items {
                sink.emit(
                    serde_json::json!({"type":"ADDED","kind":kind,"object": object}),
                    kind,
                    true,
                )?;
            }
        }
        match listed.metadata.continue_.filter(|token| !token.is_empty()) {
            Some(next) => {
                // A server that repeats a continuation token can never make
                // progress; refuse instead of paging forever.
                ensure!(
                    continue_token.as_deref() != Some(next.as_str()),
                    "{kind} inventory LIST repeated a continuation token; the collection cannot be paged"
                );
                continue_token = Some(next);
            }
            None => break,
        }
    }
    Ok(resource_version)
}

/// Match the exact phase selected by the `kube list` status filters.
///
/// `Cancelled` is terminal, but the CLI does not group it with either successful
/// completion or failure. It remains visible when no status filter is selected.
pub fn list_phase_matches(object: &Value, running: bool, completed: bool, failed: bool) -> bool {
    if !running && !completed && !failed {
        return true;
    }
    let phase = object
        .pointer("/status/phase")
        .and_then(Value::as_str)
        .unwrap_or("Unknown");
    match phase {
        "Running" => running,
        "Completed" => completed,
        "Failed" => failed,
        "Cancelled" => false,
        _ => false,
    }
}

fn watch_event_envelope(
    kind: &str,
    event: WatchEvent<DynamicObject>,
    resource_version: &mut String,
) -> Result<(Value, Vec<u8>)> {
    let envelope = match event {
        WatchEvent::Added(object) => {
            *resource_version = object.metadata.resource_version.clone().unwrap_or_default();
            serde_json::json!({"type":"ADDED","kind":kind,"object": object})
        }
        WatchEvent::Modified(object) => {
            *resource_version = object.metadata.resource_version.clone().unwrap_or_default();
            serde_json::json!({"type":"MODIFIED","kind":kind,"object": object})
        }
        WatchEvent::Deleted(object) => {
            *resource_version = object.metadata.resource_version.clone().unwrap_or_default();
            serde_json::json!({"type":"DELETED","kind":kind,"object": object})
        }
        WatchEvent::Bookmark(object) => {
            *resource_version = object.metadata.resource_version.clone();
            serde_json::json!({"type":"BOOKMARK","kind":kind,"object": object})
        }
        // A 410 is a re-baseline request, handled by the watch loop before this
        // point. Clearing the resourceVersion here would restart the next watch
        // at "most recent" and silently lose every deletion inside the gap.
        WatchEvent::Error(status) => {
            serde_json::json!({"type":"ERROR","kind":kind,"status": status})
        }
    };
    let encoded = serde_json::to_vec(&envelope).context("encode Kubernetes watch record")?;
    ensure!(
        encoded.len() <= MAX_WATCH_RECORD_BYTES,
        "Kubernetes watch record exceeds {MAX_WATCH_RECORD_BYTES} byte limit"
    );
    // Hand the encoded bytes back with the value: the direct-stream arm needs
    // this exact serialization's length for its window accounting, and
    // re-encoding the same envelope there was a redundant full JSON encode.
    Ok((envelope, encoded))
}

/// Terminal phases for which the Python cancel command makes no mutation.
pub fn cancel_terminal_phase(object: &Value) -> Option<&str> {
    object["status"]["phase"].as_str().filter(|phase| {
        matches!(*phase, "Completed" | "Failed" | "Cancelled")
            || (object["kind"] == "AIPerfSweep"
                && matches!(*phase, "Succeeded" | "PartiallyFailed"))
    })
}

/// Bounded attempts for an optimistic-concurrency write that lost a race to another
/// writer of the same incarnation (HTTP 409 on the `resourceVersion` precondition).
const CONFLICT_ATTEMPTS: u32 = 5;

/// Whether the apiserver rejected a write on its `resourceVersion` precondition.
fn is_write_conflict(error: &kube::Error) -> bool {
    matches!(error, kube::Error::Api(status) if status.code == 409)
}

/// Set the one mutable CR control, `spec.cancel`, through an explicit merge patch.
///
/// `uid` is the incarnation the caller observed. Each attempt re-reads the
/// object, refuses an object whose UID differs (before any terminal no-op, so a
/// terminal replacement is reported as replaced, never as the caller's own
/// finished object), and sends the read `metadata.resourceVersion` as an
/// apiserver-enforced precondition (the `patch_secret_data` / lease-renewal
/// idiom). A 409 means another writer touched the same incarnation between the
/// read and the patch: the cancel is idempotent, so it re-reads and re-checks the
/// UID, up to [`CONFLICT_ATTEMPTS`] times. A recreated object is never patched;
/// the call fails rather than silently cancelling a replacement the caller never
/// observed.
pub fn cancel(kind: &str, name: &str, namespace: Option<&str>, uid: &str) -> Result<Value> {
    let runtime = tokio::runtime::Runtime::new().context("create Kubernetes client runtime")?;
    runtime.block_on(async move {
        let (client, namespace) = client_and_namespace(namespace).await?;
        let api: Api<DynamicObject> = Api::namespaced_with(client, &namespace, &resource(kind));
        let observed = api
            .get(name)
            .await
            .context("read cancellation target phase")?;
        cancel_async(&api, kind, name, &namespace, uid, observed).await
    })
}

/// Cancel the supplied live observation without constructing a nested runtime.
/// A conflict refreshes the version, never the caller's selected identity.
pub async fn cancel_async(
    api: &Api<DynamicObject>,
    kind: &str,
    name: &str,
    namespace: &str,
    uid: &str,
    observed: DynamicObject,
) -> Result<Value> {
    ensure!(
        !uid.is_empty(),
        "cancellation observation has no metadata.uid"
    );
    let mut observed = serde_json::to_value(observed).context("encode cancellation target")?;
    let mut attempt = 0;
    loop {
        attempt += 1;
        let observed_uid = observed
            .pointer("/metadata/uid")
            .and_then(Value::as_str)
            .context("cancellation target has no metadata.uid")?;
        anyhow::ensure!(
            observed_uid == uid,
            "cancel {kind} {name} in namespace {namespace} was requested for UID {uid} but the \
                 object now has UID {observed_uid}: it was replaced, so no cancel was applied"
        );
        if cancel_terminal_phase(&observed).is_some() {
            return Ok(observed);
        }
        let resource_version = observed
            .pointer("/metadata/resourceVersion")
            .and_then(Value::as_str)
            .filter(|version| !version.is_empty())
            .context("cancellation target has no metadata.resourceVersion")?;
        match api
            .patch(
                name,
                &PatchParams::default(),
                &Patch::Merge(serde_json::json!({
                    "metadata": {"resourceVersion": resource_version},
                    "spec": {"cancel": true},
                })),
            )
            .await
        {
            Ok(patched) => {
                return serde_json::to_value(patched).context("encode Kubernetes API response");
            }
            Err(error) if is_write_conflict(&error) && attempt < CONFLICT_ATTEMPTS => {
                tracing::debug!(
                    kind,
                    name,
                    attempt,
                    "cancel lost a resourceVersion race; re-reading"
                );
                observed = serde_json::to_value(
                    api.get(name)
                        .await
                        .context("re-read cancellation target after conflict")?,
                )?;
            }
            Err(error) => {
                return Err(error)
                    .with_context(|| format!("cancel {kind} {name} in namespace {namespace}"));
            }
        }
    }
}

/// Outcome of a mutation bound to an observed workload incarnation.
#[derive(Debug)]
pub enum MutationOutcome {
    /// The apiserver acknowledged the mutation (or cancellation was already set).
    Applied(Value),
    /// The observed incarnation is absent; no deletion is credited.
    Gone,
    /// A different incarnation now occupies the name.
    Replaced,
    /// The same incarnation changed during a conditional write.
    Conflict,
    /// The observation omitted mandatory mutation identity.
    MissingIdentity,
}

/// The exact workload observed before a destructive command asks for consent.
pub struct MutationTarget {
    pub kind: String,
    pub name: String,
    pub namespace: String,
    object: DynamicObject,
    config: config::Loaded,
    direct: Option<direct::Target>,
}

/// Resolve across both kinds unless the caller explicitly selected one.
pub fn resolve_delete_target(
    name: &str,
    kind: Option<&str>,
    namespace: &str,
    kubeconfig: Option<&str>,
    context: Option<&str>,
) -> Result<MutationTarget> {
    let runtime = tokio::runtime::Runtime::new().context("create Kubernetes client runtime")?;
    let _selection =
        (kubeconfig.is_some() || context.is_some()).then(|| config::select(kubeconfig, context));
    runtime.block_on(async move {
        let config = load_client_config().await?;
        let client = create_scoped_kubernetes_client(config.clone())?;
        let namespace = namespace.to_owned();
        let kinds = match kind {
            Some("JobSet") => Vec::new(),
            Some(kind) => vec![kind],
            None => vec!["AIPerfJob", "AIPerfSweep"],
        };
        let mut found = None;
        for kind in kinds {
            let api: Api<DynamicObject> =
                Api::namespaced_with(client.clone(), &namespace, &resource(kind));
            let object = match api.get(name).await {
                Ok(object) => object,
                Err(kube::Error::Api(error)) if error.code == 404 => continue,
                Err(error) => return Err(error).context("resolve workload for deletion"),
            };
            ensure!(object.metadata.name.as_deref() == Some(name)
                && object.metadata.namespace.as_deref() == Some(namespace.as_str())
                && object.types.as_ref().is_some_and(|types| types.kind == kind),
                "mutation target response changed kind, name or namespace");
            ensure!(found.is_none(), "Both an AIPerfJob and AIPerfSweep named {name:?} exist in namespace {namespace}. Re-run with --kind job or --kind sweep.");
            found = Some(MutationTarget {
                kind: kind.to_owned(),
                name: name.to_owned(),
                namespace: namespace.clone(),
                object,
                config: config.clone(),
                direct: None,
            });
        }
        if (kind == Some("JobSet") || (kind.is_none() && found.is_none()))
            && let Some(direct) = direct::resolve(client, &namespace, name).await?
        {
            found = Some(MutationTarget {
                kind:"JobSet".to_owned(), name:name.to_owned(), namespace:namespace.clone(),
                object:direct.anchor.clone(), config:config.clone(), direct:Some(direct),
            });
        }
        found.with_context(|| if kind == Some("JobSet") {
            format!("No verified direct ownership anchor for job {name:?} in namespace {namespace}; a JobSet may still exist. Inspect the workload manually; suffix-based deletion is refused")
        } else {
            format!("No {} named {name:?} in namespace {namespace}", kind.unwrap_or("AIPerfJob, AIPerfSweep or owned direct workload"))
        })
    })
}

/// Retain the list observation, including its UID and resourceVersion, across consent.
/// Direct workloads additionally retain their independently verified ownership graph.
pub fn cleanup_target(observed: &Value, namespace: &str) -> Result<MutationTarget> {
    let kind = observed["kind"]
        .as_str()
        .context("listed resource has no kind")?;
    let name = observed
        .get("jobId")
        .or_else(|| observed.pointer("/metadata/name"))
        .and_then(Value::as_str)
        .context("listed resource has no name")?;
    let object: DynamicObject = serde_json::from_value(observed.clone())?;
    ensure!(
        object.metadata.namespace.as_deref() == Some(namespace),
        "listed resource namespace changed"
    );
    let runtime = tokio::runtime::Runtime::new().context("create Kubernetes client runtime")?;
    runtime.block_on(async {
        let config = load_client_config().await?;
        let direct = if kind == "JobSet" {
            let client = create_scoped_kubernetes_client(config.clone())?;
            Some(
                direct::resolve(client, namespace, name)
                    .await?
                    .context("direct workload ownership could not be verified")?,
            )
        } else {
            None
        };
        Ok(MutationTarget {
            kind: kind.to_owned(),
            name: name.to_owned(),
            namespace: namespace.to_owned(),
            object,
            config,
            direct,
        })
    })
}

fn mutation_identity(object: &DynamicObject) -> Option<(&str, &str)> {
    Some((
        object
            .metadata
            .uid
            .as_deref()
            .filter(|value| !value.is_empty())?,
        object
            .metadata
            .resource_version
            .as_deref()
            .filter(|value| !value.is_empty())?,
    ))
}

async fn reobserve(
    api: &Api<DynamicObject>,
    original: &DynamicObject,
) -> Result<std::result::Result<DynamicObject, MutationOutcome>> {
    let name = original
        .metadata
        .name
        .as_deref()
        .context("mutation target has no name")?;
    let current = match api.get(name).await {
        Ok(current) => current,
        Err(kube::Error::Api(error)) if error.code == 404 => return Ok(Err(MutationOutcome::Gone)),
        Err(error) => return Err(error).context("reobserve mutation target"),
    };
    let Some((uid, _)) = mutation_identity(original) else {
        return Ok(Err(MutationOutcome::MissingIdentity));
    };
    if current.metadata.uid.as_deref() != Some(uid) {
        return Ok(Err(MutationOutcome::Replaced));
    }
    ensure!(
        current.metadata.name == original.metadata.name
            && current.metadata.namespace == original.metadata.namespace,
        "mutation observation changed name or namespace"
    );
    if mutation_identity(&current).is_none() {
        return Ok(Err(MutationOutcome::MissingIdentity));
    }
    Ok(Ok(current))
}

async fn cancel_observed_async(
    api: &Api<DynamicObject>,
    original: &DynamicObject,
) -> Result<MutationOutcome> {
    // A failed/ambiguous PATCH is never replayed. Each attempt GETs, checks UID,
    // and rebases onto the latest RV; an already-applied cancel needs no write.
    // Every exit returns; only a conflict on attempts 0 and 1 goes round again.
    let mut next_attempt = 0_u32;
    loop {
        let attempt = next_attempt;
        next_attempt += 1;
        let current = match reobserve(api, original).await? {
            Ok(current) => current,
            Err(outcome) => return Ok(outcome),
        };
        let value = serde_json::to_value(&current)?;
        if cancel_terminal_phase(&value).is_some()
            || value.pointer("/spec/cancel").and_then(Value::as_bool) == Some(true)
        {
            return Ok(MutationOutcome::Applied(value));
        }
        let (uid, version) =
            mutation_identity(&current).context("cancellation target lacks identity")?;
        let patch = Patch::<Value>::Json(serde_json::from_value(serde_json::json!([
            {"op":"test","path":"/metadata/uid","value":uid},
            {"op":"test","path":"/metadata/resourceVersion","value":version},
            {"op":"add","path":"/spec/cancel","value":true}
        ]))?);
        let name = current
            .metadata
            .name
            .as_deref()
            .context("cancellation target lacks name")?;
        match api.patch(name, &PatchParams::default(), &patch).await {
            Ok(patched) => {
                ensure!(
                    patched.metadata.name == original.metadata.name
                        && patched.metadata.namespace == original.metadata.namespace
                        && patched.metadata.uid == original.metadata.uid
                        && mutation_identity(&patched).is_some(),
                    "cancellation acknowledgment lost exact identity; no further mutation attempted"
                );
                return Ok(MutationOutcome::Applied(serde_json::to_value(patched)?));
            }
            Err(kube::Error::Api(error)) if error.code == 404 => return Ok(MutationOutcome::Gone),
            Err(kube::Error::Api(error)) if matches!(error.code, 409 | 422) => {
                if attempt == 2 {
                    return match reobserve(api, original).await? {
                        Err(outcome) => Ok(outcome),
                        Ok(_) => Ok(MutationOutcome::Conflict),
                    };
                }
            }
            Err(error) => {
                // Recover an applied-but-lost response only by observation.
                let current = match reobserve(api, original).await? {
                    Ok(current) => current,
                    Err(outcome) => return Ok(outcome),
                };
                let value = serde_json::to_value(current)?;
                if value.pointer("/spec/cancel").and_then(Value::as_bool) == Some(true) {
                    return Ok(MutationOutcome::Applied(value));
                }
                return Err(error).context("cancel outcome unconfirmed; no mutation replayed");
            }
        }
    }
}

async fn delete_observed_async(
    api: &Api<DynamicObject>,
    original: &DynamicObject,
    after_cancel: bool,
) -> Result<MutationOutcome> {
    let current = match reobserve(api, original).await? {
        Ok(current) => current,
        Err(outcome) => return Ok(outcome),
    };
    let (uid, version) = mutation_identity(&current).context("delete target lacks identity")?;
    // Cancellation deliberately makes this an active-workload delete. Rebase its
    // RV over status updates reacting to cancel, but never rebase terminal-only
    // selection or a standalone deletion across confirmation.
    if !after_cancel && current.metadata.resource_version != original.metadata.resource_version {
        return Ok(MutationOutcome::Conflict);
    }
    let params = DeleteParams {
        preconditions: Some(Preconditions {
            uid: Some(uid.to_owned()),
            resource_version: Some(version.to_owned()),
        }),
        ..Default::default()
    };
    let name = current
        .metadata
        .name
        .as_deref()
        .context("delete target lacks name")?;
    match api.delete(name, &params).await {
        Ok(_) => Ok(MutationOutcome::Applied(Value::Null)),
        Err(kube::Error::Api(error)) if error.code == 404 => Ok(MutationOutcome::Gone),
        Err(kube::Error::Api(error)) if error.code == 409 => {
            match reobserve(api, original).await? {
                Err(outcome) => Ok(outcome),
                Ok(_) => Ok(MutationOutcome::Conflict),
            }
        }
        Err(error) => {
            // A lost response can follow a successful deletion. Observe once,
            // never replay the DELETE or credit an unacknowledged removal.
            match reobserve(api, original).await? {
                Err(outcome) => Ok(outcome),
                Ok(_) => Err(error).context("delete observed workload; effects may be unconfirmed"),
            }
        }
    }
}

/// Mutate only the observed workload, rechecking identity immediately before writes.
/// `cancel_first` requests cancellation, not a graceful wind-down: deletion follows
/// immediately, as with Kubernetes cascading deletion. Direct teardown keeps its
/// stronger ownership, reverse-order and disappearance checks.
pub fn mutate_observed(
    target: &MutationTarget,
    cancel_first: bool,
    delete: bool,
) -> Result<MutationOutcome> {
    if mutation_identity(&target.object).is_none() {
        return Ok(MutationOutcome::MissingIdentity);
    }
    let runtime = tokio::runtime::Runtime::new().context("create Kubernetes client runtime")?;
    runtime.block_on(async {
        let client = create_scoped_kubernetes_client(target.config.clone())?;
        if let Some(direct) = &target.direct {
            if target.kind == "JobSet"
                && target
                    .object
                    .types
                    .as_ref()
                    .is_some_and(|types| types.kind == "JobSet")
            {
                let api =
                    Api::namespaced_with(client.clone(), &target.namespace, &jobset_resource());
                if let Err(outcome) = reobserve(&api, &target.object).await? {
                    return Ok(outcome);
                }
            }
            ensure!(
                delete,
                "direct workloads cannot be cancelled through a CR patch"
            );
            direct::delete(client, &target.namespace, direct).await?;
            return Ok(MutationOutcome::Applied(Value::Null));
        }
        let api = Api::namespaced_with(client, &target.namespace, &resource(&target.kind));
        let mut observation = target.object.clone();
        if cancel_first {
            let outcome = cancel_observed_async(&api, &observation).await?;
            if !delete {
                return Ok(outcome);
            }
            match outcome {
                MutationOutcome::Applied(value) => observation = serde_json::from_value(value)?,
                outcome => return Ok(outcome),
            }
        }
        delete_observed_async(&api, &observation, cancel_first).await
    })
}

/// Delete only the CR incarnation selected in the confirmed cleanup inventory.
/// UID-only preconditions tolerate ordinary status/version churn.
pub fn delete(kind: &str, name: &str, namespace: Option<&str>, uid: &str) -> Result<()> {
    ensure!(!uid.is_empty(), "cleanup target has no metadata.uid");
    ensure!(
        matches!(kind, "AIPerfJob" | "AIPerfSweep"),
        "cleanup CR kind is invalid"
    );
    let runtime = tokio::runtime::Runtime::new().context("create Kubernetes client runtime")?;
    runtime.block_on(async move {
        let (client, namespace) = client_and_namespace(namespace).await?;
        let api: Api<DynamicObject> = Api::namespaced_with(client, &namespace, &resource(kind));
        let params = DeleteParams {
            preconditions: Some(kube::api::Preconditions {
                uid: Some(uid.to_owned()),
                resource_version: None,
            }),
            ..DeleteParams::default()
        };
        api.delete(name, &params)
            .await
            .with_context(|| format!("delete {kind} {name} in namespace {namespace}"))?;
        Ok(())
    })
}

/// Write controller-owned CR status through the status subresource.
pub fn replace_status(
    kind: &str,
    name: &str,
    namespace: &str,
    uid: &str,
    resource_version: &str,
    status: Value,
) -> Result<String> {
    let runtime = tokio::runtime::Runtime::new().context("create Kubernetes client runtime")?;
    runtime.block_on(replace_status_async(
        kind,
        name,
        namespace,
        uid,
        resource_version,
        status,
    ))
}

/// Publish an aggregate computed from the supplied snapshot without replacing
/// an operator-harvested reference. Every path, including recovery, supplies its
/// computation's originating version; a pre-read never adopts a newer version.
pub fn publish_sweep_aggregate_status(
    name: &str,
    namespace: &str,
    uid: &str,
    snapshot_version: &str,
    status: Value,
) -> Result<Option<String>> {
    let runtime = tokio::runtime::Runtime::new().context("create Kubernetes client runtime")?;
    runtime.block_on(async {
        let (client, _) = client_and_namespace(Some(namespace)).await?;
        let api: Api<DynamicObject> =
            Api::namespaced_with(client, namespace, &resource("AIPerfSweep"));
        publish_sweep_aggregate_status_with_api(&api, name, uid, snapshot_version, status).await
    })
}

async fn publish_sweep_aggregate_status_with_api(
    api: &Api<DynamicObject>,
    name: &str,
    uid: &str,
    snapshot_version: &str,
    status: Value,
) -> Result<Option<String>> {
    ensure!(
        !uid.is_empty() && !snapshot_version.is_empty(),
        "aggregate snapshot requires UID and resourceVersion"
    );
    let current = api.get(name).await?;
    ensure!(
        current.metadata.uid.as_deref() == Some(uid),
        "aggregate target UID changed or is missing; no status persisted"
    );
    if current
        .data
        .pointer("/status/resultsAvailable")
        .and_then(Value::as_bool)
        == Some(true)
        && current
            .data
            .pointer("/status/aggregateRef/url")
            .and_then(Value::as_str)
            .is_some_and(|url| !url.is_empty())
    {
        return Ok(None);
    }
    let version = current
        .metadata
        .resource_version
        .filter(|value| !value.is_empty())
        .context("sweep has no resourceVersion")?;
    if snapshot_version != version {
        return Err(StatusWriteConflict.into());
    }
    let mut operations = vec![
        serde_json::json!({"op":"test", "path":"/metadata/uid", "value":uid}),
        serde_json::json!({"op":"test", "path":"/metadata/resourceVersion", "value":snapshot_version}),
    ];
    for (key, value) in status
        .as_object()
        .context("sweep aggregate status must be an object")?
    {
        let key = key.replace('~', "~0").replace('/', "~1");
        operations
            .push(serde_json::json!({"op":"add", "path":format!("/status/{key}"), "value":value}));
    }
    // JSON add replaces whole fields; merge patch would retain stale children,
    // confidence and aggregateRef members. Failed JSON tests may return 422.
    let patch = Patch::<Value>::Json(serde_json::from_value(Value::Array(operations))?);
    let patched = match api
        .patch_status(
            name,
            &PatchParams {
                field_manager: Some("aiperf-sweep-controller".to_owned()),
                ..PatchParams::default()
            },
            &patch,
        )
        .await
    {
        Ok(patched) => patched,
        Err(error) if is_write_conflict(&error) => return Err(StatusWriteConflict.into()),
        Err(kube::Error::Api(rejection)) if rejection.code == 422 => {
            // This classification is specific to this writer's UID/RV tests,
            // not a global interpretation of 422 (merge-patch validation still
            // fails). Do not resend anything; the owner must recompute.
            let live = api
                .get(name)
                .await
                .context("re-read aggregate target after JSON Patch rejection")?;
            ensure!(
                live.metadata.uid.as_deref() == Some(uid),
                "aggregate target UID changed or is missing after JSON Patch rejection; no status persisted"
            );
            let live_version = live
                .metadata
                .resource_version
                .filter(|value| !value.is_empty())
                .context("aggregate target lost resourceVersion after rejection")?;
            if live_version != snapshot_version {
                return Err(StatusWriteConflict.into());
            }
            return Err(kube::Error::Api(rejection))
                .context("publish fenced sweep aggregate status");
        }
        Err(error) => return Err(error).context("publish fenced sweep aggregate status"),
    };
    ensure!(
        patched.metadata.uid.as_deref() == Some(uid),
        "aggregate response UID changed"
    );
    Ok(Some(
        patched
            .metadata
            .resource_version
            .filter(|version| !version.is_empty())
            .context("aggregate status response has no resourceVersion")?,
    ))
}

/// A status computation lost its originating snapshot. Only its reconcile owner
/// may retry, after observing and recomputing from the new object.
#[derive(Debug, thiserror::Error)]
#[error("status snapshot changed; re-read and recompute before retrying")]
pub struct StatusWriteConflict;

/// Write a status computed from exactly `uid` and `resource_version`.
/// Never adopt a newer version for an old computation. Return the successful
/// response's version so sequential durable writes can advance their own cursor.
/// Missing/replaced objects are errors, not successful persistence.
pub async fn replace_status_async(
    kind: &str,
    name: &str,
    namespace: &str,
    uid: &str,
    resource_version: &str,
    status: Value,
) -> Result<String> {
    ensure!(
        !uid.is_empty() && !resource_version.is_empty(),
        "status snapshot requires UID and resourceVersion"
    );
    let (client, _) = client_and_namespace(Some(namespace)).await?;
    let api: Api<DynamicObject> = Api::namespaced_with(client, namespace, &resource(kind));
    replace_status_with_api(&api, kind, name, uid, resource_version, status).await
}

async fn replace_status_with_api(
    api: &Api<DynamicObject>,
    kind: &str,
    name: &str,
    uid: &str,
    resource_version: &str,
    status: Value,
) -> Result<String> {
    let current = api
        .get(name)
        .await
        .with_context(|| format!("read {kind} {name} before status update"))?;
    if current.metadata.uid.as_deref() != Some(uid) {
        tracing::warn!(
            kind,
            name,
            observed_uid = uid,
            current_uid = current.metadata.uid.as_deref().unwrap_or(""),
            "status write refused: the observed incarnation was replaced or has no UID"
        );
        anyhow::bail!(
            "status target {kind} {name} UID changed from {uid} to {}; no status persisted",
            current.metadata.uid.as_deref().unwrap_or("<missing>")
        );
    }
    let current_version = current
        .metadata
        .resource_version
        .as_deref()
        .filter(|version| !version.is_empty())
        .context("status target has no resourceVersion")?;
    if current_version != resource_version {
        return Err(StatusWriteConflict.into());
    }
    let patched = api
        .patch_status(
            name,
            &PatchParams::default(),
            &Patch::Merge(serde_json::json!({
                "metadata": {"uid": uid, "resourceVersion": resource_version},
                "status": status,
            })),
        )
        .await
        .map_err(|error| {
            if is_write_conflict(&error) {
                anyhow::Error::new(StatusWriteConflict)
            } else {
                anyhow::Error::new(error).context(format!("update {kind} {name} status"))
            }
        })?;
    ensure!(
        patched.metadata.uid.as_deref() == Some(uid),
        "status response UID changed"
    );
    patched
        .metadata
        .resource_version
        .filter(|version| !version.is_empty())
        .context("persisted status response has no resourceVersion")
}

#[cfg(test)]
#[path = "client/identity_tests.rs"]
mod identity_tests;

#[cfg(test)]
mod tests {
    use super::replace_status_async;
    use super::{
        MissingLogTarget, PodLogEvent, PodLogs, attach_backoff, collect_cr_endpoint_urls,
        controller_api_port, controller_pod_name, count_selected_pods, dashboard_url,
        endpoint_matches_service, endpoint_tcp_ready, image_reference_valid,
        is_exact_controller_owned, is_not_found_error, missing_log_target_selection,
        operator_service_target, order_pod_log_targets, pod_log_targets,
        publish_sweep_aggregate_status, quantity_value, requests_fit_node, result_proxy_path,
        results_server_port, results_sidecar_port, stream_log, terminal_progress_frame,
        validate_direct_documents, watch_event_envelope, watch_resources_with_client,
        watch_resources_with_client_and_cancel,
    };
    use anyhow::anyhow;
    use k8s_openapi::api::core::v1::{
        Container, ContainerPort, Endpoints, Pod, PodSpec, Service, ServicePort, ServiceSpec,
    };
    use kube::api::{DynamicObject, ObjectMeta, WatchEvent};
    use std::collections::BTreeMap;

    /// Core kinds must NOT be resolved into the AIPerf CRD's group.
    ///
    /// A ConfigMap resolved into the AIPerf group would ask the apiserver for
    /// `configmaps.aiperf.nvidia.com`, while the sweep-controller Role grants
    /// `apiGroups: [""] resources: ["configmaps"]`, so the request would 403 on
    /// the group. Asserting the resolved `ApiResource` pins this without a cluster.
    #[test]
    fn core_kinds_resolve_in_the_core_group() {
        for kind in ["ConfigMap", "Secret", "Pod", "Node", "Namespace", "Event"] {
            let resource = super::resource(kind);
            assert_eq!(resource.group, "", "{kind} must be in the core group");
            assert_eq!(resource.version, "v1", "{kind} must be v1");
            assert_eq!(resource.api_version, "v1", "{kind} apiVersion");
        }
        assert_eq!(super::resource("ConfigMap").plural, "configmaps");
        assert_eq!(super::resource("Secret").plural, "secrets");

        // The AIPerf custom resources stay in their own group.
        for kind in ["AIPerfJob", "AIPerfSweep"] {
            let resource = super::resource(kind);
            assert_eq!(resource.group, super::GROUP, "{kind} group");
            assert_eq!(resource.version, super::VERSION, "{kind} version");
        }
    }

    #[test]
    fn diagnostics_redact_urls_echoed_outside_url_fields() {
        let value = super::redact_kubernetes_output(serde_json::json!({
            "status":{"message":"endpoint https://example.invalid?api%5Fkey=message-canary refused"},
            "metadata":{"annotations":{"description":"https://user:annotation-canary@example.invalid"}},
            "spec":{"containers":[{"env":[{"name":"BASE_URL","value":"https://example.invalid?token=env-canary"}]}]}
        }));
        let text = value.to_string();
        for canary in ["message-canary", "annotation-canary", "env-canary"] {
            assert!(!text.contains(canary), "{text}");
        }
        assert!(text.contains("<redacted>"));
    }

    #[test]
    fn list_filters_use_exact_oracle_phases() {
        for phase in [
            "Running",
            "Completed",
            "Succeeded",
            "Failed",
            "Cancelled",
            "Unknown",
        ] {
            let object = serde_json::json!({"status":{"phase":phase}});
            assert!(super::list_phase_matches(&object, false, false, false));
            assert_eq!(
                super::list_phase_matches(&object, true, false, false),
                phase == "Running"
            );
            assert_eq!(
                super::list_phase_matches(&object, false, true, false),
                phase == "Completed"
            );
            assert_eq!(
                super::list_phase_matches(&object, false, false, true),
                phase == "Failed"
            );
        }
    }

    fn watch_query_value(uri: &http::Uri, key: &str) -> Option<String> {
        url::form_urlencoded::parse(uri.query().unwrap_or_default().as_bytes())
            .find_map(|(candidate, value)| (candidate == key).then(|| value.into_owned()))
    }

    fn is_watch_request(uri: &http::Uri) -> bool {
        watch_query_value(uri, "watch").as_deref() == Some("true")
    }

    fn inventory_list_body(resource_version: &str, items: Vec<serde_json::Value>) -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({
            "apiVersion": "v1",
            "kind": "List",
            "metadata": {"resourceVersion": resource_version},
            "items": items,
        }))
        .expect("encode inventory LIST response")
    }

    fn inventory_list_page_body(
        resource_version: &str,
        continue_token: Option<&str>,
        items: Vec<serde_json::Value>,
    ) -> Vec<u8> {
        let mut metadata = serde_json::json!({"resourceVersion": resource_version});
        if let Some(token) = continue_token {
            metadata["continue"] = serde_json::Value::String(token.to_owned());
        }
        serde_json::to_vec(&serde_json::json!({
            "apiVersion": "v1",
            "kind": "List",
            "metadata": metadata,
            "items": items,
        }))
        .expect("encode inventory LIST page")
    }

    fn kubernetes_status_body(code: u16, reason: &str) -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({
            "kind": "Status",
            "apiVersion": "v1",
            "status": "Failure",
            "message": format!("injected {reason}"),
            "code": code,
            "reason": reason,
        }))
        .expect("encode Kubernetes Status response")
    }

    fn existing_job(resource_version: &str) -> serde_json::Value {
        serde_json::json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1",
            "kind": "AIPerfJob",
            "metadata": {
                "name": "job-a",
                "namespace": "bench",
                "resourceVersion": resource_version,
            },
            "status": {"phase": "Running"},
        })
    }

    fn existing_job_named(name: &str, resource_version: &str) -> serde_json::Value {
        serde_json::json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1",
            "kind": "AIPerfJob",
            "metadata": {
                "name": name,
                "namespace": "bench",
                "resourceVersion": resource_version,
            },
            "status": {"phase": "Running"},
        })
    }

    fn existing_sweep_named(name: &str, resource_version: &str) -> serde_json::Value {
        serde_json::json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1",
            "kind": "AIPerfSweep",
            "metadata": {
                "name": name,
                "namespace": "bench",
                "resourceVersion": resource_version,
            },
            "status": {"phase": "Running"},
        })
    }

    fn paged_inventory_client(
        pages: Vec<(Option<&'static str>, Vec<serde_json::Value>)>,
    ) -> (
        kube::Client,
        std::sync::Arc<std::sync::Mutex<Vec<http::Uri>>>,
    ) {
        let pages = std::sync::Arc::new(pages);
        let serving_pages = std::sync::Arc::clone(&pages);
        let requests = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let serving_requests = std::sync::Arc::clone(&requests);
        let service = tower::service_fn(move |request: http::Request<kube::client::Body>| {
            let pages = std::sync::Arc::clone(&serving_pages);
            let requests = std::sync::Arc::clone(&serving_requests);
            async move {
                let uri = request.uri().clone();
                let index = {
                    let mut requests = requests.lock().expect("LIST request log");
                    let index = requests.len();
                    requests.push(uri.clone());
                    index
                };
                let expected_token = if index == 0 { None } else { pages[index - 1].0 };
                assert_eq!(
                    watch_query_value(&uri, "continue").as_deref(),
                    expected_token
                );
                let (next_token, items) = &pages[index];
                let body = inventory_list_page_body("100", *next_token, items.clone());
                Ok::<_, std::convert::Infallible>(
                    http::Response::builder()
                        .status(http::StatusCode::OK)
                        .header("content-type", "application/json")
                        .body(kube::client::Body::from(body))
                        .expect("build inventory LIST response"),
                )
            }
        });
        (kube::Client::new(service, "bench"), requests)
    }

    #[tokio::test]
    async fn paged_inventory_returns_every_item_including_the_final_partial_page() {
        let pages = vec![
            (
                Some("page-2"),
                (0..2)
                    .map(|index| existing_job_named(&format!("job-{index}"), "99"))
                    .collect(),
            ),
            (
                Some("page-3"),
                (2..4)
                    .map(|index| existing_job_named(&format!("job-{index}"), "99"))
                    .collect(),
            ),
            (None, vec![existing_job_named("job-4", "99")]),
        ];
        let (client, requests) = paged_inventory_client(pages);
        let api: kube::Api<DynamicObject> =
            kube::Api::namespaced_with(client, "bench", &super::resource("AIPerfJob"));
        let items = super::list_all_pages(
            &api,
            &kube::api::ListParams::default().limit(super::MAX_INVENTORY_PAGE),
            "AIPerfJob",
            false,
        )
        .await
        .expect("read the complete paged inventory");
        let names = items
            .iter()
            .filter_map(|item| item.metadata.name.as_deref())
            .collect::<Vec<_>>();
        assert_eq!(names, ["job-0", "job-1", "job-2", "job-3", "job-4"]);

        let requests = requests.lock().expect("LIST request log");
        assert_eq!(requests.len(), 3, "all three pages must be requested");
        for uri in requests.iter() {
            assert_eq!(watch_query_value(uri, "limit").as_deref(), Some("1000"));
        }
    }

    #[tokio::test]
    async fn paged_inventory_rejects_a_repeated_continuation_token() {
        let pages = vec![
            (Some("same-token"), vec![existing_job_named("job-0", "99")]),
            (Some("same-token"), vec![existing_job_named("job-1", "99")]),
        ];
        let (client, requests) = paged_inventory_client(pages);
        let api: kube::Api<DynamicObject> =
            kube::Api::namespaced_with(client, "bench", &super::resource("AIPerfJob"));
        let error = super::list_all_pages(
            &api,
            &kube::api::ListParams::default().limit(super::MAX_INVENTORY_PAGE),
            "AIPerfJob",
            false,
        )
        .await
        .expect_err("a repeated token must fail instead of looping forever");
        assert!(error.to_string().contains("repeated a continuation token"));
        assert_eq!(requests.lock().expect("LIST request log").len(), 2);
    }

    #[tokio::test]
    async fn paged_inventory_rejects_a_multi_token_continuation_cycle() {
        let pages = vec![
            (Some("page-a"), vec![existing_job_named("job-0", "99")]),
            (Some("page-b"), vec![existing_job_named("job-1", "99")]),
            (Some("page-a"), vec![existing_job_named("job-2", "99")]),
        ];
        let (client, requests) = paged_inventory_client(pages);
        let api: kube::Api<DynamicObject> =
            kube::Api::namespaced_with(client, "bench", &super::resource("AIPerfJob"));
        let error = super::list_all_pages(
            &api,
            &kube::api::ListParams::default().limit(super::MAX_INVENTORY_PAGE),
            "AIPerfJob",
            false,
        )
        .await
        .expect_err("a continuation cycle must fail instead of looping forever");
        assert!(error.to_string().contains("repeated a continuation token"));
        assert_eq!(requests.lock().expect("LIST request log").len(), 3);
    }

    #[tokio::test]
    async fn paged_inventory_treats_only_an_initial_404_as_empty() {
        for initial_404 in [true, false] {
            let requests = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let serving_requests = std::sync::Arc::clone(&requests);
            let service = tower::service_fn(move |request: http::Request<kube::client::Body>| {
                let requests = std::sync::Arc::clone(&serving_requests);
                async move {
                    let index = {
                        let mut requests = requests.lock().expect("LIST request log");
                        let index = requests.len();
                        requests.push(request.uri().clone());
                        index
                    };
                    let (status, body) = if index == 0 && !initial_404 {
                        (
                            http::StatusCode::OK,
                            inventory_list_page_body("100", Some("page-2"), Vec::new()),
                        )
                    } else {
                        if index == 1 {
                            assert_eq!(
                                watch_query_value(request.uri(), "continue").as_deref(),
                                Some("page-2")
                            );
                        }
                        (
                            http::StatusCode::NOT_FOUND,
                            kubernetes_status_body(404, "NotFound"),
                        )
                    };
                    Ok::<_, std::convert::Infallible>(
                        http::Response::builder()
                            .status(status)
                            .header("content-type", "application/json")
                            .body(kube::client::Body::from(body))
                            .expect("build inventory LIST response"),
                    )
                }
            });
            let client = kube::Client::new(service, "bench");
            let api: kube::Api<DynamicObject> =
                kube::Api::namespaced_with(client, "bench", &super::resource("AIPerfJob"));
            let result = super::list_all_pages(
                &api,
                &kube::api::ListParams::default().limit(super::MAX_INVENTORY_PAGE),
                "AIPerfJob",
                true,
            )
            .await;
            if initial_404 {
                assert!(
                    result
                        .expect("an initially absent optional CRD lists as empty")
                        .is_empty()
                );
            } else {
                assert!(
                    result
                        .expect_err("a later 404 must not return a partial inventory")
                        .to_string()
                        .contains("NotFound")
                );
            }
            assert_eq!(
                requests.lock().expect("LIST request log").len(),
                if initial_404 { 1 } else { 2 }
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn idle_watch_renews_ten_windows_and_still_fails_on_api_errors() {
        let requests = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let serving = std::sync::Arc::clone(&requests);
        let service = tower::service_fn(move |request: http::Request<kube::client::Body>| {
            let requests = std::sync::Arc::clone(&serving);
            async move {
                let request_count = {
                    let mut requests = requests.lock().expect("watch request log");
                    requests.push(request.uri().path().to_owned());
                    requests.len()
                };
                let (status, body) = if !is_watch_request(request.uri()) {
                    (http::StatusCode::OK, inventory_list_body("1", Vec::new()))
                } else if request_count == 34 {
                    (
                        http::StatusCode::INTERNAL_SERVER_ERROR,
                        kubernetes_status_body(500, "InternalError"),
                    )
                } else {
                    (http::StatusCode::OK, Vec::new())
                };
                Ok::<_, std::convert::Infallible>(
                    http::Response::builder()
                        .status(status)
                        .header("content-type", "application/json")
                        .body(kube::client::Body::from(body))
                        .expect("build watch response"),
                )
            }
        });
        let client = kube::Client::new(service, "bench");
        let error = watch_resources_with_client(
            client,
            "bench".to_owned(),
            false,
            None,
            false,
            false,
            false,
            5,
            |_| Ok(()),
        )
        .await
        .expect_err("the injected API failure after ten idle windows must remain fatal");
        assert!(
            error.to_string().contains("decode AIPerfJob watch event"),
            "{error:#}"
        );
        assert!(
            !format!("{error:#}").contains("reconnect limit"),
            "ordinary empty windows must not exhaust a reconnect budget: {error:#}"
        );

        let requests = requests.lock().expect("watch request log");
        assert_eq!(requests.len(), 36, "{requests:?}");
        for paths in requests[..33].as_chunks::<3>().0 {
            assert!(paths[0].ends_with("/aiperfjobs"), "{paths:?}");
            assert!(paths[1].ends_with("/aiperfsweeps"), "{paths:?}");
            assert!(paths[2].ends_with("/jobsets"), "{paths:?}");
        }
        assert!(requests[33].ends_with("/aiperfjobs"), "{requests:?}");
        assert!(requests[34].ends_with("/aiperfsweeps"), "{requests:?}");
        assert!(requests[35].ends_with("/jobsets"), "{requests:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn inventory_watch_lists_preexisting_objects_before_watching() {
        let requests = std::sync::Arc::new(std::sync::Mutex::new(Vec::<http::Uri>::new()));
        let serving = std::sync::Arc::clone(&requests);
        let service = tower::service_fn(move |request: http::Request<kube::client::Body>| {
            let requests = std::sync::Arc::clone(&serving);
            async move {
                let uri = request.uri().clone();
                requests
                    .lock()
                    .expect("watch request log")
                    .push(uri.clone());
                let body = if is_watch_request(&uri) {
                    Vec::new()
                } else if uri.path().ends_with("/aiperfjobs") {
                    inventory_list_body("42", vec![existing_job("41")])
                } else {
                    inventory_list_body("1", Vec::new())
                };
                Ok::<_, std::convert::Infallible>(
                    http::Response::builder()
                        .status(http::StatusCode::OK)
                        .header("content-type", "application/json")
                        .body(kube::client::Body::from(body))
                        .expect("build inventory response"),
                )
            }
        });
        let client = kube::Client::new(service, "bench");
        let events = std::sync::Arc::new(std::sync::Mutex::new(Vec::<serde_json::Value>::new()));
        let recorded = std::sync::Arc::clone(&events);
        let cancel = async {
            aiperf_core::clock::test_util::paused_clock::PausedClock::sleep_for(
                std::time::Duration::from_secs(1),
            )
            .await;
            Ok::<(), std::io::Error>(())
        };
        let result = watch_resources_with_client_and_cancel(
            client,
            "bench".to_owned(),
            false,
            Some("job-a"),
            false,
            false,
            false,
            5,
            cancel,
            move |event| {
                recorded.lock().expect("watch event log").push(event);
                Ok(())
            },
        )
        .await;
        assert!(result.is_ok(), "initial inventory watch failed: {result:?}");

        let events = events.lock().expect("watch event log");
        assert_eq!(events.len(), 3, "{events:?}");
        assert_eq!(events[0]["type"], "INITIAL");
        assert_eq!(events[1]["type"], "ADDED");
        assert_eq!(events[1]["kind"], "AIPerfJob");
        assert_eq!(events[1]["object"]["metadata"]["name"], "job-a");
        assert_eq!(events[2]["type"], "SYNCED");
        drop(events);

        let requests = requests.lock().expect("watch request log");
        assert_eq!(requests.len(), 6, "{requests:?}");
        for uri in requests.iter().filter(|uri| !is_watch_request(uri)) {
            assert_eq!(watch_query_value(uri, "limit").as_deref(), Some("1000"));
        }
        for uri in requests[..2].iter() {
            assert_eq!(
                watch_query_value(uri, "fieldSelector").as_deref(),
                Some("metadata.name=job-a")
            );
        }
        assert_eq!(
            watch_query_value(&requests[2], "labelSelector").as_deref(),
            Some("aiperf.nvidia.com/job-id=job-a")
        );
        let job_watch = requests
            .iter()
            .find(|uri| uri.path().ends_with("/aiperfjobs") && is_watch_request(uri))
            .expect("initial AIPerfJob watch");
        assert_eq!(
            watch_query_value(job_watch, "resourceVersion").as_deref(),
            Some("42"),
            "the first watch must resume from the LIST, not from most-recent"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn inventory_watch_continuation_404_fails_without_synced_or_watch() {
        let requests = std::sync::Arc::new(std::sync::Mutex::new(Vec::<http::Uri>::new()));
        let serving = std::sync::Arc::clone(&requests);
        let service = tower::service_fn(move |request: http::Request<kube::client::Body>| {
            let requests = std::sync::Arc::clone(&serving);
            async move {
                let uri = request.uri().clone();
                requests
                    .lock()
                    .expect("watch request log")
                    .push(uri.clone());
                let (status, body) = if is_watch_request(&uri) {
                    (http::StatusCode::OK, Vec::new())
                } else if uri.path().ends_with("/aiperfjobs") {
                    match watch_query_value(&uri, "continue").as_deref() {
                        None => (
                            http::StatusCode::OK,
                            inventory_list_page_body(
                                "100",
                                Some("jobs-page-2"),
                                vec![existing_job("99")],
                            ),
                        ),
                        Some("jobs-page-2") => (
                            http::StatusCode::NOT_FOUND,
                            kubernetes_status_body(404, "NotFound"),
                        ),
                        Some(other) => panic!("unexpected AIPerfJob continue token {other}"),
                    }
                } else {
                    (http::StatusCode::OK, inventory_list_body("100", Vec::new()))
                };
                Ok::<_, std::convert::Infallible>(
                    http::Response::builder()
                        .status(status)
                        .header("content-type", "application/json")
                        .body(kube::client::Body::from(body))
                        .expect("build inventory response"),
                )
            }
        });
        let client = kube::Client::new(service, "bench");
        let events = std::sync::Arc::new(std::sync::Mutex::new(Vec::<serde_json::Value>::new()));
        let recorded = std::sync::Arc::clone(&events);
        let cancel = async {
            aiperf_core::clock::test_util::paused_clock::PausedClock::sleep_for(
                std::time::Duration::from_secs(1),
            )
            .await;
            Ok::<(), std::io::Error>(())
        };
        let error = watch_resources_with_client_and_cancel(
            client,
            "bench".to_owned(),
            false,
            None,
            false,
            false,
            false,
            5,
            cancel,
            move |event| {
                recorded.lock().expect("watch event log").push(event);
                Ok(())
            },
        )
        .await
        .expect_err("a failed continuation must abort the partial baseline");
        assert!(
            format!("{error:#}").contains("list AIPerfJob resources to re-baseline"),
            "{error:#}"
        );

        let events = events.lock().expect("watch event log");
        assert_eq!(events.len(), 2, "{events:?}");
        assert_eq!(events[0]["type"], "INITIAL");
        assert_eq!(events[1]["type"], "ADDED");
        assert!(
            events.iter().all(|event| event["type"] != "SYNCED"),
            "a partial baseline must never claim SYNCED: {events:?}"
        );
        drop(events);

        let requests = requests.lock().expect("watch request log");
        assert!(
            requests.iter().all(|uri| !is_watch_request(uri)),
            "a failed baseline must not open a watch from partial state: {requests:?}"
        );
        let job_lists = requests
            .iter()
            .filter(|uri| uri.path().ends_with("/aiperfjobs"))
            .collect::<Vec<_>>();
        assert_eq!(job_lists.len(), 2, "{requests:?}");
        assert_eq!(
            watch_query_value(job_lists[1], "continue").as_deref(),
            Some("jobs-page-2")
        );
    }

    #[tokio::test(start_paused = true)]
    async fn inventory_watch_all_initial_404_fails_without_synced_or_watch() {
        let requests = std::sync::Arc::new(std::sync::Mutex::new(Vec::<http::Uri>::new()));
        let serving = std::sync::Arc::clone(&requests);
        let service = tower::service_fn(move |request: http::Request<kube::client::Body>| {
            let requests = std::sync::Arc::clone(&serving);
            async move {
                let uri = request.uri().clone();
                requests
                    .lock()
                    .expect("watch request log")
                    .push(uri.clone());
                let (status, body) = if is_watch_request(&uri) {
                    (http::StatusCode::OK, Vec::new())
                } else {
                    (
                        http::StatusCode::NOT_FOUND,
                        kubernetes_status_body(404, "NotFound"),
                    )
                };
                Ok::<_, std::convert::Infallible>(
                    http::Response::builder()
                        .status(status)
                        .header("content-type", "application/json")
                        .body(kube::client::Body::from(body))
                        .expect("build inventory response"),
                )
            }
        });
        let client = kube::Client::new(service, "bench");
        let events = std::sync::Arc::new(std::sync::Mutex::new(Vec::<serde_json::Value>::new()));
        let recorded = std::sync::Arc::clone(&events);
        let cancel = async {
            aiperf_core::clock::test_util::paused_clock::PausedClock::sleep_for(
                std::time::Duration::from_secs(1),
            )
            .await;
            Ok::<(), std::io::Error>(())
        };
        let error = watch_resources_with_client_and_cancel(
            client,
            "bench".to_owned(),
            false,
            None,
            false,
            false,
            false,
            5,
            cancel,
            move |event| {
                recorded.lock().expect("watch event log").push(event);
                Ok(())
            },
        )
        .await
        .expect_err("a watch with no supported CRDs must fail");
        assert!(
            format!("{error:#}").contains("no supported AIPerf or JobSet CRDs installed"),
            "{error:#}"
        );

        let events = events.lock().expect("watch event log");
        assert_eq!(events.as_slice(), &[serde_json::json!({"type":"INITIAL"})]);
        drop(events);
        let requests = requests.lock().expect("watch request log");
        assert_eq!(requests.len(), 3, "{requests:?}");
        assert!(requests.iter().all(|uri| !is_watch_request(uri)));
    }

    #[tokio::test(start_paused = true)]
    async fn inventory_watch_initial_list_404_only_marks_that_crd_absent() {
        let requests = std::sync::Arc::new(std::sync::Mutex::new(Vec::<http::Uri>::new()));
        let serving = std::sync::Arc::clone(&requests);
        let service = tower::service_fn(move |request: http::Request<kube::client::Body>| {
            let requests = std::sync::Arc::clone(&serving);
            async move {
                let uri = request.uri().clone();
                requests
                    .lock()
                    .expect("watch request log")
                    .push(uri.clone());
                let (status, body) = if is_watch_request(&uri) {
                    (http::StatusCode::OK, Vec::new())
                } else if uri.path().ends_with("/aiperfjobs") {
                    (
                        http::StatusCode::NOT_FOUND,
                        kubernetes_status_body(404, "NotFound"),
                    )
                } else if uri.path().ends_with("/aiperfsweeps") {
                    (
                        http::StatusCode::OK,
                        inventory_list_body("100", vec![existing_sweep_named("sweep-a", "99")]),
                    )
                } else {
                    (http::StatusCode::OK, inventory_list_body("100", Vec::new()))
                };
                Ok::<_, std::convert::Infallible>(
                    http::Response::builder()
                        .status(status)
                        .header("content-type", "application/json")
                        .body(kube::client::Body::from(body))
                        .expect("build inventory response"),
                )
            }
        });
        let client = kube::Client::new(service, "bench");
        let events = std::sync::Arc::new(std::sync::Mutex::new(Vec::<serde_json::Value>::new()));
        let recorded = std::sync::Arc::clone(&events);
        let cancel = async {
            aiperf_core::clock::test_util::paused_clock::PausedClock::sleep_for(
                std::time::Duration::from_secs(3),
            )
            .await;
            Ok::<(), std::io::Error>(())
        };
        let result = watch_resources_with_client_and_cancel(
            client,
            "bench".to_owned(),
            false,
            None,
            false,
            false,
            false,
            5,
            cancel,
            move |event| {
                recorded.lock().expect("watch event log").push(event);
                Ok(())
            },
        )
        .await;
        assert!(
            result.is_ok(),
            "an absent optional CRD must not fail the watch: {result:?}"
        );

        let events = events.lock().expect("watch event log");
        assert_eq!(events.len(), 3, "{events:?}");
        assert_eq!(events[0]["type"], "INITIAL");
        assert_eq!(events[1]["type"], "ADDED");
        assert_eq!(events[1]["kind"], "AIPerfSweep");
        assert_eq!(events[2]["type"], "SYNCED");
        drop(events);

        let requests = requests.lock().expect("watch request log");
        assert_eq!(
            requests
                .iter()
                .filter(|uri| uri.path().ends_with("/aiperfjobs") && !is_watch_request(uri))
                .count(),
            1,
            "the next window must not repeat the initial LIST: {requests:?}"
        );
        assert_eq!(
            requests
                .iter()
                .filter(|uri| uri.path().ends_with("/aiperfjobs") && is_watch_request(uri))
                .count(),
            1,
            "the next window re-probes a collection whose initial LIST was absent: {requests:?}"
        );
        assert_eq!(
            requests
                .iter()
                .filter(|uri| uri.path().ends_with("/aiperfsweeps") && is_watch_request(uri))
                .count(),
            2,
            "the surviving collection must reach a second watch window: {requests:?}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn inventory_watch_open_404_only_marks_that_crd_absent() {
        let requests = std::sync::Arc::new(std::sync::Mutex::new(Vec::<http::Uri>::new()));
        let serving = std::sync::Arc::clone(&requests);
        let service = tower::service_fn(move |request: http::Request<kube::client::Body>| {
            let requests = std::sync::Arc::clone(&serving);
            async move {
                let uri = request.uri().clone();
                requests
                    .lock()
                    .expect("watch request log")
                    .push(uri.clone());
                let (status, body) = if is_watch_request(&uri) {
                    if uri.path().ends_with("/aiperfjobs") {
                        (
                            http::StatusCode::NOT_FOUND,
                            kubernetes_status_body(404, "NotFound"),
                        )
                    } else {
                        (http::StatusCode::OK, Vec::new())
                    }
                } else if uri.path().ends_with("/aiperfjobs") {
                    (
                        http::StatusCode::OK,
                        inventory_list_body("100", vec![existing_job("99")]),
                    )
                } else {
                    (http::StatusCode::OK, inventory_list_body("100", Vec::new()))
                };
                Ok::<_, std::convert::Infallible>(
                    http::Response::builder()
                        .status(status)
                        .header("content-type", "application/json")
                        .body(kube::client::Body::from(body))
                        .expect("build inventory response"),
                )
            }
        });
        let client = kube::Client::new(service, "bench");
        let events = std::sync::Arc::new(std::sync::Mutex::new(Vec::<serde_json::Value>::new()));
        let recorded = std::sync::Arc::clone(&events);
        let cancel = async {
            aiperf_core::clock::test_util::paused_clock::PausedClock::sleep_for(
                std::time::Duration::from_secs(3),
            )
            .await;
            Ok::<(), std::io::Error>(())
        };
        let result = watch_resources_with_client_and_cancel(
            client,
            "bench".to_owned(),
            false,
            None,
            false,
            false,
            false,
            5,
            cancel,
            move |event| {
                recorded.lock().expect("watch event log").push(event);
                Ok(())
            },
        )
        .await;
        assert!(
            result.is_ok(),
            "a watch-open 404 must remain scoped to that CRD: {result:?}"
        );

        let events = events.lock().expect("watch event log");
        assert_eq!(events.len(), 3, "{events:?}");
        assert_eq!(events[0]["type"], "INITIAL");
        assert_eq!(events[1]["type"], "ADDED");
        assert_eq!(events[2]["type"], "SYNCED");
        drop(events);

        let requests = requests.lock().expect("watch request log");
        assert_eq!(
            requests
                .iter()
                .filter(|uri| uri.path().ends_with("/aiperfjobs") && !is_watch_request(uri))
                .count(),
            1,
            "a watch-open 404 must not force a re-baseline: {requests:?}"
        );
        assert_eq!(
            requests
                .iter()
                .filter(|uri| uri.path().ends_with("/aiperfjobs") && is_watch_request(uri))
                .count(),
            2,
            "the next window re-probes the absent CRD without a re-baseline: {requests:?}"
        );
        assert_eq!(
            requests
                .iter()
                .filter(|uri| uri.path().ends_with("/aiperfsweeps") && is_watch_request(uri))
                .count(),
            2,
            "the surviving collection must reach a second watch window: {requests:?}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn inventory_watch_seeds_baselines_larger_than_one_page_and_the_record_budget() {
        // 1,030 AIPerfJobs spread over two LIST pages (1,000 + 30) plus five
        // sweeps: more than the 1,000-object discovery page and more than the
        // 1,024-record window budget. A healthy cluster this size must seed
        // instead of refusing the continuation or the aggregate inventory.
        const JOBS: usize = 1030;
        const SWEEPS: usize = 5;
        let requests = std::sync::Arc::new(std::sync::Mutex::new(Vec::<http::Uri>::new()));
        let serving = std::sync::Arc::clone(&requests);
        let service = tower::service_fn(move |request: http::Request<kube::client::Body>| {
            let requests = std::sync::Arc::clone(&serving);
            async move {
                let uri = request.uri().clone();
                requests
                    .lock()
                    .expect("watch request log")
                    .push(uri.clone());
                let body = if is_watch_request(&uri) {
                    Vec::new()
                } else if uri.path().ends_with("/aiperfjobs") {
                    match watch_query_value(&uri, "continue").as_deref() {
                        None => inventory_list_page_body(
                            "100",
                            Some("jobs-page-2"),
                            (0..1000)
                                .map(|index| existing_job_named(&format!("job-{index}"), "99"))
                                .collect(),
                        ),
                        Some("jobs-page-2") => inventory_list_page_body(
                            "100",
                            None,
                            (1000..JOBS)
                                .map(|index| existing_job_named(&format!("job-{index}"), "99"))
                                .collect(),
                        ),
                        Some(other) => panic!("unexpected AIPerfJob continue token {other}"),
                    }
                } else if uri.path().ends_with("/aiperfsweeps") {
                    inventory_list_body(
                        "100",
                        (0..SWEEPS)
                            .map(|index| existing_sweep_named(&format!("sweep-{index}"), "99"))
                            .collect(),
                    )
                } else {
                    inventory_list_body("100", Vec::new())
                };
                Ok::<_, std::convert::Infallible>(
                    http::Response::builder()
                        .status(http::StatusCode::OK)
                        .header("content-type", "application/json")
                        .body(kube::client::Body::from(body))
                        .expect("build inventory response"),
                )
            }
        });
        let client = kube::Client::new(service, "bench");
        let events = std::sync::Arc::new(std::sync::Mutex::new(Vec::<serde_json::Value>::new()));
        let recorded = std::sync::Arc::clone(&events);
        let cancel = async {
            aiperf_core::clock::test_util::paused_clock::PausedClock::sleep_for(
                std::time::Duration::from_secs(1),
            )
            .await;
            Ok::<(), std::io::Error>(())
        };
        let result = watch_resources_with_client_and_cancel(
            client,
            "bench".to_owned(),
            false,
            None,
            false,
            false,
            false,
            5,
            cancel,
            move |event| {
                recorded.lock().expect("watch event log").push(event);
                Ok(())
            },
        )
        .await;
        assert!(
            result.is_ok(),
            "a baseline larger than one page and the record budget must seed: {result:?}"
        );

        let events = events.lock().expect("watch event log");
        assert_eq!(
            events.len(),
            JOBS + SWEEPS + 2,
            "every listed object must be emitted as ADDED, framed by INITIAL and SYNCED"
        );
        assert_eq!(events[0]["type"], "INITIAL");
        assert_eq!(events.last().expect("SYNCED")["type"], "SYNCED");
        assert!(
            events[1..events.len() - 1]
                .iter()
                .all(|event| event["type"] == "ADDED")
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| event["kind"] == "AIPerfJob")
                .count(),
            JOBS
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| event["kind"] == "AIPerfSweep")
                .count(),
            SWEEPS
        );
        drop(events);

        let requests = requests.lock().expect("watch request log");
        let job_lists = requests
            .iter()
            .filter(|uri| uri.path().ends_with("/aiperfjobs") && !is_watch_request(uri))
            .collect::<Vec<_>>();
        assert_eq!(job_lists.len(), 2, "{requests:?}");
        assert_eq!(watch_query_value(job_lists[0], "continue"), None);
        assert_eq!(
            watch_query_value(job_lists[1], "continue").as_deref(),
            Some("jobs-page-2"),
            "the second page must be fetched with the continuation token"
        );
        for uri in &job_lists {
            assert_eq!(watch_query_value(uri, "limit").as_deref(), Some("1000"));
        }
        let job_watch = requests
            .iter()
            .find(|uri| uri.path().ends_with("/aiperfjobs") && is_watch_request(uri))
            .expect("initial AIPerfJob watch");
        assert_eq!(
            watch_query_value(job_watch, "resourceVersion").as_deref(),
            Some("100"),
            "the watch must resume from the first page's snapshot resourceVersion"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn inventory_watch_baseline_at_the_window_limits_does_not_consume_the_live_budget() {
        fn record_len(kind: &str, object: &serde_json::Value) -> usize {
            let envelope = super::redact_kubernetes_output(
                serde_json::json!({"type":"ADDED","kind":kind,"object":object}),
            );
            serde_json::to_vec(&envelope)
                .expect("encode seed record")
                .len()
        }

        fn seed_bytes(jobs: &[serde_json::Value]) -> usize {
            let initial = serde_json::to_vec(&serde_json::json!({"type":"INITIAL"}))
                .expect("encode INITIAL")
                .len();
            let synced = serde_json::to_vec(&serde_json::json!({"type":"SYNCED"}))
                .expect("encode SYNCED")
                .len();
            initial
                + jobs
                    .iter()
                    .map(|job| record_len("AIPerfJob", job))
                    .sum::<usize>()
                + synced
        }

        // INITIAL + 1,022 ADDED records + SYNCED exactly fill the event budget.
        // Size the padding from the serialized envelopes so SYNCED also lands
        // exactly on the byte budget: the baseline then consumes both live
        // window budgets in full, which the live window must not inherit.
        const SEED_JOBS: usize = super::MAX_WATCH_EVENTS_PER_WINDOW as usize - 2;
        let mut jobs = (0..SEED_JOBS)
            .map(|index| {
                let mut job = existing_job_named(&format!("seed-{index}"), "99");
                job["metadata"]["annotations"] = serde_json::json!({"padding": ""});
                job
            })
            .collect::<Vec<_>>();
        let padding_bytes = super::MAX_WATCH_TRANSFER_BYTES
            .checked_sub(seed_bytes(&jobs))
            .expect("unpadded seed fits the watch window");
        let padding_per_job = padding_bytes / SEED_JOBS;
        let extra_padding = padding_bytes % SEED_JOBS;
        for (index, job) in jobs.iter_mut().enumerate() {
            let padding = padding_per_job + usize::from(index == 0) * extra_padding;
            job["metadata"]["annotations"]["padding"] =
                serde_json::Value::String("x".repeat(padding));
        }
        assert_eq!(seed_bytes(&jobs), super::MAX_WATCH_TRANSFER_BYTES);
        assert!(
            jobs.iter()
                .all(|job| record_len("AIPerfJob", job) <= super::MAX_WATCH_RECORD_BYTES)
        );

        let jobs = std::sync::Arc::new(jobs);
        let serving_jobs = std::sync::Arc::clone(&jobs);
        let service = tower::service_fn(move |request: http::Request<kube::client::Body>| {
            let jobs = std::sync::Arc::clone(&serving_jobs);
            async move {
                let uri = request.uri().clone();
                let body = if is_watch_request(&uri) {
                    let object = if uri.path().ends_with("/aiperfjobs") {
                        existing_job_named("live-job", "101")
                    } else if uri.path().ends_with("/aiperfsweeps") {
                        existing_sweep_named("live-sweep", "101")
                    } else if uri.path().ends_with("/jobsets") {
                        serde_json::json!({
                            "apiVersion": "jobset.x-k8s.io/v1alpha2",
                            "kind": "JobSet",
                            "metadata": {
                                "name": "live-direct",
                                "namespace": "bench",
                                "resourceVersion": "101",
                                "labels": {"aiperf.nvidia.com/job-id": "live-direct"},
                            },
                            "status": {
                                "conditions": [{"type": "Completed", "status": "True"}],
                            },
                        })
                    } else {
                        panic!("unexpected watch path {}", uri.path());
                    };
                    let mut body =
                        serde_json::to_vec(&serde_json::json!({"type":"ADDED","object":object}))
                            .expect("encode live watch event");
                    body.push(b'\n');
                    body
                } else if uri.path().ends_with("/pods") {
                    inventory_list_body("100", Vec::new())
                } else if uri.path().ends_with("/aiperfjobs") {
                    match watch_query_value(&uri, "continue").as_deref() {
                        None => inventory_list_page_body(
                            "100",
                            Some("jobs-page-2"),
                            jobs[..1000].to_vec(),
                        ),
                        Some("jobs-page-2") => {
                            inventory_list_page_body("100", None, jobs[1000..].to_vec())
                        }
                        Some(other) => panic!("unexpected AIPerfJob continue token {other}"),
                    }
                } else if uri.path().ends_with("/aiperfsweeps") || uri.path().ends_with("/jobsets")
                {
                    inventory_list_body("100", Vec::new())
                } else {
                    panic!("unexpected inventory path {}", uri.path());
                };
                Ok::<_, std::convert::Infallible>(
                    http::Response::builder()
                        .status(http::StatusCode::OK)
                        .header("content-type", "application/json")
                        .body(kube::client::Body::from(body))
                        .expect("build inventory response"),
                )
            }
        });
        let client = kube::Client::new(service, "bench");
        let events = std::sync::Arc::new(std::sync::Mutex::new(Vec::<serde_json::Value>::new()));
        let recorded = std::sync::Arc::clone(&events);
        let cancel = async {
            aiperf_core::clock::test_util::paused_clock::PausedClock::sleep_for(
                std::time::Duration::from_secs(1),
            )
            .await;
            Ok::<(), std::io::Error>(())
        };
        let result = watch_resources_with_client_and_cancel(
            client,
            "bench".to_owned(),
            false,
            None,
            false,
            false,
            false,
            5,
            cancel,
            move |event| {
                recorded.lock().expect("watch event log").push(event);
                Ok(())
            },
        )
        .await;
        assert!(
            result.is_ok(),
            "a baseline that fills both window limits must not consume the live watch budget: {result:?}"
        );

        let events = events.lock().expect("watch event log");
        let seed_records = super::MAX_WATCH_EVENTS_PER_WINDOW as usize;
        assert_eq!(events.len(), seed_records + 3, "{events:?}");
        assert_eq!(events[0]["type"], "INITIAL");
        assert_eq!(events[seed_records - 1]["type"], "SYNCED");
        assert_eq!(
            events[..seed_records]
                .iter()
                .map(|event| serde_json::to_vec(event)
                    .expect("encode recorded seed")
                    .len())
                .sum::<usize>(),
            super::MAX_WATCH_TRANSFER_BYTES,
            "the baseline must be exactly at both live window limits"
        );
        for (kind, name) in [
            ("AIPerfJob", "live-job"),
            ("AIPerfSweep", "live-sweep"),
            ("JobSet", "live-direct"),
        ] {
            assert_eq!(
                events[seed_records..]
                    .iter()
                    .filter(|event| {
                        event["type"] == "ADDED"
                            && event["kind"] == kind
                            && event["object"]["metadata"]["name"] == name
                    })
                    .count(),
                1,
                "the first live {kind} event must be emitted after a full seed: {events:?}"
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn expired_resource_version_relists_and_emits_resync_for_both_410_forms() {
        for watch_event_error in [false, true] {
            let requests = std::sync::Arc::new(std::sync::Mutex::new(Vec::<http::Uri>::new()));
            let serving = std::sync::Arc::clone(&requests);
            let service = tower::service_fn(move |request: http::Request<kube::client::Body>| {
                let requests = std::sync::Arc::clone(&serving);
                async move {
                    let uri = request.uri().clone();
                    let watching = is_watch_request(&uri);
                    let job_request = uri.path().ends_with("/aiperfjobs");
                    let prior_job_requests = {
                        let mut requests = requests.lock().expect("watch request log");
                        let count = requests
                            .iter()
                            .filter(|prior| {
                                prior.path().ends_with("/aiperfjobs")
                                    && is_watch_request(prior) == watching
                            })
                            .count();
                        requests.push(uri.clone());
                        count
                    };
                    let (status, body) = if !watching {
                        if job_request {
                            let version = if prior_job_requests == 0 { "42" } else { "43" };
                            (
                                http::StatusCode::OK,
                                inventory_list_body(version, vec![existing_job(version)]),
                            )
                        } else {
                            (http::StatusCode::OK, inventory_list_body("1", Vec::new()))
                        }
                    } else if job_request && prior_job_requests == 0 {
                        if watch_event_error {
                            let status: serde_json::Value =
                                serde_json::from_slice(&kubernetes_status_body(410, "Expired"))
                                    .expect("decode injected Status");
                            let mut body = serde_json::to_vec(&serde_json::json!({
                                "type": "ERROR",
                                "object": status,
                            }))
                            .expect("encode expired watch event");
                            body.push(b'\n');
                            (http::StatusCode::OK, body)
                        } else {
                            (
                                http::StatusCode::GONE,
                                kubernetes_status_body(410, "Expired"),
                            )
                        }
                    } else {
                        (http::StatusCode::OK, Vec::new())
                    };
                    Ok::<_, std::convert::Infallible>(
                        http::Response::builder()
                            .status(status)
                            .header("content-type", "application/json")
                            .body(kube::client::Body::from(body))
                            .expect("build inventory response"),
                    )
                }
            });
            let client = kube::Client::new(service, "bench");
            let events =
                std::sync::Arc::new(std::sync::Mutex::new(Vec::<serde_json::Value>::new()));
            let recorded = std::sync::Arc::clone(&events);
            let cancel = async {
                aiperf_core::clock::test_util::paused_clock::PausedClock::sleep_for(
                    std::time::Duration::from_secs(3),
                )
                .await;
                Ok::<(), std::io::Error>(())
            };
            let result = watch_resources_with_client_and_cancel(
                client,
                "bench".to_owned(),
                false,
                None,
                false,
                false,
                false,
                5,
                cancel,
                move |event| {
                    recorded.lock().expect("watch event log").push(event);
                    Ok(())
                },
            )
            .await;
            assert!(
                result.is_ok(),
                "410 recovery failed (WatchEvent::Error={watch_event_error}): {result:?}"
            );

            let events = events.lock().expect("watch event log");
            assert_eq!(events.len(), 6, "{events:?}");
            assert_eq!(events[0], serde_json::json!({"type": "INITIAL"}));
            assert_eq!(events[1]["type"], "ADDED");
            assert_eq!(events[1]["object"]["metadata"]["resourceVersion"], "42");
            assert_eq!(events[2], serde_json::json!({"type": "SYNCED"}));
            assert_eq!(events[3], serde_json::json!({"type": "RESYNC"}));
            assert_eq!(events[4]["type"], "ADDED");
            assert_eq!(events[4]["object"]["metadata"]["resourceVersion"], "43");
            assert_eq!(events[5], serde_json::json!({"type": "SYNCED"}));
            drop(events);

            let requests = requests.lock().expect("watch request log");
            assert_eq!(requests.len(), 12, "{requests:?}");
            let lists: Vec<_> = requests
                .iter()
                .filter(|uri| !is_watch_request(uri))
                .collect();
            assert_eq!(lists.len(), 6, "both windows must LIST every collection");
            for uri in lists {
                assert_eq!(watch_query_value(uri, "limit").as_deref(), Some("1000"));
            }
            let versions: Vec<_> = requests
                .iter()
                .filter(|uri| uri.path().ends_with("/aiperfjobs") && is_watch_request(uri))
                .filter_map(|uri| watch_query_value(uri, "resourceVersion"))
                .collect();
            assert_eq!(
                versions,
                ["42", "43"],
                "410 recovery must re-watch from the replacement LIST resourceVersion"
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn inventory_watch_cancellation_interrupts_reconnect_backoff() {
        let requests = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let serving = std::sync::Arc::clone(&requests);
        let service = tower::service_fn(move |request: http::Request<kube::client::Body>| {
            let requests = std::sync::Arc::clone(&serving);
            async move {
                requests
                    .lock()
                    .expect("watch request log")
                    .push(request.uri().path().to_owned());
                Ok::<_, std::convert::Infallible>(
                    http::Response::builder()
                        .status(http::StatusCode::OK)
                        .header("content-type", "application/json")
                        .body(kube::client::Body::from(
                            if is_watch_request(request.uri()) {
                                Vec::new()
                            } else {
                                inventory_list_body("1", Vec::new())
                            },
                        ))
                        .expect("build empty watch response"),
                )
            }
        });
        let client = kube::Client::new(service, "bench");
        let timeline = aiperf_core::clock::test_util::paused_clock::PausedClock::new();
        let cancel = async {
            aiperf_core::clock::test_util::paused_clock::PausedClock::sleep_for(
                std::time::Duration::from_secs(1),
            )
            .await;
            Ok::<(), std::io::Error>(())
        };
        let result = watch_resources_with_client_and_cancel(
            client,
            "bench".to_owned(),
            false,
            None,
            false,
            false,
            false,
            5,
            cancel,
            |_| Ok(()),
        )
        .await;
        assert!(result.is_ok(), "Ctrl+C must be a clean detach: {result:?}");
        assert_eq!(
            timeline.elapsed(),
            std::time::Duration::from_secs(1),
            "cancellation must interrupt the first backoff, not the next establishment"
        );
        assert_eq!(
            requests.lock().expect("watch request log").len(),
            6,
            "the initial LIST and watch must finish before cancellation interrupts the first two-second backoff"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn inventory_watch_cancellation_interrupts_each_stalled_reconnect() {
        for stalled_request in 1..=6 {
            let requests = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
            let serving = std::sync::Arc::clone(&requests);
            let service = tower::service_fn(move |request: http::Request<kube::client::Body>| {
                let requests = std::sync::Arc::clone(&serving);
                async move {
                    let request_count = {
                        let mut requests = requests.lock().expect("watch request log");
                        requests.push(request.uri().path().to_owned());
                        requests.len()
                    };
                    if request_count == stalled_request {
                        std::future::pending::<()>().await;
                        panic!("a stalled watch cannot produce a response");
                    }
                    Ok::<_, std::convert::Infallible>(
                        http::Response::builder()
                            .status(http::StatusCode::OK)
                            .header("content-type", "application/json")
                            .body(kube::client::Body::from(
                                if is_watch_request(request.uri()) {
                                    Vec::new()
                                } else {
                                    inventory_list_body("1", Vec::new())
                                },
                            ))
                            .expect("build empty watch response"),
                    )
                }
            });
            let client = kube::Client::new(service, "bench");
            let cancel = async {
                aiperf_core::clock::test_util::paused_clock::PausedClock::sleep_for(
                    std::time::Duration::from_secs(1),
                )
                .await;
                Ok::<(), std::io::Error>(())
            };
            let result = watch_resources_with_client_and_cancel(
                client,
                "bench".to_owned(),
                false,
                None,
                false,
                false,
                false,
                5,
                cancel,
                |_| Ok(()),
            )
            .await;
            assert!(
                result.is_ok(),
                "stalled request {stalled_request} must cancel cleanly: {result:?}"
            );
            let requests = requests.lock().expect("watch request log");
            assert_eq!(requests.len(), stalled_request, "{requests:?}");
            let suffix = ["/aiperfjobs", "/aiperfsweeps", "/jobsets"][(stalled_request - 1) % 3];
            assert!(requests.last().expect("stalled request").ends_with(suffix));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn inventory_watch_cancellation_interrupts_live_direct_projection() {
        use futures::StreamExt as _;

        let requests = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let serving = std::sync::Arc::clone(&requests);
        let service = tower::service_fn(move |request: http::Request<kube::client::Body>| {
            let requests = std::sync::Arc::clone(&serving);
            async move {
                let uri = request.uri().clone();
                requests
                    .lock()
                    .expect("watch request log")
                    .push(uri.path().to_owned());
                if uri.path().ends_with("/pods") {
                    std::future::pending::<()>().await;
                    panic!("a stalled direct Pod LIST cannot respond");
                }
                let watching = is_watch_request(&uri);
                let direct_watch = watching && uri.path().ends_with("/jobsets");
                let body = if direct_watch {
                    let object = serde_json::json!({
                        "apiVersion": "jobset.x-k8s.io/v1alpha2",
                        "kind": "JobSet",
                        "metadata": {
                            "name": "live-direct",
                            "namespace": "bench",
                            "uid": "direct-uid",
                            "resourceVersion": "1",
                            "labels": {"aiperf.nvidia.com/job-id": "live-direct"}
                        },
                        "status": {"conditions": []}
                    });
                    let mut encoded = serde_json::to_vec(&serde_json::json!({
                        "type": "ADDED",
                        "object": object
                    }))
                    .expect("encode direct watch event");
                    encoded.push(b'\n');
                    encoded
                } else if watching {
                    Vec::new()
                } else {
                    inventory_list_body("1", Vec::new())
                };
                let stream = if watching {
                    futures::stream::once(async move {
                        Ok::<_, std::convert::Infallible>(hyper::body::Frame::data(
                            bytes::Bytes::from(body),
                        ))
                    })
                    .chain(futures::stream::pending())
                    .boxed()
                } else {
                    futures::stream::once(async move {
                        Ok::<_, std::convert::Infallible>(hyper::body::Frame::data(
                            bytes::Bytes::from(body),
                        ))
                    })
                    .boxed()
                };
                Ok::<_, std::convert::Infallible>(
                    http::Response::builder()
                        .status(http::StatusCode::OK)
                        .header("content-type", "application/json")
                        .body(http_body_util::StreamBody::new(stream))
                        .expect("build inventory response"),
                )
            }
        });
        let client = kube::Client::new(service, "bench");
        let events = std::sync::Arc::new(std::sync::Mutex::new(Vec::<serde_json::Value>::new()));
        let recorded = std::sync::Arc::clone(&events);
        let cancel = async {
            aiperf_core::clock::test_util::paused_clock::PausedClock::sleep_for(
                std::time::Duration::from_secs(1),
            )
            .await;
            Ok::<(), std::io::Error>(())
        };
        let mut watch = Box::pin(watch_resources_with_client_and_cancel(
            client,
            "bench".to_owned(),
            false,
            None,
            false,
            false,
            false,
            5,
            cancel,
            move |event| {
                recorded.lock().expect("watch event log").push(event);
                Ok(())
            },
        ));
        let mut watchdog = Box::pin(
            aiperf_core::clock::test_util::paused_clock::PausedClock::sleep_for(
                std::time::Duration::from_secs(2),
            ),
        );
        tokio::select! {
            result = &mut watch => {
                assert!(result.is_ok(), "Ctrl+C must detach live projection: {result:?}");
            }
            _ = &mut watchdog => {
                panic!("live direct projection did not observe its pinned cancellation");
            }
        }
        assert_eq!(events.lock().expect("watch event log").len(), 2);
        let requests = requests.lock().expect("watch request log");
        assert_eq!(requests.len(), 7, "{requests:?}");
        assert!(requests.last().expect("stalled request").ends_with("/pods"));
    }

    /// Write a loopback kubeconfig for a test child and return it with the
    /// tempdir guard (the child reads the file while the parent waits).
    fn loopback_kubeconfig(addr: std::net::SocketAddr) -> (tempfile::TempDir, String) {
        let dir = tempfile::tempdir().expect("kubeconfig directory");
        let path = dir.path().join("kubeconfig.yaml");
        std::fs::write(
            &path,
            format!(
                "apiVersion: v1\nkind: Config\nclusters:\n- name: stub\n  cluster:\n    server: http://{addr}\ncontexts:\n- name: stub\n  context:\n    cluster: stub\n    user: stub\ncurrent-context: stub\nusers:\n- name: stub\n  user: {{}}\n"
            ),
        )
        .expect("write stub kubeconfig");
        let path = path.to_str().expect("utf8 kubeconfig path").to_owned();
        (dir, path)
    }

    /// The async status write must run inside an existing Tokio
    /// runtime without constructing a nested one (the sweep planner persist
    /// path calls it from within the planner's `block_on`). No ambient
    /// cluster authority: the child is scoped to a guaranteed-refused
    /// loopback address, so the write fails at connect with no panic — the
    /// property pinned is that no nested runtime is constructed, not the I/O outcome.
    #[test]
    fn replace_status_async_inside_a_runtime_fails_cleanly_without_ambient_cluster() {
        // The isolated child runs without any prior provider installation.
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        // A bound-then-dropped loopback port refuses deterministically.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind probe listener");
        let addr = listener.local_addr().expect("probe address");
        drop(listener);
        let (_guard, kubeconfig) = loopback_kubeconfig(addr);
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(
                    replace_status_async_inside_a_runtime_fails_cleanly_without_ambient_cluster
                )
            ),
            &[("KUBECONFIG", Some(kubeconfig.as_str()))],
        ) {
            return;
        }
        let runtime = tokio::runtime::Runtime::new().expect("test runtime");
        let result = runtime.block_on(async {
            replace_status_async(
                "AIPerfSweep",
                "sweep-status-probe",
                "default",
                "sweep-status-uid",
                "3",
                serde_json::json!({"phase": "Running"}),
            )
            .await
        });
        assert!(
            result.is_err(),
            "against a refused loopback API the write must fail cleanly, not panic: {result:?}"
        );
    }

    /// The async status write completes a real PATCH against a
    /// controlled loopback API from inside a running runtime — the positive
    /// half of the persistence seam. The production wrapper is exercised
    /// through `kube_roles`' wrapper-level pin; a sync rewire inside the
    /// wrapper still compiles, so that pin (not the type signature) is what
    /// guards the wiring.
    #[test]
    fn replace_status_async_inside_a_runtime_completes_against_loopback_api() {
        // The isolated child runs without any prior provider installation.
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind stub API");
        let addr = listener.local_addr().expect("stub API address");
        let calls = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let server_calls = std::sync::Arc::clone(&calls);
        std::thread::spawn(move || {
            while let Ok((mut stream, _)) = listener.accept() {
                use std::io::{Read as _, Write as _};
                let mut request = Vec::new();
                let mut chunk = [0_u8; 4096];
                let mut expected = None;
                while expected.is_none_or(|end| request.len() < end) {
                    let Ok(read) = stream.read(&mut chunk) else {
                        break;
                    };
                    if read == 0 {
                        break;
                    }
                    request.extend_from_slice(&chunk[..read]);
                    if expected.is_none()
                        && let Some(end) = request.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        let head = String::from_utf8_lossy(&request[..end]).to_ascii_lowercase();
                        let length = head
                            .lines()
                            .find_map(|line| line.strip_prefix("content-length:"))
                            .and_then(|line| line.trim().parse::<usize>().ok())
                            .unwrap_or(0);
                        expected = Some(end + 4 + length);
                    }
                }
                let text = String::from_utf8_lossy(&request).into_owned();
                let mut words = text.split(' ');
                let method = words.next().unwrap_or("").to_owned();
                let path = words
                    .next()
                    .unwrap_or("")
                    .split('?')
                    .next()
                    .unwrap_or("")
                    .to_owned();
                server_calls
                    .lock()
                    .expect("call log")
                    .push(format!("{method} {path}"));
                let body = r#"{"kind":"AIPerfSweep","apiVersion":"aiperf.nvidia.com/v1alpha1","metadata":{"name":"sweep-status-probe","namespace":"default","uid":"sweep-status-uid","resourceVersion":"3"},"status":{"phase":"Running"}}"#;
                let _ = write!(
                    stream,
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
        });
        let (_guard, kubeconfig) = loopback_kubeconfig(addr);
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(replace_status_async_inside_a_runtime_completes_against_loopback_api)
            ),
            &[("KUBECONFIG", Some(kubeconfig.as_str()))],
        ) {
            let calls = calls.lock().expect("call log");
            assert!(
                calls.iter().any(|call| call
                    == "PATCH /apis/aiperf.nvidia.com/v1alpha1/namespaces/default/aiperfsweeps/sweep-status-probe/status"),
                "the status PATCH must reach the loopback API: {calls:?}"
            );
            return;
        }
        let runtime = tokio::runtime::Runtime::new().expect("test runtime");
        let result = runtime.block_on(async {
            replace_status_async(
                "AIPerfSweep",
                "sweep-status-probe",
                "default",
                "sweep-status-uid",
                "3",
                serde_json::json!({"phase": "Running"}),
            )
            .await
        });
        assert!(
            result.is_ok(),
            "the loopback API answered 200: the write must succeed inside a runtime: {result:?}"
        );
    }

    /// Mechanism pin: the sync wrapper keeps its own-runtime
    /// behavior for sync callers, which panics if anyone re-wires it into an
    /// async context — proving the panic the async split exists to avoid.
    #[test]
    fn sync_replace_status_inside_a_runtime_panics() {
        let runtime = tokio::runtime::Runtime::new().expect("test runtime");
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            runtime.block_on(async {
                let _ = super::replace_status(
                    "AIPerfSweep",
                    "sweep-status-probe",
                    "default",
                    "sweep-status-uid",
                    "3",
                    serde_json::json!({}),
                );
            });
        }));
        assert!(
            panicked.is_err(),
            "the sync status write must not be callable inside a runtime"
        );
    }

    /// Serve one fixed replacement CR for a loopback apiserver, recording every
    /// request line. Used to prove a UID-fenced write refuses a same-named
    /// object whose UID differs from the one the caller observed.
    fn serve_fixed_cr(
        body: &'static str,
    ) -> (
        std::net::SocketAddr,
        std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    ) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind stub API");
        // The serving thread owns the listener for its whole accept loop; the
        // caller only needs the address to build the kubeconfig.
        let addr = listener.local_addr().expect("stub API address");
        let calls = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let server_calls = std::sync::Arc::clone(&calls);
        std::thread::spawn(move || {
            while let Ok((mut stream, _)) = listener.accept() {
                use std::io::{Read as _, Write as _};
                let mut request = Vec::new();
                let mut chunk = [0_u8; 4096];
                let mut expected = None;
                while expected.is_none_or(|end| request.len() < end) {
                    let Ok(read) = stream.read(&mut chunk) else {
                        break;
                    };
                    if read == 0 {
                        break;
                    }
                    request.extend_from_slice(&chunk[..read]);
                    if expected.is_none()
                        && let Some(end) = request.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        let head = String::from_utf8_lossy(&request[..end]).to_ascii_lowercase();
                        let length = head
                            .lines()
                            .find_map(|line| line.strip_prefix("content-length:"))
                            .and_then(|line| line.trim().parse::<usize>().ok())
                            .unwrap_or(0);
                        expected = Some(end + 4 + length);
                    }
                }
                let text = String::from_utf8_lossy(&request).into_owned();
                let mut words = text.split(' ');
                let method = words.next().unwrap_or("").to_owned();
                let path = words
                    .next()
                    .unwrap_or("")
                    .split('?')
                    .next()
                    .unwrap_or("")
                    .to_owned();
                server_calls
                    .lock()
                    .expect("call log")
                    .push(format!("{method} {path}"));
                let _ = write!(
                    stream,
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
        });
        (addr, calls)
    }

    /// The stored object is a replacement incarnation: same name, different UID.
    const REPLACEMENT_CR: &str = r#"{"kind":"AIPerfJob","apiVersion":"aiperf.nvidia.com/v1alpha1","metadata":{"name":"probe","namespace":"default","uid":"replacement-uid","resourceVersion":"9"},"status":{"phase":"Running"}}"#;

    /// A cancel for an incarnation the caller observed must never patch a
    /// same-named replacement: the UID mismatch fails before any write.
    #[test]
    fn cancel_refuses_to_patch_a_replaced_incarnation() {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let (addr, calls) = serve_fixed_cr(REPLACEMENT_CR);
        let (_guard, kubeconfig) = loopback_kubeconfig(addr);
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(cancel_refuses_to_patch_a_replaced_incarnation)
            ),
            &[("KUBECONFIG", Some(kubeconfig.as_str()))],
        ) {
            let calls = calls.lock().expect("call log");
            assert!(
                calls.iter().any(|call| call.starts_with("GET ")),
                "the object must be read before deciding to patch: {calls:?}"
            );
            assert!(
                !calls.iter().any(|call| call.starts_with("PATCH ")),
                "a replacement incarnation must not be cancelled: {calls:?}"
            );
            return;
        }
        let result = super::cancel("AIPerfJob", "probe", Some("default"), "observed-uid");
        assert!(
            result.is_err(),
            "a UID mismatch must fail rather than cancel the replacement: {result:?}"
        );
    }

    /// The replacement incarnation is already terminal.
    const TERMINAL_REPLACEMENT_CR: &str = r#"{"kind":"AIPerfJob","apiVersion":"aiperf.nvidia.com/v1alpha1","metadata":{"name":"probe","namespace":"default","uid":"replacement-uid","resourceVersion":"9"},"status":{"phase":"Completed"}}"#;

    /// A terminal replacement must be reported as replaced, never returned as if
    /// it were the caller's own finished object (cleanup would then delete it).
    #[test]
    fn cancel_reports_a_terminal_replacement_as_replaced() {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let (addr, calls) = serve_fixed_cr(TERMINAL_REPLACEMENT_CR);
        let (_guard, kubeconfig) = loopback_kubeconfig(addr);
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(cancel_reports_a_terminal_replacement_as_replaced)
            ),
            &[("KUBECONFIG", Some(kubeconfig.as_str()))],
        ) {
            let calls = calls.lock().expect("call log");
            assert!(
                !calls.iter().any(|call| call.starts_with("PATCH ")),
                "a terminal replacement must not be patched: {calls:?}"
            );
            return;
        }
        let error = super::cancel("AIPerfJob", "probe", Some("default"), "observed-uid")
            .expect_err("a terminal replacement is not the observed incarnation");
        let message = format!("{error:#}");
        assert!(
            message.contains("observed-uid") && message.contains("replacement-uid"),
            "{message}"
        );
    }

    /// A status computed from one sweep incarnation must not land on a
    /// same-named replacement: persistence fails and no PATCH is sent.
    #[test]
    fn replace_status_refuses_a_replaced_incarnation() {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let (addr, calls) = serve_fixed_cr(REPLACEMENT_CR);
        let (_guard, kubeconfig) = loopback_kubeconfig(addr);
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(replace_status_refuses_a_replaced_incarnation)
            ),
            &[("KUBECONFIG", Some(kubeconfig.as_str()))],
        ) {
            let calls = calls.lock().expect("call log");
            assert!(
                calls.iter().any(|call| call.starts_with("GET ")),
                "the object must be read before deciding to write: {calls:?}"
            );
            assert!(
                !calls.iter().any(|call| call.starts_with("PATCH ")),
                "a replacement incarnation must not receive the status: {calls:?}"
            );
            return;
        }
        let runtime = tokio::runtime::Runtime::new().expect("test runtime");
        let result = runtime.block_on(async {
            replace_status_async(
                "AIPerfJob",
                "probe",
                "default",
                "observed-uid",
                "3",
                serde_json::json!({"phase": "Running"}),
            )
            .await
        });
        assert!(
            result.is_err(),
            "a replaced incarnation must not claim persistence: {result:?}"
        );
    }

    /// The terminal sweep status replaces a stale `currentChildRef`
    /// with an explicit JSON `null`. The terminal write is
    /// [`publish_sweep_aggregate_status`], which sends a JSON Patch of `add`
    /// operations (not a merge patch); an omitted pointer would leave the last
    /// running child in place. This pins the wire body the real writer emits.
    #[test]
    fn publish_sweep_aggregate_status_sends_an_explicit_null_current_child_ref() {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind stub API");
        let addr = listener.local_addr().expect("stub API address");
        let bodies = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let server_bodies = std::sync::Arc::clone(&bodies);
        std::thread::spawn(move || {
            while let Ok((mut stream, _)) = listener.accept() {
                use std::io::{Read as _, Write as _};
                let mut request = Vec::new();
                let mut chunk = [0_u8; 4096];
                let mut expected = None;
                while expected.is_none_or(|end| request.len() < end) {
                    let Ok(read) = stream.read(&mut chunk) else {
                        break;
                    };
                    if read == 0 {
                        break;
                    }
                    request.extend_from_slice(&chunk[..read]);
                    if expected.is_none()
                        && let Some(end) = request.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        let head = String::from_utf8_lossy(&request[..end]).to_ascii_lowercase();
                        let length = head
                            .lines()
                            .find_map(|line| line.strip_prefix("content-length:"))
                            .and_then(|line| line.trim().parse::<usize>().ok())
                            .unwrap_or(0);
                        expected = Some(end + 4 + length);
                    }
                }
                let text = String::from_utf8_lossy(&request).into_owned();
                server_bodies.lock().expect("body log").push(text.clone());
                // The fenced writer reads the CR first, then patches status.
                let mut body:serde_json::Value = serde_json::from_str(r#"{"kind":"AIPerfSweep","apiVersion":"aiperf.nvidia.com/v1alpha1","metadata":{"name":"sweep-patch-probe","namespace":"default","uid":"sweep-uid","resourceVersion":"7"},"status":{}}"#).unwrap();
                if text.starts_with("PATCH ") {
                    let offset = request
                        .windows(4)
                        .position(|bytes| bytes == b"\r\n\r\n")
                        .unwrap()
                        + 4;
                    let ops: json_patch::Patch =
                        serde_json::from_slice(&request[offset..]).unwrap();
                    json_patch::patch(&mut body, &ops)
                        .expect("the fixture applies actual JSON Patch semantics");
                    body["metadata"]["resourceVersion"] = serde_json::json!("8");
                }
                let body = body.to_string();
                let _ = write!(
                    stream,
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
        });
        let (_guard, kubeconfig) = loopback_kubeconfig(addr);
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(publish_sweep_aggregate_status_sends_an_explicit_null_current_child_ref)
            ),
            &[("KUBECONFIG", Some(kubeconfig.as_str()))],
        ) {
            let bodies = bodies.lock().expect("body log");
            let patch = bodies
                .iter()
                .find(|body| body.starts_with("PATCH "))
                .expect("the status PATCH must reach the loopback API");
            assert!(
                patch.contains(r#""op":"add","path":"/status/currentChildRef","value":null"#),
                "the terminal JSON patch must add an explicit null pointer: {patch}"
            );
            return;
        }
        publish_sweep_aggregate_status(
            "sweep-patch-probe",
            "default",
            "sweep-uid",
            "7",
            serde_json::json!({"phase": "Succeeded", "currentChildRef": null}),
        )
        .expect("the loopback API answered 200");
    }

    #[test]
    fn healthy_pod_classifications_match_the_producer_labels() {
        // The exclusion predicate must accept exactly the healthy
        // labels the producer emits (lowercase taxonomy, not phase casing).
        use k8s_openapi::api::core::v1::{PodCondition, PodStatus};
        let pod_with_phase = |phase: &str| Pod {
            status: Some(PodStatus {
                phase: Some(phase.to_owned()),
                conditions: Some(vec![PodCondition {
                    type_: "Ready".to_owned(),
                    status: "True".to_owned(),
                    ..Default::default()
                }]),
                ..Default::default()
            }),
            ..Default::default()
        };
        for phase in ["Running", "Succeeded"] {
            let classification = super::pod_failure_classification(&pod_with_phase(phase));
            assert!(
                super::is_healthy_pod_classification(&classification),
                "healthy phase {phase} classified {classification:?} must be excluded"
            );
        }
        for phase in ["Failed", "Pending"] {
            let classification = super::pod_failure_classification(&pod_with_phase(phase));
            assert!(
                !super::is_healthy_pod_classification(&classification),
                "phase {phase} classified {classification:?} must stay counted"
            );
        }
        for label in [
            "failed",
            "oom_killed",
            "restart_loop",
            "probe_unhealthy",
            "unknown",
            "readiness_unknown",
        ] {
            assert!(!super::is_healthy_pod_classification(label));
        }
        assert!(super::is_pod_indeterminate_classification("unknown"));
        assert!(super::is_pod_indeterminate_classification(
            "readiness_unknown"
        ));
        assert!(!super::is_pod_indeterminate_classification(
            "probe_unhealthy"
        ));
    }

    #[test]
    fn running_pods_require_explicit_true_readiness() {
        use k8s_openapi::api::core::v1::{PodCondition, PodStatus};
        let running_pod = |conditions: Option<Vec<PodCondition>>| Pod {
            status: Some(PodStatus {
                phase: Some("Running".to_owned()),
                conditions,
                ..Default::default()
            }),
            ..Default::default()
        };
        let ready = |status: &str| PodCondition {
            type_: "Ready".to_owned(),
            status: status.to_owned(),
            ..Default::default()
        };

        assert_eq!(
            super::pod_failure_classification(&running_pod(Some(vec![ready("True")]))),
            "running"
        );
        for conditions in [
            None,
            Some(Vec::new()),
            Some(vec![ready("Unknown")]),
            Some(vec![PodCondition {
                type_: "PodScheduled".to_owned(),
                status: "True".to_owned(),
                ..Default::default()
            }]),
        ] {
            let classification = super::pod_failure_classification(&running_pod(conditions));
            assert_eq!(classification, "readiness_unknown");
            assert!(!super::is_healthy_pod_classification(&classification));
            assert!(super::is_pod_indeterminate_classification(&classification));
        }
        assert_eq!(
            super::pod_failure_classification(&running_pod(Some(vec![ready("False")]))),
            "probe_unhealthy"
        );
    }

    #[test]
    fn terminal_phases_outrank_readiness_without_hiding_container_failures() {
        use k8s_openapi::api::core::v1::{
            ContainerState, ContainerStateTerminated, ContainerStatus, PodCondition, PodStatus,
        };
        let pod = |phase: &str, terminated: Option<ContainerStateTerminated>| Pod {
            status: Some(PodStatus {
                phase: Some(phase.to_owned()),
                conditions: Some(vec![PodCondition {
                    type_: "Ready".to_owned(),
                    status: "False".to_owned(),
                    ..Default::default()
                }]),
                container_statuses: terminated.map(|terminated| {
                    vec![ContainerStatus {
                        state: Some(ContainerState {
                            terminated: Some(terminated),
                            ..Default::default()
                        }),
                        ..Default::default()
                    }]
                }),
                ..Default::default()
            }),
            ..Default::default()
        };

        let succeeded = super::pod_failure_classification(&pod("Succeeded", None));
        assert_eq!(succeeded, "succeeded");
        assert!(super::is_healthy_pod_classification(&succeeded));
        assert!(!super::is_pod_indeterminate_classification(&succeeded));

        let failed = super::pod_failure_classification(&pod("Failed", None));
        assert_eq!(failed, "failed");
        assert!(!super::is_healthy_pod_classification(&failed));
        assert!(!super::is_pod_indeterminate_classification(&failed));

        let mut restart_loop = pod("Failed", None);
        restart_loop
            .status
            .as_mut()
            .expect("terminal pod status")
            .container_statuses = Some(vec![ContainerStatus {
            restart_count: 3,
            ..Default::default()
        }]);
        assert_eq!(
            super::pod_failure_classification(&restart_loop),
            "restart_loop"
        );

        for (reason, exit_code, expected) in [
            (Some("OOMKilled"), 137, "oom_killed"),
            (Some("Error"), 23, "exit_nonzero"),
        ] {
            let pod = pod(
                "Failed",
                Some(ContainerStateTerminated {
                    exit_code,
                    reason: reason.map(str::to_owned),
                    ..Default::default()
                }),
            );
            assert_eq!(super::pod_failure_classification(&pod), expected);
        }
    }

    #[test]
    fn node_pressure_distinguishes_true_false_and_unknown() {
        use k8s_openapi::api::core::v1::{Node, NodeCondition, NodeStatus};
        let node_with_pressures = |pressures: &[(&str, &str)]| Node {
            status: Some(NodeStatus {
                conditions: Some(
                    pressures
                        .iter()
                        .map(|(type_, status)| NodeCondition {
                            type_: (*type_).to_owned(),
                            status: (*status).to_owned(),
                            ..Default::default()
                        })
                        .collect(),
                ),
                ..Default::default()
            }),
            ..Default::default()
        };
        let all_false = node_with_pressures(&[
            ("MemoryPressure", "False"),
            ("DiskPressure", "False"),
            ("PIDPressure", "False"),
        ]);
        assert_eq!(super::node_pressure_classification(&all_false), "none");

        let pressured =
            node_with_pressures(&[("MemoryPressure", "Unknown"), ("DiskPressure", "True")]);
        assert_eq!(
            super::node_pressure_classification(&pressured),
            "DiskPressure",
            "a concrete pressure must win over missing and Unknown peers"
        );

        let unknown = node_with_pressures(&[
            ("MemoryPressure", "False"),
            ("DiskPressure", "Unknown"),
            ("PIDPressure", "False"),
        ]);
        assert_eq!(super::node_pressure_classification(&unknown), "unknown");
        assert_eq!(
            super::node_pressure_classification(&node_with_pressures(&[])),
            "unknown"
        );
        assert_eq!(
            super::node_pressure_classification(&Node::default()),
            "unknown"
        );
    }

    #[test]
    fn failure_predicate_excludes_only_healthy_and_unknown_labels() {
        for label in ["running", "succeeded", "unknown", "readiness_unknown"] {
            assert!(!super::is_pod_failure_classification(label), "{label}");
        }
        for label in [
            "failed",
            "oom_killed",
            "exit_nonzero",
            "image_pull",
            "restart_loop",
            "probe_unhealthy",
            "scheduling_pending",
            // Unfamiliar and phase-cased strings are not taxonomy labels and
            // stay counted so drift fails loudly.
            "Running",
            "Succeeded",
            "Unknown",
            "something_new",
        ] {
            assert!(super::is_pod_failure_classification(label), "{label}");
        }
    }

    /// Serve the four list endpoints `kube debug` reads from fixed JSON, so the
    /// classification values that reach the snapshot are observed through the
    /// real list/serialize path instead of a hand-built input.
    fn debug_list_client(
        pods: Vec<serde_json::Value>,
        nodes: Vec<serde_json::Value>,
    ) -> kube::Client {
        let service = tower::service_fn(move |request: http::Request<kube::client::Body>| {
            let pods = pods.clone();
            let nodes = nodes.clone();
            async move {
                let path = request.uri().path().to_owned();
                let list = |kind: &str, items: Vec<serde_json::Value>| {
                    serde_json::json!({
                        "apiVersion": "v1",
                        "kind": kind,
                        "metadata": {},
                        "items": items
                    })
                };
                let (status, body) = match path.rsplit('/').next() {
                    Some("pods") => (http::StatusCode::OK, list("PodList", pods)),
                    Some("nodes") => (http::StatusCode::OK, list("NodeList", nodes)),
                    Some("events") => (http::StatusCode::OK, list("EventList", Vec::new())),
                    Some("jobsets") => (http::StatusCode::OK, list("JobSetList", Vec::new())),
                    _ => (
                        http::StatusCode::NOT_FOUND,
                        serde_json::json!({
                            "kind": "Status",
                            "apiVersion": "v1",
                            "status": "Failure",
                            "message": format!("unexpected path {path}"),
                            "code": 404,
                            "reason": "NotFound"
                        }),
                    ),
                };
                Ok::<_, std::convert::Infallible>(
                    http::Response::builder()
                        .status(status)
                        .header("content-type", "application/json")
                        .body(kube::client::Body::from(
                            serde_json::to_vec(&body).expect("encode debug list response"),
                        ))
                        .expect("build debug list response"),
                )
            }
        });
        kube::Client::new(service, "bench")
    }

    #[tokio::test]
    async fn debug_snapshot_emits_unknown_readiness_and_node_pressure_labels() {
        let pod = |name: &str, status: serde_json::Value| {
            let mut value = serde_json::json!({
                "metadata": {"name": name, "namespace": "bench"}
            });
            if !status.is_null() {
                value["status"] = status;
            }
            value
        };
        let running = |ready: Option<&str>| {
            let mut status = serde_json::json!({"phase": "Running"});
            if let Some(ready) = ready {
                status["conditions"] = serde_json::json!([{"type": "Ready", "status": ready}]);
            }
            status
        };
        let node = |name: &str, pressures: &[(&str, &str)]| {
            serde_json::json!({
                "metadata": {"name": name},
                "status": {"conditions": pressures
                    .iter()
                    .map(|(kind, status)| serde_json::json!({"type": kind, "status": status}))
                    .collect::<Vec<_>>()}
            })
        };
        let client = debug_list_client(
            vec![
                pod("ready-0", running(Some("True"))),
                pod("unknown-0", running(Some("Unknown"))),
                pod("bare-0", running(None)),
                pod("probe-0", running(Some("False"))),
                pod("no-status-0", serde_json::Value::Null),
            ],
            vec![
                node(
                    "calm-node",
                    &[
                        ("MemoryPressure", "False"),
                        ("DiskPressure", "False"),
                        ("PIDPressure", "False"),
                    ],
                ),
                node(
                    "unknown-node",
                    &[
                        ("MemoryPressure", "False"),
                        ("DiskPressure", "Unknown"),
                        ("PIDPressure", "False"),
                    ],
                ),
                node(
                    "pressured-node",
                    &[("MemoryPressure", "Unknown"), ("DiskPressure", "True")],
                ),
                node("empty-node", &[]),
            ],
        );

        let snapshot = super::collect_debug_snapshot(client, "bench".to_owned(), false, None)
            .await
            .expect("fake API snapshot");

        let labels = |key: &str, label: &str| -> Vec<(String, String)> {
            snapshot[key]
                .as_array()
                .unwrap_or_else(|| panic!("{key} must be an array: {snapshot}"))
                .iter()
                .map(|item| {
                    (
                        item["metadata"]["name"].as_str().unwrap_or("").to_owned(),
                        item[label].as_str().unwrap_or("").to_owned(),
                    )
                })
                .collect()
        };
        let pair = |name: &str, label: &str| (name.to_owned(), label.to_owned());
        assert_eq!(snapshot["namespace"], "bench");
        assert_eq!(
            labels("pods", "failure_classification"),
            vec![
                pair("ready-0", "running"),
                pair("unknown-0", "readiness_unknown"),
                pair("bare-0", "readiness_unknown"),
                pair("probe-0", "probe_unhealthy"),
                pair("no-status-0", "unknown"),
            ]
        );
        assert_eq!(
            labels("nodes", "pressure_classification"),
            vec![
                pair("calm-node", "none"),
                pair("unknown-node", "unknown"),
                pair("pressured-node", "DiskPressure"),
                pair("empty-node", "unknown"),
            ]
        );
        let failures = labels("pods", "failure_classification")
            .into_iter()
            .filter(|(_, label)| super::is_pod_failure_classification(label))
            .collect::<Vec<_>>();
        assert_eq!(
            failures,
            vec![pair("probe-0", "probe_unhealthy")],
            "only the genuine failure may be counted"
        );
    }

    #[test]
    fn inline_precontact_budget_charges_normalized_defaults_and_actual_wire_shape() {
        use aiperf_core::kubernetes_contracts::inline_records::{
            InlineRecords, InlineRecordsOwner, InlineRecordsPhase, MAX_INLINE_RECORDS_CR_BYTES,
            validate_outgoing_cr,
        };
        let carrier = InlineRecords::new(
            InlineRecordsOwner::Dataset,
            InlineRecordsPhase::Authored,
            "[]",
        )
        .unwrap();
        let mut document = serde_json::json!({"apiVersion":"aiperf.nvidia.com/v1alpha1", "kind":"AIPerfJob", "metadata":{"name":"budget", "namespace":"bench", "annotations":{"padding":""}}, "spec":{"schemaVersion":"2.0", "benchmark":{"dataset":{"type":"file"}}, "inlineRecords":carrier}});
        let original = serde_json::to_vec(&document).unwrap().len();
        let normalized = super::validate_inline_custom_resource(&document).unwrap();
        assert!(
            serde_json::to_vec(&normalized).unwrap().len() > original,
            "fixture exposes local normalization overhead"
        );
        document["metadata"]["annotations"]["padding"] =
            serde_json::json!("x".repeat(MAX_INLINE_RECORDS_CR_BYTES - original));
        validate_outgoing_cr(&document).unwrap();
        let error = super::validate_inline_custom_resource(&document).unwrap_err();
        assert!(error.to_string().contains("carriage budget"));
    }

    #[test]
    fn strict_carrier_create_request_preserves_post_and_closes_error_details() {
        let object: DynamicObject = serde_json::from_value(serde_json::json!({
            "apiVersion":"aiperf.nvidia.com/v1alpha1", "kind":"AIPerfJob", "metadata":{"name":"j"},
            "spec":{"inlineRecords":{"json":"request-records-canary", "digest":"sha256:request-digest-canary"}},
        })).unwrap();
        for dry_run in [false, true] {
            let request = super::strict_carrier_create_request(
                "/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench/aiperfjobs",
                &object,
                dry_run,
            )
            .unwrap();
            assert_eq!(request.method(), http::Method::POST);
            assert_eq!(
                request.headers()[http::header::CONTENT_TYPE],
                "application/json"
            );
            assert_eq!(
                request.uri().query().unwrap(),
                if dry_run {
                    "dryRun=All&fieldValidation=Strict"
                } else {
                    "fieldValidation=Strict"
                }
            );
            assert_eq!(
                serde_json::from_slice::<serde_json::Value>(request.body()).unwrap(),
                serde_json::to_value(&object).unwrap()
            );
        }
        let response = serde_json::from_value(serde_json::json!({"status":"Failure", "message":"request-records-canary sha256:request-digest-canary", "reason":"Invalid", "code":422})).unwrap();
        let error = kube::Error::Api(response);
        let closed = super::carrier_api_context(error, true, "dry-run");
        let message = format!("{closed:#}");
        assert!(message.contains("HTTP 422"));
        assert!(!message.contains("request-records-canary"));
        assert!(!message.contains("request-digest-canary"));
    }

    #[tokio::test]
    async fn carrier_response_decode_is_bounded_and_never_formats_server_bodies() {
        let canaries = "response-records-canary sha256:response-digest-canary";
        for (code, body, expected_code) in [
            (422, canaries.as_bytes().to_vec(), Some(422)),
            (409, canaries.as_bytes().to_vec(), Some(409)),
            (200, canaries.as_bytes().to_vec(), None),
            (200, vec![b'x'; 4 * 1024 * 1024 + 1], None),
        ] {
            let service = tower::service_fn(move |_request: http::Request<kube::client::Body>| {
                let body = body.clone();
                async move {
                    Ok::<_, std::convert::Infallible>(
                        http::Response::builder()
                            .status(code)
                            .body(kube::client::Body::from(body))
                            .unwrap(),
                    )
                }
            });
            let client = kube::Client::new(service, "bench");
            let request = http::Request::get("/test").body(Vec::new()).unwrap();
            let error = super::send_carrier_request::<serde_json::Value>(
                &client,
                request,
                std::time::Duration::from_secs(1),
            )
            .await
            .unwrap_err();
            match (&error, expected_code) {
                (kube::Error::Api(status), Some(code)) => assert_eq!(status.code, code),
                (kube::Error::BuildRequest(_), None) => {}
                _ => panic!("wrong safe error class"),
            }
            let text = format!("{error:?} {error}");
            assert!(!text.contains("response-records-canary"));
            assert!(!text.contains("response-digest-canary"));
        }
        let body =
            serde_json::to_vec(&serde_json::json!({"metadataPadding":"x".repeat(1_048_576)}))
                .unwrap();
        let service = tower::service_fn(move |_request: http::Request<kube::client::Body>| {
            let body = body.clone();
            async move {
                Ok::<_, std::convert::Infallible>(http::Response::new(kube::client::Body::from(
                    body,
                )))
            }
        });
        let client = kube::Client::new(service, "bench");
        let value = super::send_carrier_request::<serde_json::Value>(
            &client,
            http::Request::get("/test").body(Vec::new()).unwrap(),
            std::time::Duration::from_secs(1),
        )
        .await
        .unwrap();
        assert_eq!(value["metadataPadding"].as_str().unwrap().len(), 1_048_576);
    }

    #[tokio::test]
    async fn carrier_send_and_read_share_one_deadline() {
        let service = tower::service_fn(|_request: http::Request<kube::client::Body>| async {
            std::future::pending::<
                Result<http::Response<kube::client::Body>, std::convert::Infallible>,
            >()
            .await
        });
        let client = kube::Client::new(service, "bench");
        let error = super::send_carrier_request::<serde_json::Value>(
            &client,
            http::Request::get("/test").body(Vec::new()).unwrap(),
            std::time::Duration::from_millis(10),
        )
        .await
        .unwrap_err();
        assert!(matches!(error, kube::Error::BuildRequest(_)));
    }

    #[tokio::test]
    async fn carrier_response_body_stall_uses_the_send_read_deadline() {
        let service = tower::service_fn(|_request: http::Request<kube::client::Body>| async {
            let frames = futures::stream::pending::<
                Result<hyper::body::Frame<bytes::Bytes>, std::convert::Infallible>,
            >();
            Ok::<_, std::convert::Infallible>(http::Response::new(http_body_util::StreamBody::new(
                frames,
            )))
        });
        let client = kube::Client::new(service, "bench");
        let error = super::send_carrier_request::<serde_json::Value>(
            &client,
            http::Request::get("/test").body(Vec::new()).unwrap(),
            std::time::Duration::from_millis(10),
        )
        .await
        .unwrap_err();
        assert!(matches!(error, kube::Error::BuildRequest(_)));
    }

    #[tokio::test]
    async fn kubernetes_client_errors_drop_proxy_credentials_from_every_format() {
        let mut config = kube::Config::new("http://127.0.0.1:1".parse().expect("cluster URL"));
        config.proxy_url = Some(
            "ftp://proxy-user-canary:proxy-password-canary@127.0.0.1:1/?token=proxy-query-canary"
                .parse()
                .expect("unsupported proxy URI"),
        );
        let error = super::create_kubernetes_client(config)
            .err()
            .expect("unsupported proxy protocol must fail closed");
        for diagnostic in [
            error.to_string(),
            format!("{error:#}"),
            format!("{error:?}"),
        ] {
            assert!(diagnostic.contains("create Kubernetes API client"));
            assert!(diagnostic.contains("ftp://"));
            for canary in [
                "proxy-user-canary",
                "proxy-password-canary",
                "proxy-query-canary",
            ] {
                assert!(
                    !diagnostic.contains(canary),
                    "proxy credential escaped redaction"
                );
            }
        }
    }

    #[test]
    fn operator_view_endpoint_chain_reads_the_canonical_urls_key() {
        // The CRD prunes the singular `endpoint.url` on admission;
        // live CRs carry `endpoint.urls`. The operator-view chain must read
        // the canonical key or `kube preflight` probes nothing.
        let make = |endpoint: serde_json::Value| DynamicObject {
            types: None,
            metadata: ObjectMeta::default(),
            data: serde_json::json!({"spec": {"benchmark": {"endpoint": endpoint}}}),
        };
        let jobs = [make(
            serde_json::json!({"urls": ["http://a:1", "http://b:2"]}),
        )];
        let sweeps = [make(serde_json::json!({"urls": ["http://c:3"]}))];
        assert_eq!(
            collect_cr_endpoint_urls(jobs.iter().chain(sweeps.iter())),
            vec![
                "http://a:1".to_owned(),
                "http://b:2".to_owned(),
                "http://c:3".to_owned()
            ]
        );
    }

    #[test]
    fn controller_selection_requires_one_named_pod() {
        let pod = Pod {
            metadata: ObjectMeta {
                name: Some("native-controller-0".to_owned()),
                ..ObjectMeta::default()
            },
            ..Pod::default()
        };
        assert_eq!(
            controller_pod_name(vec![pod]).expect("one controller pod"),
            "native-controller-0"
        );
        assert!(controller_pod_name(Vec::new()).is_err());
    }

    #[test]
    fn preflight_quantity_and_request_fit_are_numeric() {
        assert_eq!(quantity_value("500m"), Some(0.5));
        assert_eq!(quantity_value("2Gi"), Some(2.0 * 1024.0 * 1024.0 * 1024.0));
        let mut request = BTreeMap::new();
        request.insert("cpu".to_owned(), 1500.0);
        let mut allocatable = BTreeMap::new();
        allocatable.insert("cpu".to_owned(), 1000.0);
        assert!(!requests_fit_node(&request, &allocatable));
        allocatable.insert("cpu".to_owned(), 2000.0);
        assert!(requests_fit_node(&request, &allocatable));
    }

    #[test]
    fn preflight_accepts_single_component_library_references() {
        // Docker/OCI grammar: a single-component reference is a docker.io
        // library image, never a registry (pinned oracle: the first part is a
        // registry only when a second part exists), so the gate must accept
        // the forms the oracle's CLI accepts, including `aiperf:latest`.
        assert!(image_reference_valid("aiperf:latest"));
        assert!(image_reference_valid("ubuntu:22.04"));
        assert!(image_reference_valid("library/aiperf:latest"));
        assert!(image_reference_valid("localhost:5000/aiperf:latest"));
        // The pinned unpinned-rejection policy still stands: implicit
        // `:latest` (no tag and no digest) is rejected.
        assert!(!image_reference_valid("aiperf"));
    }

    #[test]
    fn preflight_rejects_unpinned_or_malformed_images() {
        assert!(image_reference_valid("registry.example/aiperf:1.2.3"));
        assert!(image_reference_valid(
            "registry.example/aiperf@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        ));
        assert!(!image_reference_valid("registry.example/aiperf"));
        assert!(!image_reference_valid(
            "registry.example/aiperf:latest with-space"
        ));
        assert!(!image_reference_valid(":tag"));
        assert!(!image_reference_valid("/a:tag"));
        assert!(!image_reference_valid(
            "@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        ));
        assert!(!image_reference_valid("Registry.example/aiperf:1.0"));
        assert!(!image_reference_valid("registry.example/aiperf::1"));
        assert!(!image_reference_valid("registry.example/aiperf:bad+tag"));
        assert!(!image_reference_valid("registry..example/aiperf:1.0"));
        assert!(!image_reference_valid("-registry.example/aiperf:1.0"));
        assert!(!image_reference_valid("registry.example-/aiperf:1.0"));
        assert!(image_reference_valid("reg-istry.example/aiperf:1.0"));
        assert!(image_reference_valid("registry.example:5000/aiperf:1.0"));
    }

    #[test]
    fn endpoint_binding_requires_selected_service_port_and_ready_endpoints() {
        let service = Service {
            metadata: ObjectMeta {
                name: Some("inference".to_owned()),
                namespace: Some("bench".to_owned()),
                ..ObjectMeta::default()
            },
            spec: Some(ServiceSpec {
                ports: Some(vec![ServicePort {
                    port: 8080,
                    ..ServicePort::default()
                }]),
                ..ServiceSpec::default()
            }),
            ..Service::default()
        };
        let endpoints = Endpoints {
            metadata: ObjectMeta {
                name: Some("inference".to_owned()),
                namespace: Some("bench".to_owned()),
                ..ObjectMeta::default()
            },
            subsets: Some(vec![k8s_openapi::api::core::v1::EndpointSubset {
                addresses: Some(vec![k8s_openapi::api::core::v1::EndpointAddress {
                    ip: "10.0.0.1".to_owned(),
                    ..Default::default()
                }]),
                ports: Some(vec![k8s_openapi::api::core::v1::EndpointPort {
                    port: 8080,
                    ..Default::default()
                }]),
                ..Default::default()
            }]),
        };
        assert!(endpoint_matches_service(
            "http://inference.bench.svc:8080/v1",
            "bench",
            &service,
            &endpoints
        ));
        assert!(!endpoint_matches_service(
            "http://inference.other.svc:8080/v1",
            "bench",
            &service,
            &endpoints
        ));
        assert!(!endpoint_matches_service(
            "http://inference.bench.svc:9090/v1",
            "bench",
            &service,
            &endpoints
        ));
    }

    #[test]
    fn direct_projection_rejects_malformed_quantity_and_replica_zero() {
        let mut documents = vec![serde_json::json!({
            "kind": "JobSet",
            "spec": {"replicatedJobs": [{
                "replicas": 2,
                "template": {"spec": {"template": {"spec": {"containers": [{
                    "image": "registry.example/aiperf:1.0",
                    "resources": {"requests": {"cpu": "-1"}}
                }]}}}}
            }]}
        })];
        assert!(validate_direct_documents(&documents).is_err());
        documents[0]["spec"]["replicatedJobs"][0]["replicas"] = serde_json::json!(0);
        documents[0]["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]["spec"]["containers"]
            [0]["resources"]["requests"]["cpu"] = serde_json::json!("1");
        assert!(validate_direct_documents(&documents).is_err());
    }

    #[test]
    fn direct_projection_accepts_normal_pinned_jobset() {
        let documents = vec![serde_json::json!({
            "kind": "JobSet",
            "spec": {"replicatedJobs": [{
                "replicas": 1,
                "template": {"spec": {"template": {"spec": {"containers": [{
                    "image": "registry.example:5000/aiperf/runner:1.0.0"
                }]}}}}
            }]}
        })];
        assert!(validate_direct_documents(&documents).is_ok());
    }

    #[test]
    fn attach_reconnects_only_until_a_terminal_controller_state() {
        assert_eq!(attach_backoff(1), std::time::Duration::from_secs(1));
        assert_eq!(attach_backoff(2), std::time::Duration::from_secs(2));
        assert_eq!(attach_backoff(10), std::time::Duration::from_secs(30));
        assert!(!terminal_progress_frame(
            r#"{"message_type":"system_state","state":"running"}"#
        ));
        assert!(terminal_progress_frame(
            r#"{"message_type":"system_state","state":"completed"}"#
        ));
        assert!(terminal_progress_frame(
            r#"{"message_type":"system_state","state":"cancelled"}"#
        ));
    }

    #[test]
    fn missing_target_classification_does_not_swallow_transport_errors() {
        let selection = PodLogs {
            pods_matched: 2,
            pods_selected: 1,
            targets: 0,
        };
        let missing = anyhow::Error::new(MissingLogTarget { selection });
        assert_eq!(missing_log_target_selection(&missing), Some(selection));
        assert!(!is_not_found_error(&missing));
        let transport = anyhow!("RBAC denied while reading pod logs");
        assert_eq!(missing_log_target_selection(&transport), None);
        assert!(!is_not_found_error(&transport));
    }

    #[test]
    fn pod_log_targets_preserve_api_order_for_follow() {
        let pod = |name: &str, containers: &[&str]| Pod {
            metadata: ObjectMeta {
                name: Some(name.to_owned()),
                ..ObjectMeta::default()
            },
            spec: Some(PodSpec {
                containers: containers
                    .iter()
                    .map(|name| Container {
                        name: (*name).to_owned(),
                        ..Container::default()
                    })
                    .collect(),
                ..PodSpec::default()
            }),
            ..Pod::default()
        };
        let pods = vec![
            pod("worker-1", &["worker"]),
            pod("controller-0", &["results", "controller"]),
        ];

        assert_eq!(
            pod_log_targets(&pods, None, None, false).unwrap(),
            [
                ("worker-1".to_owned(), "worker".to_owned()),
                ("controller-0".to_owned(), "results".to_owned()),
                ("controller-0".to_owned(), "controller".to_owned()),
            ]
        );
        assert_eq!(
            pod_log_targets(&pods, Some("controller-0"), Some("results"), false).unwrap(),
            [("controller-0".to_owned(), "results".to_owned())]
        );
        assert_eq!(
            pod_log_targets(&pods, None, None, true).unwrap(),
            [
                ("worker-1".to_owned(), "worker".to_owned()),
                ("controller-0".to_owned(), "results".to_owned()),
                ("controller-0".to_owned(), "controller".to_owned()),
            ]
        );
    }

    /// The whole ordered selection reaches `preflight` before the first stream
    /// opens, so a caller that writes one file per target can refuse a name it
    /// cannot represent before any earlier target's file is touched. Validating
    /// lazily per target instead would surface the refusal only after the
    /// earlier target's output had already been written.
    #[test]
    fn stream_selected_targets_preflights_the_whole_batch_before_opening_a_stream() {
        let targets = [
            ("pod-0".to_owned(), "worker".to_owned()),
            ("pod-1".to_owned(), "worker".to_owned()),
        ];
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let mut opened: Vec<String> = Vec::new();
        let mut events: Vec<String> = Vec::new();
        let mut preflighted: Vec<String> = Vec::new();
        let refused = runtime.block_on(super::stream_selected_targets(
            &targets,
            |selected| {
                preflighted.extend(selected.iter().map(|(pod, _)| pod.clone()));
                anyhow::bail!("refusing the batch")
            },
            |name, _container| {
                opened.push(name.to_owned());
                Box::pin(async {
                    Ok(Box::new(futures::io::Cursor::new(Vec::new()))
                        as Box<dyn futures::AsyncRead + Unpin + '_>)
                })
            },
            |event| {
                events.push(event_label(&event));
                Ok(())
            },
        ));
        let error = refused
            .expect_err("the batch preflight must refuse")
            .to_string();
        assert!(error.contains("refusing the batch"), "{error}");
        assert_eq!(preflighted, ["pod-0", "pod-1"]);
        assert!(
            opened.is_empty(),
            "no stream may open before the batch is accepted: {opened:?}"
        );
        assert!(events.is_empty(), "no event may reach the sink: {events:?}");

        // An accepted batch streams target by target in selection order.
        let accepted = runtime.block_on(super::stream_selected_targets(
            &targets,
            |_| Ok(()),
            |name, container| {
                opened.push(format!("{name}/{container}"));
                let bytes = format!("{name} log\n").into_bytes();
                Box::pin(async move {
                    Ok(Box::new(futures::io::Cursor::new(bytes))
                        as Box<dyn futures::AsyncRead + Unpin + '_>)
                })
            },
            |event| {
                events.push(event_label(&event));
                Ok(())
            },
        ));
        accepted.unwrap();
        assert_eq!(opened, ["pod-0/worker", "pod-1/worker"]);
        assert_eq!(
            events,
            [
                "begin:pod-0/worker:2",
                "chunk:pod-0/worker",
                "end:pod-0/worker",
                "begin:pod-1/worker:2",
                "chunk:pod-1/worker",
                "end:pod-1/worker",
            ]
        );
    }

    fn event_label(event: &PodLogEvent<'_>) -> String {
        match event {
            PodLogEvent::Begin {
                pod,
                container,
                total,
            } => format!("begin:{pod}/{container}:{total}"),
            PodLogEvent::Chunk {
                pod,
                container,
                bytes,
            } => {
                assert!(!bytes.is_empty(), "a chunk is never empty");
                format!("chunk:{pod}/{container}")
            }
            PodLogEvent::End { pod, container } => format!("end:{pod}/{container}"),
        }
    }

    /// Filtering is pod-first, so `--pod <typo> --container <valid>` selects no
    /// pod at all; the selection must say so rather than read as a container
    /// typo, which would send the user to the container catalog.
    #[test]
    fn selected_pod_count_tells_a_pod_typo_from_a_container_typo() {
        let pod = |name: &str, containers: &[&str]| Pod {
            metadata: ObjectMeta {
                name: Some(name.to_owned()),
                ..ObjectMeta::default()
            },
            spec: Some(PodSpec {
                containers: containers
                    .iter()
                    .map(|name| Container {
                        name: (*name).to_owned(),
                        ..Container::default()
                    })
                    .collect(),
                ..PodSpec::default()
            }),
            ..Pod::default()
        };
        let pods = vec![
            pod("worker-0", &["worker"]),
            pod("controller-0", &["controller"]),
        ];

        // A pod typo with a valid container: no target, and no pod selected.
        let targets = pod_log_targets(&pods, Some("wroker-0"), Some("worker"), false).unwrap();
        assert!(targets.is_empty());
        assert_eq!(count_selected_pods(&pods, Some("wroker-0")), 0);
        // A container typo on a valid pod: no target, but the pod is selected.
        let targets = pod_log_targets(&pods, Some("worker-0"), Some("wroker"), false).unwrap();
        assert!(targets.is_empty());
        assert_eq!(count_selected_pods(&pods, Some("worker-0")), 1);
        // No pod filter keeps every named pod.
        assert_eq!(count_selected_pods(&pods, None), 2);
    }

    /// The retained `--output` writer grouped a pod's containers by name, so
    /// the streaming walk must sort its targets the same way. A pod listing
    /// containers `z`, then `a` must be read `a` first, or the file it builds
    /// would no longer be byte-identical to the buffered writer's.
    #[test]
    fn retained_pod_log_targets_are_sorted_by_pod_then_container() {
        let listed = vec![
            ("pod-z".to_owned(), "worker".to_owned()),
            ("pod-0".to_owned(), "z".to_owned()),
            ("pod-0".to_owned(), "a".to_owned()),
        ];
        assert_eq!(
            order_pod_log_targets(listed.clone(), true),
            vec![
                ("pod-0".to_owned(), "a".to_owned()),
                ("pod-0".to_owned(), "z".to_owned()),
                ("pod-z".to_owned(), "worker".to_owned()),
            ]
        );
        // Stdout keeps the API's listing order.
        assert_eq!(order_pod_log_targets(listed.clone(), false), listed);
    }

    /// A reader that yields one chunk per poll and records how many sink calls
    /// had happened when each poll was issued.
    struct ObservedReader {
        chunks: Vec<Vec<u8>>,
        position: usize,
        sink_calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        observed: std::sync::Arc<std::sync::Mutex<Vec<usize>>>,
    }

    impl futures::AsyncRead for ObservedReader {
        fn poll_read(
            mut self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
            buffer: &mut [u8],
        ) -> std::task::Poll<std::io::Result<usize>> {
            self.observed
                .lock()
                .expect("observation log")
                .push(self.sink_calls.load(std::sync::atomic::Ordering::SeqCst));
            if self.position >= self.chunks.len() {
                return std::task::Poll::Ready(Ok(0));
            }
            let chunk = self.chunks[self.position].clone();
            self.position += 1;
            let count = chunk.len().min(buffer.len());
            buffer[..count].copy_from_slice(&chunk[..count]);
            std::task::Poll::Ready(Ok(count))
        }
    }

    /// The aggregate bound is a streaming property: each chunk must reach the
    /// sink before the next read, so nothing accumulates across a target. A
    /// buffering implementation reads the whole stream first and would record
    /// zero sink calls at every poll.
    #[tokio::test]
    async fn pod_log_streaming_hands_each_chunk_to_the_sink_before_the_next_read() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, Mutex};

        let sink_calls = Arc::new(AtomicUsize::new(0));
        let observed = Arc::new(Mutex::new(Vec::new()));
        let mut reader = ObservedReader {
            chunks: vec![b"alpha".to_vec(), b"beta".to_vec()],
            position: 0,
            sink_calls: sink_calls.clone(),
            observed: observed.clone(),
        };
        let mut chunks = Vec::new();
        let mut sink = |event: PodLogEvent<'_>| {
            if let PodLogEvent::Chunk { bytes, .. } = event {
                sink_calls.fetch_add(1, Ordering::SeqCst);
                chunks.push(bytes.to_vec());
            }
            Ok(())
        };

        stream_log(&mut reader, "pod-0", "worker", u64::MAX, &mut sink)
            .await
            .expect("stream the fake log");

        assert_eq!(chunks, vec![b"alpha".to_vec(), b"beta".to_vec()]);
        // Read 1 saw no sink call, read 2 saw the first chunk delivered, and the
        // closing read saw both.
        assert_eq!(*observed.lock().expect("observation log"), vec![0, 1, 2]);
    }

    /// The single-target bound survives the streaming refactor: the refusal
    /// is checked as the bytes arrive, and it still names the bound and the
    /// alternatives.
    #[tokio::test]
    async fn pod_log_stream_refuses_a_stream_past_its_byte_bound() {
        let mut reader = &b"12345"[..];
        let mut sink = |_event: PodLogEvent<'_>| Ok(());
        let error = stream_log(&mut reader, "pod-0", "worker", 4, &mut sink)
            .await
            .expect_err("one byte past the bound must be refused");
        let rendered = format!("{error:#}");
        assert!(
            rendered.contains("exceeds the 4 byte read limit"),
            "the refusal must name the bound: {rendered}"
        );
        assert!(
            rendered.contains("--tail or --follow"),
            "the refusal must name the alternatives: {rendered}"
        );

        let mut reader = &b"1234"[..];
        let mut sink = |_event: PodLogEvent<'_>| Ok(());
        stream_log(&mut reader, "pod-0", "worker", 4, &mut sink)
            .await
            .expect("a log at exactly the bound must be accepted");
    }

    #[test]
    fn pod_log_targets_refuse_a_cluster_supplied_name_that_escapes_the_output_directory() {
        // `kube logs --output` writes `{pod}.log` beneath the caller's output
        // directory using the *API server's* pod name. A real Pod name is a DNS
        // subdomain, so a traversal component can only come from a broken or
        // hostile peer, and `..` would place the file outside the directory.
        let pod = |name: &str, container: &str| Pod {
            metadata: ObjectMeta {
                name: Some(name.to_owned()),
                ..ObjectMeta::default()
            },
            spec: Some(PodSpec {
                containers: vec![Container {
                    name: container.to_owned(),
                    ..Container::default()
                }],
                ..PodSpec::default()
            }),
            ..Pod::default()
        };
        for hostile in [
            "../../escape",
            "a/b",
            "a\\b",
            "a:b",
            "a\0b",
            "a..b",
            "..",
            ".",
            "",
            "Pod-0",
            "é",
        ] {
            let error = pod_log_targets(&[pod(hostile, "worker")], None, None, false)
                .expect_err("a traversal pod name must be refused at admission");
            assert!(
                error.to_string().contains("DNS subdomain"),
                "{hostile:?} produced {error}"
            );
        }
        // Kubernetes bounds the whole subdomain, not each dotted segment.
        for length in [64, 253] {
            let name = "a".repeat(length);
            assert_eq!(
                pod_log_targets(&[pod(&name, "worker")], None, None, false).unwrap(),
                [(name, "worker".to_owned())]
            );
        }
        assert!(pod_log_targets(&[pod(&"a".repeat(254), "worker")], None, None, false).is_err());
        // A container name is a DNS label; the same refusal applies.
        assert!(
            pod_log_targets(&[pod("bench-0", "../worker")], None, None, false).is_err(),
            "a traversal container name must be refused"
        );
        // A real Pod name (a DNS subdomain) still resolves, so the refusal
        // costs no legitimate target.
        assert_eq!(
            pod_log_targets(&[pod("bench-0.worker", "worker")], None, None, false).unwrap(),
            [("bench-0.worker".to_owned(), "worker".to_owned())]
        );
    }

    #[test]
    fn pod_log_targets_accept_a_kubernetes_valid_pod_name_and_still_refuse_traversal() {
        // Kubernetes validates a Pod name with `IsDNS1123Subdomain`: total
        // length <= 253 with no per-label length cap, so a single 64-byte label
        // is a real Pod name. Refusing it would fail `kube logs` for a Pod the
        // API server accepted, and for every other matching Pod too.
        let pod = |name: &str, container: &str| Pod {
            metadata: ObjectMeta {
                name: Some(name.to_owned()),
                ..ObjectMeta::default()
            },
            spec: Some(PodSpec {
                containers: vec![Container {
                    name: container.to_owned(),
                    ..Container::default()
                }],
                ..PodSpec::default()
            }),
            ..Pod::default()
        };
        let long_label = "a".repeat(64);
        assert_eq!(
            pod_log_targets(&[pod(&long_label, "worker")], None, None, false).unwrap(),
            [(long_label.clone(), "worker".to_owned())],
            "a 64-byte single-label Pod name is valid in Kubernetes"
        );

        // Traversal safety survives the relaxation: the empty-segment rejection
        // still blocks `.`/`..`, the charset still excludes `/` and `\`, and a
        // leading `-` and an over-length name stay refused.
        for hostile in [
            "..".to_owned(),
            "a..b".to_owned(),
            "-bench".to_owned(),
            String::new(),
            "a".repeat(254),
        ] {
            let error = pod_log_targets(&[pod(&hostile, "worker")], None, None, false)
                .expect_err("an invalid pod name must be refused at admission");
            assert!(
                error.to_string().contains("DNS subdomain"),
                "{hostile:?} produced {error}"
            );
        }
        for hostile in ["../escape", "a/b", "a\\b"] {
            assert!(
                pod_log_targets(&[pod(hostile, "worker")], None, None, false).is_err(),
                "{hostile:?} must be refused"
            );
        }
    }

    #[test]
    fn watch_envelope_preserves_kind_and_resource_version() {
        let object = DynamicObject {
            types: None,
            metadata: ObjectMeta {
                name: Some("job-a".to_owned()),
                resource_version: Some("42".to_owned()),
                ..ObjectMeta::default()
            },
            data: serde_json::Value::Object(serde_json::Map::new()),
        };
        let mut version = String::new();
        let (event, encoded) =
            watch_event_envelope("AIPerfJob", WatchEvent::Added(object), &mut version)
                .expect("watch envelope");
        assert_eq!(version, "42");
        assert_eq!(event["kind"], "AIPerfJob");
        assert_eq!(event["type"], "ADDED");
        assert_eq!(
            encoded,
            serde_json::to_vec(&event).expect("re-encode the envelope"),
            "the returned bytes are the envelope's own serialization"
        );
    }

    #[test]
    fn public_dashboard_url_targets_the_operator_ui_root() {
        assert_eq!(dashboard_url(39082), "http://127.0.0.1:39082/");
    }

    #[test]
    fn dashboard_target_uses_the_service_facing_results_port() {
        let containers = vec![
            Container {
                name: "results-server".to_owned(),
                ports: Some(vec![ContainerPort {
                    name: Some("results".to_owned()),
                    container_port: 8081,
                    ..ContainerPort::default()
                }]),
                ..Container::default()
            },
            Container {
                name: "dashboard".to_owned(),
                ports: Some(vec![ContainerPort {
                    name: Some("dashboard".to_owned()),
                    container_port: 8082,
                    ..ContainerPort::default()
                }]),
                ..Container::default()
            },
        ];
        assert_eq!(results_server_port(&containers), Some(8081));
    }

    #[test]
    fn controller_api_port_follows_the_pod_annotation() {
        let pod = |annotations: Option<BTreeMap<String, String>>| Pod {
            metadata: ObjectMeta {
                annotations,
                ..ObjectMeta::default()
            },
            ..Pod::default()
        };
        // Direct mode renders no annotation and binds the documented default.
        assert_eq!(
            controller_api_port(&pod(None)),
            aiperf_core::kubernetes_contracts::vocabulary::ports::DEFAULT_API_SERVICE_PORT
        );
        assert_eq!(
            controller_api_port(&pod(Some(BTreeMap::from([(
                "prometheus.io/port".to_owned(),
                "8443".to_owned(),
            )])))),
            8443
        );
        // A malformed scrape annotation must not stop the CLI reaching the pod.
        for malformed in ["", "0", "65536", "eight"] {
            assert_eq!(
                controller_api_port(&pod(Some(BTreeMap::from([(
                    "prometheus.io/port".to_owned(),
                    malformed.to_owned(),
                )])))),
                9090,
                "{malformed:?} falls back to the default"
            );
        }
    }

    /// The CLI's local fallback is a second copy of the operator's default, so
    /// tie it to the owning constant: a change on either side that forgets the
    /// other would port-forward a direct-mode controller to a dead port.
    #[test]
    fn controller_api_port_default_matches_the_operator_default() {
        assert_eq!(
            controller_api_port(&Pod::default()),
            aiperf_core::kubernetes_contracts::vocabulary::ports::DEFAULT_API_SERVICE_PORT
        );
    }

    #[test]
    fn results_service_proxy_uses_the_discovered_named_port() {
        let service = Service {
            metadata: ObjectMeta {
                name: Some("aiperf-operator".to_owned()),
                namespace: Some("aiperf-system".to_owned()),
                ..ObjectMeta::default()
            },
            spec: Some(ServiceSpec {
                ports: Some(vec![
                    ServicePort {
                        name: Some("health".to_owned()),
                        port: 8080,
                        ..ServicePort::default()
                    },
                    ServicePort {
                        name: Some("results".to_owned()),
                        port: 9099,
                        ..ServicePort::default()
                    },
                ]),
                ..ServiceSpec::default()
            }),
            ..Service::default()
        };

        let (namespace, name, port) = operator_service_target(service).unwrap();
        assert_eq!(
            (namespace.as_str(), name.as_str(), port),
            ("aiperf-system", "aiperf-operator", 9099)
        );
        assert_eq!(
            result_proxy_path(&namespace, &name, port, "/api/v1/results"),
            "/api/v1/namespaces/aiperf-system/services/aiperf-operator:9099/proxy/api/v1/results"
        );
    }

    #[test]
    fn results_sidecar_port_follows_the_declared_container_port() {
        let pod = |spec: serde_json::Value| -> Pod {
            serde_json::from_value(serde_json::json!({
                "metadata": {"name": "controller"},
                "spec": spec,
            }))
            .expect("pod fixture")
        };
        let container = |port: Option<serde_json::Value>| {
            let mut container = serde_json::json!({"name": "results-sidecar"});
            if let Some(port) = port {
                container["ports"] = serde_json::json!([port]);
            }
            serde_json::json!({"containers": [container]})
        };

        // The operator renders the resolved setting as the `results` port.
        assert_eq!(
            results_sidecar_port(&pod(container(Some(
                serde_json::json!({"name": "results", "containerPort": 9191})
            )))),
            9191
        );
        // A Pod that declares no results port keeps the documented default.
        assert_eq!(results_sidecar_port(&pod(container(None))), 9091);
        assert_eq!(
            results_sidecar_port(&pod(serde_json::json!({"containers": []}))),
            9091
        );
        // A port the dialer cannot use must not become a dial target.
        for unusable in [
            serde_json::json!({"name": "results", "containerPort": 0}),
            serde_json::json!({"name": "results", "containerPort": 65536}),
            serde_json::json!({"name": "api", "containerPort": 9191}),
        ] {
            assert_eq!(
                results_sidecar_port(&pod(container(Some(unusable.clone())))),
                9091,
                "{unusable} falls back to the default"
            );
        }
    }

    #[test]
    fn pinned_result_session_rejects_untrusted_api_path_segments() {
        use super::pod_results;
        use kube::Config;

        let config = Config::new("http://127.0.0.1:1234".parse().unwrap());
        for (name, namespace) in [
            ("controller/../../secrets", "bench"),
            ("controller", "bench/other"),
            ("controller", "Upper"),
        ] {
            let pod: Pod = serde_json::from_value(
                serde_json::json!({"metadata":{"name":name,"uid":"pod-uid"}}),
            )
            .unwrap();
            assert!(
                pod_results::Session::from_pod(
                    super::config::Loaded::unmanaged(config.clone()),
                    namespace.to_owned(),
                    &pod
                )
                .is_err()
            );
        }
        let pod: Pod = serde_json::from_value(
            serde_json::json!({"metadata":{"name":"controller.example","uid":"pod-uid"}}),
        )
        .unwrap();
        assert!(
            pod_results::Session::from_pod(
                super::config::Loaded::unmanaged(config),
                "bench".to_owned(),
                &pod
            )
            .is_ok()
        );
    }

    #[test]
    fn result_request_validation_accepts_subdomains_and_nested_paths_only() {
        super::ensure_dns_subdomain("bench.example", "result job ID").unwrap();
        super::ensure_artifact_path("checkpoints/worker-0/state.json").unwrap();

        assert!(super::ensure_dns_subdomain("bench..example", "result job ID").is_err());
        // Authored job IDs keep the tighter per-label bound; only
        // cluster-supplied names use the Kubernetes-matching validator.
        assert!(super::ensure_dns_subdomain(&"a".repeat(64), "result job ID").is_err());
        super::ensure_kubernetes_dns_subdomain(&"a".repeat(64), "pod name").unwrap();
        assert!(super::ensure_artifact_path("../secret").is_err());
        assert!(super::ensure_artifact_path("checkpoints//state.json").is_err());
        assert!(super::ensure_artifact_path("/absolute.json").is_err());
    }

    #[test]
    fn result_artifact_routes_encode_logical_names_without_route_injection() {
        let name = "checkpoints/my bench λ %2F #+?.jsonl";
        let encoded = super::encoded_artifact_path(name).unwrap();
        assert_eq!(
            encoded,
            "checkpoints/my%20bench%20%CE%BB%20%252F%20%23%2B%3F.jsonl"
        );
        let endpoint = super::sweep_artifact_endpoint("bench", "sweep", "123", name).unwrap();
        assert_eq!(
            endpoint,
            format!("/api/v1/sweeps/bench/sweep/epochs/123/artifacts/{encoded}")
        );
        let proxy = super::result_proxy_path("operator", "results", 8080, &endpoint);
        let request = kube::core::Request::new(proxy)
            .list(&kube::api::ListParams::default())
            .unwrap();
        assert!(request.uri().path().ends_with(&encoded));
        for unsafe_name in [
            "../secret",
            "a/../secret",
            "a//b",
            "/absolute",
            "a\n.json",
            ".aiperf_results_ready.json",
        ] {
            assert!(
                super::encoded_artifact_path(unsafe_name).is_err(),
                "{unsafe_name:?}"
            );
        }
        assert!(super::sweep_artifact_endpoint("../ns", "sweep", "123", name).is_err());
        assert!(super::sweep_artifact_endpoint("bench", "sweep", "1?epoch=2", name).is_err());
        // The generic metadata API stays closed to caller-supplied URL escapes.
        assert!(super::operator_result_bytes("/api/v1/%2e%2e/secret", None, 1).is_err());
    }

    #[test]
    fn result_download_diagnostics_escape_display_controls_without_renaming() {
        let filename = "my \u{202e}\u{2028}.json";
        let context = super::result_download_context(filename, "bench", "job", "123");
        assert!(!context.contains(['\u{202e}', '\u{2028}']));
        assert!(context.ends_with("for bench/job/123"));
        assert_eq!(
            super::encoded_artifact_path(filename).unwrap(),
            "my%20%E2%80%AE%E2%80%A8.json"
        );
        let secret = "api_key=diagnostic-secret";
        let context = super::result_download_context(secret, "bench", "job", "123");
        assert!(!context.contains("diagnostic-secret"));
    }

    #[test]
    fn direct_submission_adopts_only_the_exact_controller_owner() {
        let desired = serde_json::json!({
            "kind": "ConfigMap",
            "metadata": {
                "name": "native-run",
                "annotations": {
                    "aiperf.nvidia.com/private-sweep-child": "v1",
                    "aiperf.nvidia.com/private-run-config": "native-run",
                    "aiperf.nvidia.com/private-run-digest": "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                    "aiperf.nvidia.com/private-sweep-uid": "sweep-uid",
                    "aiperf.nvidia.com/private-sweep-generation": "7",
                    "aiperf.nvidia.com/private-worker-replicas": "2",
                    "aiperf.nvidia.com/private-total-workers": "2",
                    "aiperf.nvidia.com/private-remote-dataset": "true"
                },
                "ownerReferences": [{
                    "apiVersion": "aiperf.nvidia.com/v1alpha1",
                    "kind": "AIPerfSweep",
                    "name": "sweep",
                    "uid": "sweep-uid",
                    "controller": true
                }]
            },
            "immutable": true,
            "data": {"run_config.json": "{\"cfg\":{}}"}
        });
        let exact = desired.clone();
        let foreign = serde_json::json!({
            "metadata": {
                "name": "native-run",
                "ownerReferences": [{
                    "apiVersion": "aiperf.nvidia.com/v1alpha1",
                    "kind": "AIPerfSweep",
                    "name": "sweep",
                    "uid": "replacement-uid",
                    "controller": true
                }]
            }
        });
        let deleting = serde_json::json!({
            "metadata": {
                "annotations": desired["metadata"]["annotations"].clone(),
                "ownerReferences": desired["metadata"]["ownerReferences"].clone(),
                "deletionTimestamp": "2026-09-22T00:00:00Z"
            },
            "kind": "ConfigMap",
            "immutable": true,
            "data": {"run_config.json": "{\"cfg\":{}}"}
        });
        let stale_generation = serde_json::json!({
            "kind": "ConfigMap",
            "metadata": {
                "annotations": {
                    "aiperf.nvidia.com/private-sweep-child": "v1",
                    "aiperf.nvidia.com/private-run-config": "native-run",
                    "aiperf.nvidia.com/private-run-digest": "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                    "aiperf.nvidia.com/private-sweep-uid": "sweep-uid",
                    "aiperf.nvidia.com/private-sweep-generation": "6",
                    "aiperf.nvidia.com/private-worker-replicas": "2",
                    "aiperf.nvidia.com/private-total-workers": "2",
                    "aiperf.nvidia.com/private-remote-dataset": "true"
                },
                "ownerReferences": desired["metadata"]["ownerReferences"].clone()
            },
            "immutable": true,
            "data": {"run_config.json": "{\"cfg\":{}}"}
        });
        let different_run = serde_json::json!({
            "kind": "ConfigMap",
            "metadata": {
                "annotations": desired["metadata"]["annotations"].clone(),
                "ownerReferences": desired["metadata"]["ownerReferences"].clone()
            },
            "immutable": true,
            "data": {"run_config.json": "{\"cfg\":{\"other\":true}}"}
        });
        let mut different_remote_dataset = desired.clone();
        different_remote_dataset["metadata"]["annotations"]["aiperf.nvidia.com/private-remote-dataset"] =
            serde_json::json!("false");
        let desired_child = serde_json::json!({
            "kind": "AIPerfJob",
            "metadata": {
                "annotations": {
                    "aiperf.nvidia.com/private-sweep-child": "v1",
                    "aiperf.nvidia.com/private-run-config": "native-run",
                    "aiperf.nvidia.com/private-run-digest": "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                    "aiperf.nvidia.com/private-sweep-uid": "sweep-uid",
                    "aiperf.nvidia.com/private-sweep-generation": "7",
                    "aiperf.nvidia.com/private-worker-replicas": "2",
                    "aiperf.nvidia.com/private-total-workers": "2",
                    "aiperf.nvidia.com/private-remote-dataset": "true",
                    "aiperf.nvidia.com/private-child-spec-digest": "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
                },
                "ownerReferences": desired["metadata"]["ownerReferences"].clone()
            },
            "spec": {"benchmark": {"canonical": true}}
        });
        let admitted_child = serde_json::json!({
            "kind": "AIPerfJob",
            "metadata": {
                "annotations": desired_child["metadata"]["annotations"].clone(),
                "ownerReferences": desired["metadata"]["ownerReferences"].clone()
            },
            "spec": {
                "benchmark": {"canonical": true},
                "resourceMode": "burstable"
            }
        });
        let different_child = serde_json::json!({
            "kind": "AIPerfJob",
            "metadata": {
                "annotations": {
                    "aiperf.nvidia.com/private-sweep-child": "v1",
                    "aiperf.nvidia.com/private-run-config": "native-run",
                    "aiperf.nvidia.com/private-run-digest": "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                    "aiperf.nvidia.com/private-sweep-uid": "sweep-uid",
                    "aiperf.nvidia.com/private-sweep-generation": "7",
                    "aiperf.nvidia.com/private-worker-replicas": "2",
                    "aiperf.nvidia.com/private-total-workers": "2",
                    "aiperf.nvidia.com/private-remote-dataset": "true",
                    "aiperf.nvidia.com/private-child-spec-digest": "sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
                },
                "ownerReferences": desired["metadata"]["ownerReferences"].clone()
            },
            "spec": {"benchmark": {"canonical": false}}
        });

        assert!(is_exact_controller_owned(&desired, &exact));
        assert!(!is_exact_controller_owned(&desired, &foreign));
        assert!(!is_exact_controller_owned(&desired, &deleting));
        assert!(!is_exact_controller_owned(&desired, &stale_generation));
        assert!(!is_exact_controller_owned(&desired, &different_run));
        assert!(!is_exact_controller_owned(
            &desired,
            &different_remote_dataset
        ));
        assert!(is_exact_controller_owned(&desired_child, &admitted_child));
        assert!(!is_exact_controller_owned(&desired_child, &different_child));
    }

    /// A bracketed IPv6 loopback endpoint resolves at the readiness
    /// probe's getaddrinfo boundary. Skips where the host has no IPv6 loopback.
    #[tokio::test]
    async fn endpoint_tcp_ready_resolves_bracketed_ipv6_loopback() {
        let listener = match tokio::net::TcpListener::bind("[::1]:0").await {
            Ok(listener) => listener,
            // Skip only a genuinely absent IPv6 stack; every other bind
            // failure is a fixture defect and must fail.
            Err(error)
                if error.kind() == std::io::ErrorKind::AddrNotAvailable
                    && std::env::var("AIPERF_TEST_REQUIRE_IPV6").is_err() =>
            {
                eprintln!("skip: no IPv6 loopback (set AIPERF_TEST_REQUIRE_IPV6=1 to require it)");
                return;
            }
            Err(error) => panic!("IPv6 loopback listener unavailable: {error}"),
        };
        let port = listener.local_addr().unwrap().port();
        assert!(endpoint_tcp_ready(&format!("http://[::1]:{port}")).await);
        drop(listener);
    }
}

#[cfg(test)]
mod namespace_resolution_tests {
    //! Pin the one namespace-resolution contract every namespaced kube leaf
    //! shares (oracle ai-dynamo/aiperf `resolve_benchmark_namespace`,
    //! introduced by Python AIPerf commit c3066adff
    //! "require an explicit or inherited namespace"): the flag wins, then the
    //! invocation-pinned authority's namespace, then the selected kubeconfig
    //! context's namespace; with none of them the leaf refuses rather than
    //! falling back to `default` or a product namespace.

    use super::config::{self, Loaded};
    use super::{default_namespace, resolve_benchmark_namespace};

    fn write_kubeconfig(
        directory: &tempfile::TempDir,
        contexts: &[(&str, Option<&str>)],
        current: &str,
    ) -> std::path::PathBuf {
        let contexts = contexts
            .iter()
            .map(|(name, namespace)| {
                let namespace = namespace
                    .map(|namespace| format!("    namespace: {namespace}\n"))
                    .unwrap_or_default();
                format!(
                    "- name: {name}\n  context:\n    cluster: stub\n    user: stub\n{namespace}"
                )
            })
            .collect::<String>();
        let path = directory.path().join("kubeconfig.yaml");
        std::fs::write(
            &path,
            format!(
                "apiVersion: v1\nkind: Config\nclusters:\n- name: stub\n  cluster:\n    server: http://127.0.0.1:9\ncontexts:\n{contexts}current-context: {current}\nusers:\n- name: stub\n  user: {{}}\n"
            ),
        )
        .expect("write stub kubeconfig");
        path
    }

    #[test]
    fn flag_wins_over_context_and_pinned_namespace() {
        let directory = tempfile::tempdir().expect("create kubeconfig directory");
        let path = write_kubeconfig(&directory, &[("stub", Some("context-ns"))], "stub");
        let _selection =
            config::select(Some(path.to_str().expect("kubeconfig path is UTF-8")), None);
        let mut pinned = kube::Config::new("http://127.0.0.1:9".parse().unwrap());
        pinned.default_namespace = "pinned-ns".to_owned();
        let _pinned = config::pin(Loaded::unmanaged(pinned));
        assert_eq!(
            resolve_benchmark_namespace(Some("flag-ns")).expect("flag resolves"),
            "flag-ns"
        );
    }

    #[test]
    fn context_namespace_is_inherited() {
        let directory = tempfile::tempdir().expect("create kubeconfig directory");
        let path = write_kubeconfig(&directory, &[("stub", Some("context-ns"))], "stub");
        let _selection =
            config::select(Some(path.to_str().expect("kubeconfig path is UTF-8")), None);
        assert_eq!(
            resolve_benchmark_namespace(None).expect("context namespace resolves"),
            "context-ns"
        );
        assert_eq!(
            default_namespace().expect("default_namespace shares the contract"),
            "context-ns"
        );
    }

    #[test]
    fn selected_context_beats_current_context_namespace() {
        let directory = tempfile::tempdir().expect("create kubeconfig directory");
        let path = write_kubeconfig(
            &directory,
            &[("stub", Some("current-ns")), ("other", Some("other-ns"))],
            "stub",
        );
        let _selection = config::select(
            Some(path.to_str().expect("kubeconfig path is UTF-8")),
            Some("other"),
        );
        assert_eq!(
            resolve_benchmark_namespace(None).expect("selected context resolves"),
            "other-ns"
        );
    }

    #[test]
    fn pinned_authority_wins_over_selected_kubeconfig() {
        let directory = tempfile::tempdir().expect("create kubeconfig directory");
        let path = write_kubeconfig(&directory, &[("stub", Some("context-ns"))], "stub");
        let _selection =
            config::select(Some(path.to_str().expect("kubeconfig path is UTF-8")), None);
        let mut pinned = kube::Config::new("http://127.0.0.1:9".parse().unwrap());
        pinned.default_namespace = "pinned-ns".to_owned();
        let _pinned = config::pin(Loaded::unmanaged(pinned));
        assert_eq!(
            resolve_benchmark_namespace(None).expect("pinned authority resolves"),
            "pinned-ns"
        );
    }

    #[test]
    fn no_flag_and_no_context_namespace_refuses_without_fallback() {
        let directory = tempfile::tempdir().expect("create kubeconfig directory");
        let path = write_kubeconfig(&directory, &[("stub", None)], "stub");
        let _selection =
            config::select(Some(path.to_str().expect("kubeconfig path is UTF-8")), None);
        let error = resolve_benchmark_namespace(None).expect_err("no namespace selected");
        let message = format!("{error:#}");
        assert!(
            message.contains("does not set one") && message.contains("pass --namespace"),
            "the refusal names the remedy: {message}"
        );
        assert!(
            default_namespace().is_err(),
            "default_namespace shares the refusal"
        );
    }
}

#[cfg(test)]
mod sweep_conflict_tests {
    use super::{redact_kubernetes_output, submit};
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    use serde_json::json;

    fn stub(existing: serde_json::Value) -> (tempfile::TempDir, Arc<Mutex<Vec<String>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub apiserver");
        let addr = listener.local_addr().expect("stub apiserver address");
        let calls = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&calls);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                let mut request = Vec::new();
                let mut chunk = [0_u8; 8192];
                let mut expected: Option<usize> = None;
                while expected.is_none_or(|total| request.len() < total) {
                    let Ok(read) = stream.read(&mut chunk) else {
                        break;
                    };
                    if read == 0 {
                        break;
                    }
                    request.extend_from_slice(&chunk[..read]);
                    if expected.is_none()
                        && let Some(end) = request.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        let head = String::from_utf8_lossy(&request[..end]).to_ascii_lowercase();
                        let length = head
                            .lines()
                            .find_map(|line| line.strip_prefix("content-length:"))
                            .and_then(|value| value.trim().parse::<usize>().ok())
                            .unwrap_or(0);
                        expected = Some(end + 4 + length);
                    }
                }
                let text = String::from_utf8_lossy(&request).into_owned();
                let mut words = text.split(' ');
                let method = words.next().unwrap_or("").to_owned();
                let path = words
                    .next()
                    .unwrap_or("")
                    .split('?')
                    .next()
                    .unwrap_or("")
                    .to_owned();
                log.lock()
                    .expect("call log")
                    .push(format!("{method} {path}"));
                let name = existing["metadata"]["name"]
                    .as_str()
                    .expect("existing name");
                let (status, body) = match method.as_str() {
                    "POST" => (
                        "409 Conflict",
                        r#"{"kind":"Status","apiVersion":"v1","status":"Failure","reason":"AlreadyExists","message":"already exists","code":409}"#.to_owned(),
                    ),
                    "GET" if path.ends_with(&format!("/{name}")) => ("200 OK", existing.to_string()),
                    "DELETE" => (
                        "200 OK",
                        r#"{"kind":"Status","apiVersion":"v1","status":"Success","code":200}"#.to_owned(),
                    ),
                    _ => (
                        "404 Not Found",
                        r#"{"kind":"Status","apiVersion":"v1","status":"Failure","reason":"NotFound","message":"not found","code":404}"#.to_owned(),
                    ),
                };
                let _ = write!(
                    stream,
                    "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
        });
        let dir = tempfile::tempdir().expect("kubeconfig directory");
        let kubeconfig = dir.path().join("kubeconfig.yaml");
        std::fs::write(
            &kubeconfig,
            format!(
                "apiVersion: v1\nkind: Config\nclusters:\n- name: stub\n  cluster:\n    server: http://{addr}\ncontexts:\n- name: stub\n  context:\n    cluster: stub\n    user: stub\ncurrent-context: stub\nusers:\n- name: stub\n  user: {{}}\n"
            ),
        )
        .expect("write stub kubeconfig");
        (dir, calls)
    }

    fn sweep_owner(uid: &str) -> serde_json::Value {
        // Shape of `kube::roles::sweep_owner_reference`.
        json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1",
            "kind": "AIPerfSweep",
            "name": "mysweep",
            "uid": uid,
            "controller": true,
            "blockOwnerDeletion": true
        })
    }

    fn sweep_child_documents(uid: &str, generation: &str) -> Vec<serde_json::Value> {
        // Shape of `kube::roles::private_child_documents`: the sweep-owned
        // immutable run ConfigMap, then the sweep-owned child AIPerfJob.
        let annotations = json!({
            "aiperf.nvidia.com/private-sweep-child": "v1",
            "aiperf.nvidia.com/private-run-config": "aiperf-mysweep-v00-config",
            "aiperf.nvidia.com/private-run-digest": "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "aiperf.nvidia.com/private-sweep-uid": uid,
            "aiperf.nvidia.com/private-sweep-generation": generation,
            "aiperf.nvidia.com/private-worker-replicas": "1",
            "aiperf.nvidia.com/private-total-workers": "1",
            "aiperf.nvidia.com/private-remote-dataset": "true",
            "aiperf.nvidia.com/private-child-spec-digest": "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
        });
        vec![
            json!({
                "apiVersion": "v1",
                "kind": "ConfigMap",
                "metadata": {
                    "name": "aiperf-mysweep-v00-config",
                    "annotations": annotations,
                    "ownerReferences": [sweep_owner(uid)]
                },
                "immutable": true,
                "data": {"run_config.json": "{}"}
            }),
            json!({
                "apiVersion": "aiperf.nvidia.com/v1alpha1",
                "kind": "AIPerfJob",
                "metadata": {
                    "name": "mysweep-v00",
                    "annotations": annotations,
                    "ownerReferences": [sweep_owner(uid)]
                },
                "spec": {}
            }),
        ]
    }

    #[test]
    fn sweep_child_conflict_excludes_direct_mode_remedy() {
        if std::env::var_os("AIPERF_SWEEP_CONFLICT_CHILD").is_none() {
            for (uid, generation, deleting) in [
                ("old-sweep-uid", "1", false),
                ("new-sweep-uid", "1", false),
                ("old-sweep-uid", "1", true),
            ] {
                let mut existing = sweep_child_documents(uid, generation).remove(0);
                existing["metadata"]["namespace"] = json!("bench");
                if deleting {
                    existing["metadata"]["deletionTimestamp"] = json!("2026-10-15T00:00:00Z");
                }
                let (dir, _calls) = stub(existing);
                let mut command =
                    std::process::Command::new(std::env::current_exe().expect("test executable"));
                command
                    .args([
                        "--exact",
                        // libtest names are crate-relative; `module_path!()` also names the crate.
                        &format!(
                            "{}::sweep_child_conflict_excludes_direct_mode_remedy",
                            module_path!().split_once("::").unwrap().1
                        ),
                        "--nocapture",
                    ])
                    .env("AIPERF_SWEEP_CONFLICT_CHILD", uid)
                    .env("AIPERF_SWEEP_CONFLICT_DELETING", deleting.to_string())
                    .env("KUBECONFIG", dir.path().join("kubeconfig.yaml"));
                for key in [
                    "KUBERNETES_SERVICE_HOST",
                    "KUBERNETES_SERVICE_PORT",
                    "HTTP_PROXY",
                    "HTTPS_PROXY",
                    "ALL_PROXY",
                    "http_proxy",
                    "https_proxy",
                    "all_proxy",
                ] {
                    command.env_remove(key);
                }
                let output = command.output().expect("isolated conflict witness");
                let stdout = String::from_utf8_lossy(&output.stdout);
                assert!(
                    output.status.success(),
                    "isolated conflict witness failed:\n{stdout}\n{}",
                    String::from_utf8_lossy(&output.stderr)
                );
                assert!(
                    stdout.contains("1 passed"),
                    "the child must run exactly this test, not zero: {stdout}"
                );
            }
            return;
        }
        // Same process-level provider `main.rs` installs before any client.
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let lingering_uid = std::env::var("AIPERF_SWEEP_CONFLICT_CHILD").expect("scenario");
        {
            let documents = sweep_child_documents("new-sweep-uid", "2");
            let error = super::submit_documents(
                &documents,
                Some("bench"),
                super::SubmissionContext::SweepChild,
            )
            .expect_err("a non-exact sweep-child collision must fail");
            let message = format!("{error:#}");
            println!("SWEEP-CONFLICT uid={lingering_uid} message={message}");
            for direct_only in ["direct mode", "bootstrap Secrets", "--name"] {
                assert!(!message.contains(direct_only), "{message}");
            }
            assert!(message.contains("sweep child"), "{message}");
            assert!(
                message.contains("delete the stale child before retrying"),
                "{message}"
            );
            let reason = if std::env::var("AIPERF_SWEEP_CONFLICT_DELETING").as_deref() == Ok("true")
            {
                "is still mid-deletion; the prior sweep may have a stuck finalizer"
            } else if lingering_uid == "new-sweep-uid" {
                "execution contract does not match the planned variation"
            } else {
                "is not owned by this sweep"
            };
            assert!(message.contains(reason), "{message}");
            assert_eq!(
                message.contains("with a different controller owner"),
                lingering_uid != "new-sweep-uid",
                "{message}"
            );
        }
    }

    /// The out-of-domain refusal fires before any cluster contact (a missing
    /// kubeconfig must not mask the known-invalid document), surfacing the
    /// payload-free, capability-specific diagnostic as a typed usage error —
    /// for a job the remedy is `--no-operator`, for a sweep native
    /// `aiperf profile`. The exercised value is an unsigned 64-bit id above
    /// i64::MAX: exactly representable in the manifest `Value`, narrowed by
    /// the apiserver's i64-then-f64 unstructured decode.
    #[test]
    fn submit_refuses_out_of_domain_integer_before_cluster_contact() {
        let render = |kind: &str| {
            let document = json!({
                "apiVersion": "aiperf.nvidia.com/v1alpha1",
                "kind": kind,
                "metadata": {"name": "j"},
                "spec": {"image": "aiperf:test", "benchmark": {"records": [{"hash_ids": [9223372036854775808_u64]}]}},
            });
            submit(document, None, false).expect_err("must refuse out-of-domain")
        };
        // Both branches share the typed usage-error class, the payload-free
        // domain diagnostic, and no cluster-config error; only the remedy
        // differs, and each branch must NOT carry the other's remedy.
        for (error, remedy, wrong_remedy) in [
            (
                render("AIPerfJob"),
                "--no-operator",
                "native `aiperf profile`",
            ),
            (
                render("AIPerfSweep"),
                "native `aiperf profile`",
                "--no-operator",
            ),
        ] {
            let message = format!("{error:#}");
            assert!(
                aiperf_core::terminal::output::is_usage_error(&error),
                "the refusal is a typed usage error: {message}"
            );
            assert!(
                message.contains("signed 64-bit integer domain"),
                "the domain diagnostic, not a cluster error: {message}"
            );
            assert!(
                !message.contains("kubeconfig"),
                "must not fail on cluster config first: {message}"
            );
            assert!(
                !message.contains("9223372036854775808"),
                "no offending digits in the diagnostic: {message}"
            );
            assert!(
                message.contains(remedy),
                "the capability-specific remedy: {message}"
            );
            assert!(
                !message.contains(wrong_remedy),
                "the wrong remedy must not appear: {message}"
            );
        }
    }

    /// Watch/attach output is a diagnostic copy: the carrier's exact records
    /// text and its binding digest never appear, the copy is marked
    /// non-replayable, and credential redaction is unchanged.
    #[test]
    fn watch_display_copies_tombstone_the_inline_records_carrier() {
        let redacted = redact_kubernetes_output(serde_json::json!({
            "type": "ADDED",
            "object": {
                "kind": "AIPerfJob",
                "spec": {
                    "benchmark": {"endpoint": {"apiKey": "top-secret"}},
                    "inlineRecords": {
                        "version": 1,
                        "entries": [{
                            "owner": "/dataset/records",
                            "phase": "authored",
                            "json": "[{\"hash_ids\":[18446744073709551616]}]",
                            "digest": "sha256:0123456789abcdef",
                        }],
                    },
                },
            },
        }));
        assert_eq!(
            redacted["object"]["spec"]["inlineRecords"],
            serde_json::json!(crate::client::inline_records::INLINE_RECORDS_OMITTED)
        );
        assert_eq!(
            redacted["object"]["spec"]["benchmark"]["endpoint"]["apiKey"],
            "<redacted>"
        );
        let text = serde_json::to_string(&redacted).unwrap();
        assert!(!text.contains("18446744073709551616"));
        assert!(!text.contains("sha256:0123456789abcdef"));
    }
}

/// Thin access to the actual private client and credential owners.
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub mod integration_support {
    #[cfg(unix)]
    pub use super::credential::process::integration_support as credentials;
    #[cfg(windows)]
    pub use super::credential::windows::integration_support as windows_job;

    /// Constructs the original SDK transport, including proxy and redaction policy.
    pub fn create_kubernetes_client(config: kube::Config) -> anyhow::Result<kube::Client> {
        super::create_kubernetes_client(config)
    }
}

#[cfg(test)]
mod observed_mutation_tests {
    use super::*;
    use http_body_util::BodyExt as _;
    use serde_json::json;
    use std::collections::VecDeque;
    use std::sync::Mutex;

    #[test]
    fn api_error_notes_are_redacted_terminal_safe_and_omit_unstructured_bodies() {
        let status = |code, reason: &str, message: &str| {
            kube::Error::Api(kube::core::ErrorResponse {
                status: "Failure".to_owned(),
                message: message.to_owned(),
                reason: reason.to_owned(),
                code,
            })
        };
        let note = api_error_note(&status(
            422,
            "Invalid",
            "denied \u{202e}\u{1b}[2J\nX-API-Key probe-secret\n",
        ));
        assert!(note.starts_with("HTTP 422: denied"), "{note:?}");
        assert!(!note.contains("probe-secret"), "{note:?}");
        assert!(!note.contains(['\u{202e}', '\x1b', '\n']), "{note:?}");
        // The SDK debug-escapes an undecodable gateway body into the message.
        let gateway = format!("{:?}", "gateway failure\napi_key=probe-gateway-secret");
        let note = api_error_note(&status(502, "Failed to parse error data", &gateway));
        assert!(!note.contains("probe-gateway-secret"), "{note:?}");
        assert!(!note.contains("gateway failure"), "{note:?}");
        assert!(note.contains("body omitted"), "{note:?}");
        assert_eq!(api_error_note(&status(404, "NotFound", "")), "HTTP 404");
    }

    fn object(uid: &str, version: &str) -> Value {
        json!({"apiVersion":"aiperf.nvidia.com/v1alpha1","kind":"AIPerfJob",
            "metadata":{"name":"job","namespace":"bench","uid":uid,"resourceVersion":version},
            "spec":{},"status":{"phase":"Running"}})
    }
    fn failure(code: u16) -> Value {
        json!({"apiVersion":"v1","kind":"Status","status":"Failure","code":code,"message":"refused"})
    }
    type Calls = Arc<Mutex<Vec<(String, Value)>>>;
    fn api(script: Vec<(&'static str, u16, Value)>) -> (Api<DynamicObject>, Calls) {
        let script = Arc::new(Mutex::new(VecDeque::from(script)));
        let calls = Arc::new(Mutex::new(Vec::new()));
        let recorded = calls.clone();
        let observed = Arc::new(Mutex::new(Value::Null));
        let service = tower::service_fn(move |request: http::Request<kube::client::Body>| {
            let script = script.clone();
            let calls = recorded.clone();
            let observed = observed.clone();
            async move {
                let method = request.method().to_string();
                let body = request.into_body().collect().await.unwrap().to_bytes();
                let body = if body.is_empty() {
                    Value::Null
                } else {
                    serde_json::from_slice(&body).unwrap()
                };
                calls.lock().unwrap().push((method.clone(), body.clone()));
                let (expected, code, mut value) = script
                    .lock()
                    .unwrap()
                    .pop_front()
                    .expect("unexpected request");
                assert_eq!(method, expected);
                if method == "GET" && code == 200 {
                    *observed.lock().unwrap() = value.clone();
                }
                if method == "PATCH" {
                    let mut applied = observed.lock().unwrap().clone();
                    if body.is_array() {
                        let ops: json_patch::Patch = serde_json::from_value(body).unwrap();
                        // Enforce JSON Patch parent/member existence and UID/RV
                        // tests, including requests whose response is lost.
                        json_patch::patch(&mut applied, &ops)
                            .expect("the fake enforces actual patch semantics");
                    } else {
                        assert_eq!(body["metadata"]["uid"], applied["metadata"]["uid"]);
                        assert_eq!(
                            body["metadata"]["resourceVersion"],
                            applied["metadata"]["resourceVersion"]
                        );
                        json_patch::merge(&mut applied, &body);
                    }
                    if code == 200 {
                        applied["metadata"]["resourceVersion"] =
                            value["metadata"]["resourceVersion"].clone();
                        *observed.lock().unwrap() = applied.clone();
                        value = applied;
                    }
                }
                if code == 0 {
                    return Err(std::io::Error::other("response lost"));
                }
                Ok(http::Response::builder()
                    .status(code)
                    .body(kube::client::Body::from(value.to_string().into_bytes()))
                    .unwrap())
            }
        });
        (
            Api::namespaced_with(
                Client::new(service, "bench"),
                "bench",
                &resource("AIPerfJob"),
            ),
            calls,
        )
    }

    #[tokio::test]
    async fn replacement_is_never_cancelled_or_deleted() {
        for cancel in [false, true] {
            let (api, calls) = api(vec![("GET", 200, object("new-uid", "2"))]);
            let original = serde_json::from_value(object("old-uid", "1")).unwrap();
            let outcome = if cancel {
                cancel_observed_async(&api, &original).await
            } else {
                delete_observed_async(&api, &original, false).await
            }
            .unwrap();
            assert!(matches!(outcome, MutationOutcome::Replaced));
            assert_eq!(calls.lock().unwrap().len(), 1);
        }
    }

    #[tokio::test]
    async fn deletes_classify_404_409_and_never_fall_back_to_name_only() {
        for code in [404, 409] {
            for replacement in [false, true] {
                let mut script = vec![
                    ("GET", 200, object("old-uid", "1")),
                    ("DELETE", code, failure(code)),
                ];
                if code == 409 {
                    script.push((
                        "GET",
                        200,
                        object(if replacement { "new-uid" } else { "old-uid" }, "2"),
                    ));
                }
                let (api, calls) = api(script);
                let outcome = delete_observed_async(
                    &api,
                    &serde_json::from_value(object("old-uid", "1")).unwrap(),
                    false,
                )
                .await
                .unwrap();
                assert!(matches!(
                    (code, replacement, outcome),
                    (404, _, MutationOutcome::Gone)
                        | (409, true, MutationOutcome::Replaced)
                        | (409, false, MutationOutcome::Conflict)
                ));
                let calls = calls.lock().unwrap();
                let deletes = calls
                    .iter()
                    .filter(|(method, _)| method == "DELETE")
                    .collect::<Vec<_>>();
                assert_eq!(deletes.len(), 1);
                assert_eq!(
                    deletes[0].1["preconditions"],
                    json!({"uid":"old-uid","resourceVersion":"1"})
                );
            }
        }
    }

    #[tokio::test]
    async fn cancellation_conflict_reobserves_and_rebases_uid_and_version_every_attempt() {
        let mut applied = object("uid", "3");
        applied["spec"]["cancel"] = json!(true);
        let (api, calls) = api(vec![
            ("GET", 200, object("uid", "1")),
            ("PATCH", 409, failure(409)),
            ("GET", 200, object("uid", "2")),
            ("PATCH", 200, applied),
        ]);
        assert!(matches!(
            cancel_observed_async(&api, &serde_json::from_value(object("uid", "1")).unwrap())
                .await
                .unwrap(),
            MutationOutcome::Applied(_)
        ));
        let calls = calls.lock().unwrap();
        let patches = calls
            .iter()
            .filter(|(method, _)| method == "PATCH")
            .collect::<Vec<_>>();
        assert_eq!(patches.len(), 2);
        for (index, patch) in patches.iter().enumerate() {
            assert_eq!(
                patch.1[0],
                json!({"op":"test","path":"/metadata/uid","value":"uid"})
            );
            assert_eq!(
                patch.1[1],
                json!({"op":"test","path":"/metadata/resourceVersion","value":(index+1).to_string()})
            );
            assert_eq!(patch.1[2]["path"], "/spec/cancel");
        }
    }

    #[tokio::test]
    async fn lost_patch_response_is_observed_not_replayed() {
        let mut applied = object("uid", "2");
        applied["spec"]["cancel"] = json!(true);
        let (api, calls) = api(vec![
            ("GET", 200, object("uid", "1")),
            ("PATCH", 0, Value::Null),
            ("GET", 200, applied),
        ]);
        assert!(matches!(
            cancel_observed_async(&api, &serde_json::from_value(object("uid", "1")).unwrap())
                .await
                .unwrap(),
            MutationOutcome::Applied(_)
        ));
        assert_eq!(
            calls
                .lock()
                .unwrap()
                .iter()
                .filter(|(method, _)| method == "PATCH")
                .count(),
            1
        );
    }

    #[tokio::test]
    async fn terminal_selection_is_not_rebased_over_concurrent_version_changes() {
        let (api, calls) = api(vec![("GET", 200, object("uid", "2"))]);
        assert!(matches!(
            delete_observed_async(
                &api,
                &serde_json::from_value(object("uid", "1")).unwrap(),
                false
            )
            .await
            .unwrap(),
            MutationOutcome::Conflict
        ));
        assert_eq!(calls.lock().unwrap().len(), 1);
    }
    #[tokio::test]
    async fn acknowledged_cancel_allows_delete_to_rebase_reactive_status_without_adopting_replacement()
     {
        for replaced in [false, true] {
            let mut script = vec![(
                "GET",
                200,
                object(if replaced { "replacement" } else { "uid" }, "3"),
            )];
            if !replaced {
                script.push((
                    "DELETE",
                    200,
                    json!({"apiVersion":"v1","kind":"Status","status":"Success"}),
                ));
            }
            let (api, calls) = api(script);
            let outcome = delete_observed_async(
                &api,
                &serde_json::from_value(object("uid", "2")).unwrap(),
                true,
            )
            .await
            .unwrap();
            assert_eq!(matches!(outcome, MutationOutcome::Applied(_)), !replaced);
            if !replaced {
                assert_eq!(
                    calls.lock().unwrap()[1].1["preconditions"],
                    json!({"uid":"uid","resourceVersion":"3"})
                );
            }
        }
    }

    #[tokio::test]
    async fn ambiguous_delete_observes_but_does_not_credit_or_replay_removal() {
        let (api, calls) = api(vec![
            ("GET", 200, object("uid", "1")),
            ("DELETE", 0, Value::Null),
            ("GET", 404, failure(404)),
        ]);
        assert!(matches!(
            delete_observed_async(
                &api,
                &serde_json::from_value(object("uid", "1")).unwrap(),
                false
            )
            .await
            .unwrap(),
            MutationOutcome::Gone
        ));
        assert_eq!(
            calls
                .lock()
                .unwrap()
                .iter()
                .filter(|(method, _)| method == "DELETE")
                .count(),
            1
        );
    }
    #[tokio::test]
    async fn status_computation_never_adopts_a_newer_version_or_replacement() {
        for uid in ["uid", "replacement"] {
            let (api, calls) = api(vec![("GET", 200, object(uid, "2"))]);
            let result = replace_status_with_api(
                &api,
                "AIPerfJob",
                "job",
                "uid",
                "1",
                json!({"phase":"Initializing"}),
            )
            .await;
            assert!(result.is_err());
            if uid == "uid" {
                assert!(result.unwrap_err().is::<StatusWriteConflict>());
            }
            assert_eq!(calls.lock().unwrap().len(), 1);
        }
    }

    #[tokio::test]
    async fn status_write_failure_never_replays_a_computed_payload() {
        for code in [0, 409, 503] {
            let (api, calls) = api(vec![
                ("GET", 200, object("uid", "1")),
                (
                    "PATCH",
                    code,
                    if code == 0 {
                        Value::Null
                    } else {
                        failure(code)
                    },
                ),
            ]);
            let result = replace_status_with_api(
                &api,
                "AIPerfJob",
                "job",
                "uid",
                "1",
                json!({"phase":"Initializing"}),
            )
            .await;
            assert!(result.is_err());
            if code == 409 {
                assert!(result.unwrap_err().is::<StatusWriteConflict>());
            }
            assert_eq!(
                calls.lock().unwrap().len(),
                2,
                "only the reconcile owner may observe and recompute after a failed write"
            );
        }
    }

    #[tokio::test]
    async fn frozen_status_merge_preserves_foreign_fields_and_recursive_null_semantics() {
        let mut live = object("uid", "1");
        live["status"] = json!({"foreign":true,"parent":{"only":"old"},"remove":"old"});
        let (api, calls) = api(vec![
            ("GET", 200, live.clone()),
            ("PATCH", 200, object("uid", "2")),
        ]);
        let version = replace_status_with_api(
            &api,
            "AIPerfJob",
            "job",
            "uid",
            "1",
            json!({"parent":{"only":null},"newParent":{"absent":null},"empty":{},"remove":null}),
        )
        .await
        .unwrap();
        assert_eq!(version, "2");
        let calls = calls.lock().unwrap();
        let patch = &calls[1].1;
        assert_eq!(
            patch["metadata"],
            json!({"uid":"uid","resourceVersion":"1"})
        );
        json_patch::merge(&mut live, patch);
        assert_eq!(
            live["status"],
            json!({"foreign":true,"parent":{},"newParent":{},"empty":{}})
        );
    }

    #[tokio::test]
    async fn frozen_aggregate_retains_explicit_null_and_foreign_live_fields() {
        let mut live = object("uid", "1");
        live["status"] =
            json!({"foreign":true,"currentChildRef":{"name":"old"},"confidence":{"stale":true}});
        let (api, calls) = api(vec![
            ("GET", 200, live.clone()),
            ("PATCH", 200, object("uid", "2")),
        ]);
        let version = publish_sweep_aggregate_status_with_api(
            &api,
            "job",
            "uid",
            "1",
            json!({"currentChildRef":null,"confidence":{"fresh":true}}),
        )
        .await
        .unwrap();
        assert_eq!(version.as_deref(), Some("2"));
        let calls = calls.lock().unwrap();
        let operations: json_patch::Patch = serde_json::from_value(calls[1].1.clone()).unwrap();
        json_patch::patch(&mut live, &operations).unwrap();
        assert_eq!(
            live["status"],
            json!({"foreign":true,"currentChildRef":null,"confidence":{"fresh":true}})
        );
        let mut newer = object("uid", "3");
        assert!(json_patch::patch(&mut newer, &operations).is_err());
    }
}
