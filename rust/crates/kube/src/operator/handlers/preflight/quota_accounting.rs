// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Idempotent ResourceQuota accounting for an already-admitted AIPerfJob.
//!
//! The namespace quota's `used` snapshot already contains incumbent Pods.
//! Immutable owner UIDs identify the same incarnation through JobSet and Jobs;
//! JobSet role/replica labels then bind each Job to one rendered Pod slot.
//! An occupied slot represents its planned demand, so actual resources in one
//! incumbent cannot erase demand belonging to another replica.

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use aiperf_core::clock::{Clock, UtcMonotonicAnchor};
use aiperf_core::kubernetes_contracts::{
    quantity::{self, Quantity},
    quota::{
        ContainerResourceDemand, PodDemandError, PodResourceGeometry, ResourceDemand,
        pod_resource_demand,
    },
    vocabulary::{cr, jobset_labels},
};
use k8s_openapi::api::batch::v1::Job;
use k8s_openapi::api::core::v1::{
    Container, Pod, PodSpec, ResourceQuotaSpec, ResourceRequirements,
};
use k8s_openapi::apimachinery::pkg::apis::meta::v1::OwnerReference;
use kube::api::ListParams;
use serde_json::Value;

use crate::operator::handlers::preflight::checker::{custom_resource, namespaced_custom_api};
use crate::operator::objects::jobset::JOBSET_API_VERSION;
use crate::operator::objects::resource_quota::{format_cpu, format_memory};

/// Exact compute and object-count charges. Terminal/grace-expired Pods retain
/// only `stored_pods`; compute incumbents also carry requests, limits, and `pods`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct QuotaCharges {
    requests: ResourceDemand,
    limits: ResourceDemand,
    pods: i64,
    stored_pods: i64,
}

impl QuotaCharges {
    fn checked_add(self, other: Self) -> Option<Self> {
        Some(Self {
            requests: self.requests.checked_add(other.requests)?,
            limits: self.limits.checked_add(other.limits)?,
            pods: self.pods.checked_add(other.pods)?,
            stored_pods: self.stored_pods.checked_add(other.stored_pods)?,
        })
    }

    fn checked_mul(self, replicas: i64) -> Option<Self> {
        Some(Self {
            requests: self.requests.checked_mul(replicas)?,
            limits: self.limits.checked_mul(replicas)?,
            pods: self.pods.checked_mul(replicas)?,
            stored_pods: self.stored_pods.checked_mul(replicas)?,
        })
    }

    /// Occupied slots represent planned demand independently of admission
    /// mutation. A retryable terminal object stays stored but deducts neither
    /// anticipated create; a nonretryable terminal object creates nothing more.
    /// Grace-expiry replacement timing is uncertain for compute dimensions,
    /// while its additional stored object remains independently chargeable.
    fn represented(
        self,
        planned_slot: Self,
        replacement_required: bool,
        grace_expired_replacement: bool,
        job_terminal: bool,
    ) -> Self {
        if job_terminal {
            return planned_slot;
        }
        if self.pods > 0 || (self.stored_pods > 0 && !replacement_required) {
            return planned_slot;
        }
        if grace_expired_replacement {
            return Self {
                requests: planned_slot.requests,
                limits: planned_slot.limits,
                pods: planned_slot.pods,
                stored_pods: 0,
            };
        }
        Self::default()
    }

    fn remaining(self, existing: Self) -> Option<Self> {
        Some(Self {
            requests: self.requests.remaining(existing.requests)?,
            limits: self.limits.remaining(existing.limits)?,
            pods: (self.pods - existing.pods).max(0),
            stored_pods: (self.stored_pods - existing.stored_pods).max(0),
        })
    }
}

/// Identity-bearing planned and incumbent state for one admission attempt.
#[derive(PartialEq)]
pub(crate) struct QuotaAccounting {
    planned: PlannedWorkload,
    scope: PodScopeFacts,
    existing: QuotaCharges,
    charged: QuotaCharges,
    jobset_uid: Option<String>,
    jobs: BTreeMap<(String, i64), String>,
    incumbent_slots: BTreeMap<(String, i64), IncumbentSlot>,
    has_grace_expired_pod: bool,
}

/// Why exact incumbent accounting or quota evaluation is unavailable.
#[derive(Debug, thiserror::Error)]
pub(crate) enum ExistingQuotaError {
    /// The apiserver returned a classified status without a raw response body.
    #[error("existing workload {resource} read returned HTTP {code}")]
    ApiStatus {
        /// Ownership/resource read stage.
        resource: &'static str,
        /// HTTP status code.
        code: u16,
    },
    /// Transport or decoding prevented the named read.
    #[error("existing workload {resource} read failed")]
    Read {
        /// Ownership/resource read stage.
        resource: &'static str,
    },
    /// Required ownership, rendered geometry, or exact arithmetic is invalid.
    #[error("existing workload data is invalid: {0}")]
    InvalidData(&'static str),
    /// A quantity selected for planning or deduction is invalid.
    #[error("existing workload has an invalid {kind} quantity")]
    InvalidQuantity {
        /// Resource dimension; the raw value is deliberately not propagated.
        kind: &'static str,
    },
    /// The quota snapshot cannot contain the proposed incumbent deduction.
    #[error("ResourceQuota {dimension} snapshot does not cover verified incumbent charges")]
    Snapshot {
        /// Dimension whose `used` value is stale or incompatible.
        dimension: &'static str,
    },
    /// Scoped quota usage cannot be mapped to this benchmark's planned Pods.
    #[error("ResourceQuota scope matching is unevaluable for this workload")]
    Scoped,
    /// Current usage exceeds the quota but this admission needs nothing new.
    #[error("ResourceQuota {dimension} usage exceeds its hard limit but no new demand remains")]
    Overcommitted {
        /// Dimension already over its hard limit.
        dimension: &'static str,
    },
    /// Owned planning/incumbent data changed across the quota read.
    #[error("workload inventory changed while the ResourceQuota snapshot was read")]
    SnapshotChanged,
}

/// Convert a Kubernetes read error into a sanitized actionable category.
fn read_error(resource: &'static str, error: kube::Error) -> ExistingQuotaError {
    match error {
        kube::Error::Api(response) => ExistingQuotaError::ApiStatus {
            resource,
            code: response.code,
        },
        _ => ExistingQuotaError::Read { resource },
    }
}

/// Whether `owner` is the exact controlling reference for one object identity.
fn controls(owner: &OwnerReference, api_version: &str, kind: &str, name: &str, uid: &str) -> bool {
    owner.controller == Some(true)
        && owner.api_version == api_version
        && owner.kind == kind
        && owner.name == name
        && owner.uid == uid
}

/// Extract the rendered JobSet's AIPerfJob owner and the JobSet name.
fn planned_owner(jobset: &Value) -> Option<(&str, &str, &str)> {
    let jobset_name = jobset.pointer("/metadata/name")?.as_str()?;
    let owners = jobset.pointer("/metadata/ownerReferences")?.as_array()?;
    let api_version = format!("{}/{}", cr::GROUP, cr::VERSION);
    owners.iter().find_map(|owner| {
        (owner["apiVersion"] == api_version
            && owner["kind"] == cr::JOB_KIND
            && owner["controller"] == true)
            .then(|| Some((jobset_name, owner["name"].as_str()?, owner["uid"].as_str()?)))?
    })
}

/// Apply Kubernetes' planned request-from-limit default before admission.
fn default_undeclared_requests(resources: &mut ResourceRequirements) {
    let Some(limits) = resources.limits.as_ref() else {
        return;
    };
    let requests = resources.requests.get_or_insert_with(Default::default);
    for resource in ["cpu", "memory"] {
        if !requests.contains_key(resource)
            && let Some(limit) = limits.get(resource)
        {
            requests.insert(resource.to_owned(), limit.clone());
        }
    }
}

/// Apply the planned explicit-request lower bound to undeclared limits.
fn default_undeclared_limits(resources: &mut ResourceRequirements) {
    let Some(requests) = resources.requests.as_ref() else {
        return;
    };
    let limits = resources.limits.get_or_insert_with(Default::default);
    for resource in ["cpu", "memory"] {
        if !limits.contains_key(resource)
            && let Some(request) = requests.get(resource)
        {
            limits.insert(resource.to_owned(), request.clone());
        }
    }
}

/// Translate one typed container to the core-owned neutral demand values.
fn container_demand(
    container: &Container,
    limits: bool,
) -> Result<ResourceDemand, ExistingQuotaError> {
    let quantities = container.resources.as_ref().and_then(|resources| {
        if limits {
            resources.limits.as_ref()
        } else {
            resources.requests.as_ref()
        }
    });
    let amount = |resource: &str, kind: &'static str| {
        quantities.and_then(|values| values.get(resource)).map_or(
            Ok(Quantity::zero()),
            |quantity| {
                quantity::parse(&quantity.0)
                    .filter(|value| !value.is_negative())
                    .ok_or(ExistingQuotaError::InvalidQuantity { kind })
            },
        )
    };
    Ok(ResourceDemand {
        cpu: amount("cpu", "CPU")?,
        memory_bytes: amount("memory", "memory")?,
    })
}

/// Translate a typed Pod spec without moving Kubernetes API types into core.
fn pod_geometry(spec: &PodSpec) -> Result<PodResourceGeometry, ExistingQuotaError> {
    let translate_container = |container: &Container| {
        Ok(ContainerResourceDemand {
            requests: container_demand(container, false)?,
            limits: container_demand(container, true)?,
        })
    };
    let mut geometry = PodResourceGeometry {
        has_init_container_restart_policy: spec.init_containers.as_ref().is_some_and(
            |containers| {
                containers
                    .iter()
                    .any(|container| container.restart_policy.is_some())
            },
        ),
        ..Default::default()
    };
    for container in &spec.containers {
        geometry.containers.push(translate_container(container)?);
    }
    for container in spec.init_containers.as_deref().unwrap_or_default() {
        geometry
            .init_containers
            .push(translate_container(container)?);
    }
    let overhead = |resource: &str, kind: &'static str| {
        spec.overhead
            .as_ref()
            .and_then(|values| values.get(resource))
            .map_or(Ok(Quantity::zero()), |quantity| {
                quantity::parse(&quantity.0)
                    .filter(|value| !value.is_negative())
                    .ok_or(ExistingQuotaError::InvalidQuantity { kind })
            })
    };
    geometry.overhead = ResourceDemand {
        cpu: overhead("cpu", "CPU")?,
        memory_bytes: overhead("memory", "memory")?,
    };
    Ok(geometry)
}

/// Whether a Pod contributes compute quota at the observed instant.
fn has_compute_charge(pod: &Pod, now_utc_ns: Option<i64>) -> Result<bool, ExistingQuotaError> {
    if matches!(
        pod.status
            .as_ref()
            .and_then(|status| status.phase.as_deref()),
        Some("Succeeded" | "Failed")
    ) {
        return Ok(false);
    }
    let Some(deletion) = pod.metadata.deletion_timestamp.as_ref() else {
        return Ok(true);
    };
    let Some(grace) = pod.metadata.deletion_grace_period_seconds else {
        // Kubernetes expires compute only when both deletion fields are present.
        return Ok(true);
    };
    if grace < 0 {
        return Err(ExistingQuotaError::InvalidData(
            "owned Pod deletion grace is invalid",
        ));
    }
    let deleted_ns = deletion
        .0
        .timestamp_nanos_opt()
        .ok_or(ExistingQuotaError::InvalidData(
            "owned Pod deletion timestamp is invalid",
        ))?;
    let grace_ns = grace
        .checked_mul(1_000_000_000)
        .ok_or(ExistingQuotaError::InvalidData(
            "owned Pod deletion grace overflows",
        ))?;
    let expires_ns = deleted_ns
        .checked_add(grace_ns)
        .ok_or(ExistingQuotaError::InvalidData(
            "owned Pod deletion expiry overflows",
        ))?;
    let now_utc_ns = now_utc_ns.ok_or(ExistingQuotaError::InvalidData(
        "Pod deletion expiry requires a UTC clock anchor",
    ))?;
    Ok(now_utc_ns <= expires_ns)
}

/// Return one incumbent compute-charged Pod's effective resource charges.
fn pod_charges(pod: &Pod) -> Result<QuotaCharges, ExistingQuotaError> {
    let spec = pod
        .spec
        .as_ref()
        .ok_or(ExistingQuotaError::InvalidData("owned Pod spec is missing"))?;
    let geometry = pod_geometry(spec)?;
    let demand = pod_resource_demand(&geometry).map_err(|error| match error {
        PodDemandError::RestartableInitContainer => ExistingQuotaError::InvalidData(
            "init-container restart-policy quota demand is unsupported",
        ),
        PodDemandError::Arithmetic => {
            ExistingQuotaError::InvalidData("resource arithmetic overflow")
        }
    })?;
    Ok(QuotaCharges {
        requests: demand.requests,
        limits: demand.limits,
        pods: 1,
        stored_pods: 0,
    })
}

/// Normalize Kubernetes-valid JSON numbers before k8s-openapi's string-only
/// Quantity decoder. Other JSON types remain untouched and fail typed decoding.
fn normalize_numeric_quantities(value: &mut Value) {
    fn normalize_map(values: &mut serde_json::Map<String, Value>) {
        for value in values.values_mut() {
            if value.is_number() {
                *value = Value::String(value.to_string());
            }
        }
    }

    for key in ["containers", "initContainers"] {
        let Some(containers) = value.get_mut(key).and_then(Value::as_array_mut) else {
            continue;
        };
        for container in containers {
            for kind in ["requests", "limits"] {
                if let Some(resources) = container
                    .get_mut("resources")
                    .and_then(|resources| resources.get_mut(kind))
                    .and_then(Value::as_object_mut)
                {
                    normalize_map(resources);
                }
            }
        }
    }
    if let Some(overhead) = value.get_mut("overhead").and_then(Value::as_object_mut) {
        normalize_map(overhead);
    }
}

/// Parse one rendered Pod spec and apply the planned request-sized limit bound.
fn planned_pod_demand(replicated: &Value) -> Result<QuotaCharges, ExistingQuotaError> {
    let mut value = replicated
        .pointer("/template/spec/template/spec")
        .cloned()
        .ok_or(ExistingQuotaError::InvalidData(
            "JobSet Pod spec is missing",
        ))?;
    normalize_numeric_quantities(&mut value);
    let mut spec: PodSpec = serde_json::from_value(value)
        .map_err(|_| ExistingQuotaError::InvalidData("JobSet Pod spec is invalid"))?;
    // A LimitRange cannot default below the explicit request. Preserve the
    // established request-sized lower bound for every undeclared limit.
    for container in spec
        .containers
        .iter_mut()
        .chain(spec.init_containers.iter_mut().flatten())
    {
        if let Some(resources) = container.resources.as_mut() {
            default_undeclared_requests(resources);
            default_undeclared_limits(resources);
        }
    }
    let geometry = pod_geometry(&spec)?;
    let demand = pod_resource_demand(&geometry).map_err(|error| match error {
        PodDemandError::RestartableInitContainer => ExistingQuotaError::InvalidData(
            "init-container restart-policy quota demand is unsupported",
        ),
        PodDemandError::Arithmetic => {
            ExistingQuotaError::InvalidData("planned resource arithmetic overflow")
        }
    })?;
    Ok(QuotaCharges {
        requests: demand.requests,
        limits: demand.limits,
        pods: 1,
        stored_pods: 1,
    })
}

/// Rendered demand for one replicated-Job role.
#[derive(PartialEq)]
struct PlannedRole {
    replicas: i64,
    charges: QuotaCharges,
}

/// Total demand plus the exact per-role/replica slots available for deduction.
#[derive(PartialEq)]
struct PlannedWorkload {
    total: QuotaCharges,
    roles: BTreeMap<String, PlannedRole>,
}

/// Actual charges and immutable Pod identities for one rendered slot.
#[derive(Default, PartialEq)]
struct IncumbentSlot {
    charges: QuotaCharges,
    pod_uids: BTreeSet<String>,
    replacement_required: bool,
    has_grace_expired_replacement: bool,
    has_succeeded_pod: bool,
    job_terminal: bool,
}

/// Read planned charges from the actual rendered JobSet, not reconstructed
/// environment defaults. Replicas default to one, matching the JobSet CRD.
fn planned_workload(jobset: &Value) -> Result<PlannedWorkload, ExistingQuotaError> {
    let replicated_jobs = jobset
        .pointer("/spec/replicatedJobs")
        .and_then(Value::as_array)
        .ok_or(ExistingQuotaError::InvalidData(
            "JobSet replicatedJobs are missing",
        ))?;
    let mut total = QuotaCharges::default();
    let mut roles = BTreeMap::new();
    for replicated in replicated_jobs {
        let name = replicated
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
            .ok_or(ExistingQuotaError::InvalidData(
                "JobSet role name is missing",
            ))?;
        let replicas = replicated
            .get("replicas")
            .and_then(Value::as_i64)
            .unwrap_or(1);
        if replicas < 0 {
            return Err(ExistingQuotaError::InvalidData(
                "JobSet replicas are negative",
            ));
        }
        let charges = planned_pod_demand(replicated)?;
        total =
            total
                .checked_add(charges.checked_mul(replicas).ok_or(
                    ExistingQuotaError::InvalidData("planned replica arithmetic overflow"),
                )?)
                .ok_or(ExistingQuotaError::InvalidData(
                    "planned resource arithmetic overflow",
                ))?;
        let role = PlannedRole { replicas, charges };
        if roles.insert(name.to_owned(), role).is_some() {
            return Err(ExistingQuotaError::InvalidData(
                "JobSet role names are duplicated",
            ));
        }
    }
    Ok(PlannedWorkload { total, roles })
}

/// Whether one rendered role has only zero requests and limits across regular
/// and init containers. Invalid resource data makes its QoS unknown.
fn manifest_best_effort(replicated: &Value) -> Option<bool> {
    for container_kind in ["containers", "initContainers"] {
        let containers = match replicated
            .pointer(&format!("/template/spec/template/spec/{container_kind}"))
            .and_then(Value::as_array)
        {
            Some(containers) => containers.as_slice(),
            None if container_kind == "initContainers" => &[],
            None => return None,
        };
        for container in containers {
            for dimension in ["requests", "limits"] {
                let Some(quantities) = container
                    .pointer(&format!("/resources/{dimension}"))
                    .and_then(Value::as_object)
                else {
                    continue;
                };
                for (resource, parse) in [
                    ("cpu", quantity::cpu as fn(&str) -> Option<Quantity>),
                    (
                        "memory",
                        quantity::memory_bytes as fn(&str) -> Option<Quantity>,
                    ),
                ] {
                    if let Some(quantity) = quantities.get(resource) {
                        let text = match quantity {
                            Value::String(text) => text.clone(),
                            Value::Number(number) => number.to_string(),
                            _ => return None,
                        };
                        if !parse(&text)?.is_zero() {
                            return Some(false);
                        }
                    }
                }
            }
        }
    }
    Some(true)
}

/// Planned Pod facts needed to decide Kubernetes quota scopes.
#[derive(PartialEq)]
struct PodScopeFacts {
    best_effort: Option<bool>,
    terminating: Option<bool>,
    priority_class: Option<Option<String>>,
}

impl PodScopeFacts {
    /// Facts that cannot be established without guessing admission behavior.
    fn unknown() -> Self {
        Self {
            best_effort: None,
            terminating: None,
            priority_class: None,
        }
    }
}

/// Compute scope facts from the exact live/rendered plan. Conflicting or
/// malformed role fields make scope matching unknown, never a guessed pass.
fn pod_scope_facts(jobset: &Value) -> Option<PodScopeFacts> {
    let replicated_jobs = jobset.pointer("/spec/replicatedJobs")?.as_array()?;
    let mut best_effort = None;
    let mut mixed_qos = false;
    let mut deadline_seconds = None;
    let mut mixed_deadline = false;
    let mut priority_class = None;
    let mut mixed_priority = false;
    let mut saw_defaultable_priority = false;
    for replicated in replicated_jobs {
        if replicated
            .get("replicas")
            .and_then(Value::as_i64)
            .unwrap_or(1)
            > 0
        {
            let current_qos = manifest_best_effort(replicated)?;
            match best_effort {
                Some(previous) if previous != current_qos => mixed_qos = true,
                None => best_effort = Some(current_qos),
                _ => {}
            }
            if current_qos {
                // Absent or zero-valued resources do not prove BestEffort:
                // LimitRange can fill absent values, and other mutating
                // admission can change declared values.
                mixed_qos = true;
            }
        }
        let pod_deadline = replicated
            .pointer("/template/spec/template/spec/activeDeadlineSeconds")
            .map(|deadline| deadline.as_i64().filter(|seconds| *seconds >= 0));
        let job_deadline = replicated
            .pointer("/template/spec/activeDeadlineSeconds")
            .map(|deadline| deadline.as_i64().filter(|seconds| *seconds > 0));
        let current_deadline = match (pod_deadline, job_deadline) {
            // PodSpec presence is authoritative even when a separate Job
            // timer differs; the Job timer cannot negate the Pod property.
            (Some(pod), _) => Some(pod?),
            (None, None) => None,
            // Job-level propagation is not a reliable PodSpec match.
            (None, Some(_)) => {
                mixed_deadline = true;
                None
            }
        };
        if deadline_seconds
            .as_ref()
            .is_some_and(|previous: &Option<i64>| previous.is_some() != current_deadline.is_some())
        {
            mixed_deadline = true;
        }
        deadline_seconds = Some(current_deadline);
        let current_priority =
            match replicated.pointer("/template/spec/template/spec/priorityClassName") {
                Some(priority) => Some(
                    priority
                        .as_str()
                        .filter(|priority| !priority.is_empty())
                        .map(str::to_owned)?,
                ),
                None => None,
            };
        if current_priority.is_some() {
            if saw_defaultable_priority {
                mixed_priority = true;
            }
            if priority_class
                .as_ref()
                .is_some_and(|previous| previous != &current_priority)
            {
                mixed_priority = true;
            }
            priority_class = Some(current_priority);
        } else {
            if priority_class.is_some() {
                mixed_priority = true;
            }
            saw_defaultable_priority = true;
        }
    }
    Some(PodScopeFacts {
        best_effort: if mixed_qos { None } else { best_effort },
        terminating: if mixed_deadline {
            None
        } else {
            deadline_seconds.map(|deadline| deadline.is_some())
        },
        priority_class: if mixed_priority { None } else { priority_class },
    })
}

/// Match one named quota scope against the planned Pod facts.
fn scope_name_matches(scope: &str, facts: &PodScopeFacts) -> Option<bool> {
    match scope {
        "BestEffort" => facts.best_effort,
        "NotBestEffort" => facts.best_effort.map(|best_effort| !best_effort),
        "Terminating" => facts.terminating,
        "NotTerminating" => facts.terminating.map(|terminating| !terminating),
        "PriorityClass" => Some(facts.priority_class.as_ref()?.is_some()),
        _ => None,
    }
}

/// Match a ScopeSelector requirement. Only PriorityClass selectors are
/// implemented here; other selector names remain unevaluable.
fn selector_matches(
    requirement: &k8s_openapi::api::core::v1::ScopedResourceSelectorRequirement,
    facts: &PodScopeFacts,
) -> Option<bool> {
    if requirement.scope_name != "PriorityClass" {
        return None;
    }
    let values = requirement.values.as_deref().unwrap_or(&[]);
    let priority = facts.priority_class.as_ref()?.as_ref();
    match requirement.operator.as_str() {
        "In" if !values.is_empty() => {
            Some(priority.is_some_and(|priority| values.contains(priority)))
        }
        "NotIn" if !values.is_empty() => {
            Some(priority.is_none_or(|priority| !values.contains(priority)))
        }
        "Exists" if values.is_empty() => Some(priority.is_some()),
        "DoesNotExist" if values.is_empty() => Some(priority.is_none()),
        _ => None,
    }
}

/// Return whether this quota applies to the planned Pods, or `None` when its
/// scopes cannot be evaluated. Every scope and selector requirement must match.
pub(crate) fn quota_scope_matches(
    spec: &ResourceQuotaSpec,
    accounting: &QuotaAccounting,
) -> Option<bool> {
    let has_scopes = spec
        .scopes
        .as_ref()
        .is_some_and(|scopes| !scopes.is_empty())
        || spec.scope_selector.as_ref().is_some_and(|selector| {
            selector
                .match_expressions
                .as_ref()
                .is_some_and(|requirements| !requirements.is_empty())
        });
    if !has_scopes {
        return Some(true);
    }
    let facts = &accounting.scope;
    let mut unknown = false;
    for scope in spec.scopes.as_deref().unwrap_or(&[]) {
        match scope_name_matches(scope, facts) {
            Some(false) => return Some(false),
            Some(true) => {}
            None => unknown = true,
        }
    }
    if let Some(requirements) = spec
        .scope_selector
        .as_ref()
        .and_then(|selector| selector.match_expressions.as_deref())
    {
        for requirement in requirements {
            match selector_matches(requirement, facts) {
                Some(false) => return Some(false),
                Some(true) => {}
                None => unknown = true,
            }
        }
    }
    (!unknown).then_some(true)
}

/// One owned Job and the rendered slot it represents.
struct OwnedJob {
    uid: String,
    role: String,
    index: i64,
    is_terminal: bool,
    failed_pods: Option<i64>,
    backoff_limit: i64,
    has_unevaluable_replacement_policy: bool,
}

/// Whether this non-compute Pod still has an anticipated replacement create.
fn creates_replacement(
    job: &OwnedJob,
    pod: &Pod,
    has_compute: bool,
) -> Result<bool, ExistingQuotaError> {
    if has_compute || job.is_terminal {
        return Ok(false);
    }
    match pod
        .status
        .as_ref()
        .and_then(|status| status.phase.as_deref())
    {
        Some("Succeeded") => Ok(false),
        Some("Failed") => {
            if job.has_unevaluable_replacement_policy {
                return Err(ExistingQuotaError::InvalidData(
                    "owned Job replacement policy is unevaluable",
                ));
            }
            let failed = job.failed_pods.filter(|failed| *failed > 0).ok_or(
                ExistingQuotaError::InvalidData("owned Job failed-Pod count is missing or invalid"),
            )?;
            Ok(failed <= job.backoff_limit)
        }
        // The Job controller excludes deleting Pods from active accounting,
        // while ResourceQuota usage can lag their grace expiry. Anticipate the
        // stored object and mark its compute replacement timing as uncertain.
        _ => Ok(true),
    }
}

/// Return exact planned and incumbent charges for one create/re-admission.
///
/// Fresh or foreign ownership returns the rendered full demand with zero
/// deductions. A same-incarnation live JobSet supplies the planned geometry;
/// its immutable UID and owned Job UIDs authorize every incumbent deduction.
pub(crate) async fn quota_accounting(
    client: &kube::Client,
    namespace: &str,
    rendered_jobset: &Value,
    clock: &Rc<dyn Clock>,
    utc_anchor: Option<UtcMonotonicAnchor>,
) -> Result<QuotaAccounting, ExistingQuotaError> {
    let rendered_scope = pod_scope_facts(rendered_jobset).unwrap_or_else(PodScopeFacts::unknown);
    let rendered = planned_workload(rendered_jobset)?;
    let Some((jobset_name, parent_name, parent_uid)) = planned_owner(rendered_jobset) else {
        return Ok(QuotaAccounting {
            planned: rendered,
            scope: rendered_scope,
            existing: QuotaCharges::default(),
            charged: QuotaCharges::default(),
            jobset_uid: None,
            jobs: BTreeMap::new(),
            incumbent_slots: BTreeMap::new(),
            has_grace_expired_pod: false,
        });
    };
    let api_version = format!("{}/{}", cr::GROUP, cr::VERSION);
    let resource = custom_resource(
        aiperf_core::kubernetes_contracts::vocabulary::jobset::GROUP,
        aiperf_core::kubernetes_contracts::vocabulary::jobset::VERSION,
        "JobSet",
        aiperf_core::kubernetes_contracts::vocabulary::jobset::PLURAL,
    );
    let jobsets = namespaced_custom_api(client, namespace, &resource);
    let jobset = match jobsets.get(jobset_name).await {
        Ok(jobset) => jobset,
        Err(kube::Error::Api(response)) if response.code == 404 => {
            return Ok(QuotaAccounting {
                planned: rendered,
                scope: rendered_scope,
                existing: QuotaCharges::default(),
                charged: QuotaCharges::default(),
                jobset_uid: None,
                jobs: BTreeMap::new(),
                incumbent_slots: BTreeMap::new(),
                has_grace_expired_pod: false,
            });
        }
        Err(error) => return Err(read_error("JobSet", error)),
    };
    let is_same_incarnation = jobset
        .metadata
        .owner_references
        .as_ref()
        .is_some_and(|owners| {
            owners
                .iter()
                .any(|owner| controls(owner, &api_version, cr::JOB_KIND, parent_name, parent_uid))
        });
    if !is_same_incarnation {
        return Ok(QuotaAccounting {
            planned: rendered,
            scope: rendered_scope,
            existing: QuotaCharges::default(),
            charged: QuotaCharges::default(),
            jobset_uid: None,
            jobs: BTreeMap::new(),
            incumbent_slots: BTreeMap::new(),
            has_grace_expired_pod: false,
        });
    }
    let jobset_uid = jobset
        .metadata
        .uid
        .as_deref()
        .filter(|uid| !uid.is_empty())
        .ok_or(ExistingQuotaError::InvalidData("JobSet UID is missing"))?;
    let jobset_value = serde_json::to_value(&jobset)
        .map_err(|_| ExistingQuotaError::InvalidData("JobSet cannot be decoded"))?;
    let planned = planned_workload(&jobset_value)?;
    let scope = pod_scope_facts(&jobset_value).unwrap_or_else(PodScopeFacts::unknown);

    let jobs = kube::Api::<Job>::namespaced(client.clone(), namespace)
        .list(&ListParams::default())
        .await
        .map_err(|error| read_error("Job", error))?
        .items;
    let mut owned_jobs = BTreeMap::new();
    let mut job_identities = BTreeMap::new();
    for job in jobs {
        let is_owned = job
            .metadata
            .owner_references
            .as_ref()
            .is_some_and(|owners| {
                owners.iter().any(|owner| {
                    controls(owner, JOBSET_API_VERSION, "JobSet", jobset_name, jobset_uid)
                })
            });
        if !is_owned {
            continue;
        }
        let name = job
            .metadata
            .name
            .filter(|name| !name.is_empty())
            .ok_or(ExistingQuotaError::InvalidData("Job name is missing"))?;
        let uid = job
            .metadata
            .uid
            .filter(|uid| !uid.is_empty())
            .ok_or(ExistingQuotaError::InvalidData("Job UID is missing"))?;
        let labels = job
            .metadata
            .labels
            .as_ref()
            .ok_or(ExistingQuotaError::InvalidData(
                "owned Job role/replica labels are missing",
            ))?;
        let role = labels
            .get(jobset_labels::REPLICATED_JOB_NAME)
            .filter(|role| !role.is_empty())
            .ok_or(ExistingQuotaError::InvalidData(
                "owned Job role label is missing",
            ))?
            .clone();
        let index = labels
            .get(jobset_labels::POD_INDEX)
            .and_then(|index| index.parse::<i64>().ok())
            .filter(|index| *index >= 0)
            .ok_or(ExistingQuotaError::InvalidData(
                "owned Job replica index is invalid",
            ))?;
        let planned_role = planned
            .roles
            .get(&role)
            .ok_or(ExistingQuotaError::InvalidData(
                "owned Job has an unknown rendered role",
            ))?;
        if index >= planned_role.replicas {
            return Err(ExistingQuotaError::InvalidData(
                "owned Job replica exceeds the rendered role",
            ));
        }
        if job_identities
            .insert((role.clone(), index), uid.clone())
            .is_some()
        {
            return Err(ExistingQuotaError::InvalidData(
                "owned Job role/replica slots are duplicated",
            ));
        }
        let is_terminal = job.status.as_ref().is_some_and(|status| {
            status.conditions.as_ref().is_some_and(|conditions| {
                conditions.iter().any(|condition| {
                    matches!(
                        condition.type_.as_str(),
                        "Complete" | "Failed" | "FailureTarget" | "SuccessCriteriaMet"
                    ) && condition.status == "True"
                })
            })
        });
        let failed_pods = job
            .status
            .as_ref()
            .and_then(|status| status.failed)
            .map(i64::from);
        let backoff_limit = job
            .spec
            .as_ref()
            .and_then(|spec| spec.backoff_limit)
            .map_or(6, i64::from);
        if backoff_limit < 0 {
            return Err(ExistingQuotaError::InvalidData(
                "owned Job backoffLimit is invalid",
            ));
        }
        let has_unevaluable_replacement_policy = job.spec.as_ref().is_some_and(|spec| {
            spec.pod_failure_policy.is_some()
                || spec.backoff_limit_per_index.is_some()
                || spec.max_failed_indexes.is_some()
                || spec.success_policy.is_some()
                || spec.suspend == Some(true)
        });
        if owned_jobs
            .insert(
                name,
                OwnedJob {
                    uid,
                    role: role.clone(),
                    index,
                    is_terminal,
                    failed_pods,
                    backoff_limit,
                    has_unevaluable_replacement_policy,
                },
            )
            .is_some()
        {
            return Err(ExistingQuotaError::InvalidData(
                "owned Job names are duplicated",
            ));
        }
    }

    let pods = kube::Api::<Pod>::namespaced(client.clone(), namespace)
        .list(&ListParams::default())
        .await
        .map_err(|error| read_error("Pod", error))?
        .items;
    let expiry_required = pods.iter().any(|pod| {
        pod.metadata.deletion_timestamp.is_some()
            && pod.metadata.deletion_grace_period_seconds.is_some()
            && !matches!(
                pod.status
                    .as_ref()
                    .and_then(|status| status.phase.as_deref()),
                Some("Succeeded" | "Failed")
            )
    });
    let now_utc_ns = if expiry_required {
        let anchor = utc_anchor.ok_or(ExistingQuotaError::InvalidData(
            "Pod deletion expiry requires a UTC clock anchor",
        ))?;
        Some(anchor.utc_ns_at(clock.now_ns()).map_err(|_| {
            ExistingQuotaError::InvalidData("UTC clock anchor arithmetic is invalid")
        })?)
    } else {
        None
    };
    let mut incumbent_slots: BTreeMap<(String, i64), IncumbentSlot> = BTreeMap::new();
    for job in owned_jobs.values() {
        let incumbent = incumbent_slots
            .entry((job.role.clone(), job.index))
            .or_default();
        incumbent.job_terminal = job.is_terminal;
    }
    for pod in pods {
        let slot = pod.metadata.owner_references.as_ref().and_then(|owners| {
            owners.iter().find_map(|owner| {
                (owner.controller == Some(true)
                    && owner.api_version == "batch/v1"
                    && owner.kind == "Job")
                    .then(|| owned_jobs.get(&owner.name))
                    .flatten()
                    .filter(|job| job.uid == owner.uid)
                    .map(|job| (job, (job.role.clone(), job.index)))
            })
        });
        if let Some((job, slot)) = slot {
            let uid = pod
                .metadata
                .uid
                .as_deref()
                .filter(|uid| !uid.is_empty())
                .ok_or(ExistingQuotaError::InvalidData("owned Pod UID is missing"))?;
            let mut charges = QuotaCharges {
                stored_pods: 1,
                ..Default::default()
            };
            let has_compute = has_compute_charge(&pod, now_utc_ns)?;
            if has_compute {
                charges = charges.checked_add(pod_charges(&pod)?).ok_or(
                    ExistingQuotaError::InvalidData("incumbent resource arithmetic overflow"),
                )?;
            }
            let is_grace_expired = !has_compute
                && !job.is_terminal
                && !matches!(
                    pod.status
                        .as_ref()
                        .and_then(|status| status.phase.as_deref()),
                    Some("Succeeded" | "Failed")
                );
            let replacement_required = creates_replacement(job, &pod, has_compute)?;
            let incumbent = incumbent_slots.entry(slot).or_default();
            incumbent.has_grace_expired_replacement |= is_grace_expired;
            incumbent.has_succeeded_pod |= matches!(
                pod.status
                    .as_ref()
                    .and_then(|status| status.phase.as_deref()),
                Some("Succeeded")
            );
            incumbent.replacement_required |= replacement_required;
            if !incumbent.pod_uids.insert(uid.to_owned()) {
                return Err(ExistingQuotaError::InvalidData(
                    "owned Pod UIDs are duplicated",
                ));
            }
            incumbent.charges =
                incumbent
                    .charges
                    .checked_add(charges)
                    .ok_or(ExistingQuotaError::InvalidData(
                        "incumbent resource arithmetic overflow",
                    ))?;
        }
    }
    for incumbent in incumbent_slots.values_mut() {
        // Indexed Jobs never replace a succeeded index, even before the Job
        // controller writes its terminal condition. Earlier failed or
        // grace-expired Pods in that slot cannot create replacement demand.
        if incumbent.has_succeeded_pod {
            incumbent.replacement_required = false;
            incumbent.has_grace_expired_replacement = false;
        }
    }

    let mut existing = QuotaCharges::default();
    let mut charged = QuotaCharges::default();
    for ((role, index), incumbent) in &incumbent_slots {
        let charges = incumbent.charges;
        let planned_role = planned
            .roles
            .get(role)
            .ok_or(ExistingQuotaError::InvalidData(
                "incumbent role disappeared from planning",
            ))?;
        if *index >= planned_role.replicas {
            return Err(ExistingQuotaError::InvalidData(
                "incumbent replica disappeared from planning",
            ));
        }
        existing = existing
            .checked_add(charges.represented(
                planned_role.charges,
                incumbent.replacement_required,
                incumbent.has_grace_expired_replacement,
                incumbent.job_terminal,
            ))
            .ok_or(ExistingQuotaError::InvalidData(
                "represented-slot arithmetic overflow",
            ))?;
        charged = charged
            .checked_add(charges)
            .ok_or(ExistingQuotaError::InvalidData(
                "actual incumbent arithmetic overflow",
            ))?;
    }
    Ok(QuotaAccounting {
        planned,
        scope,
        existing,
        charged,
        jobset_uid: Some(jobset_uid.to_owned()),
        jobs: job_identities,
        has_grace_expired_pod: incumbent_slots.values().any(|incumbent| {
            incumbent.charges.pods == 0
                && incumbent.replacement_required
                && incumbent.has_grace_expired_replacement
        }),
        incumbent_slots,
    })
}

/// The display unit for an exact quantity violation.
enum QuantityUnit {
    Cpu,
    Memory,
}

/// One exact quota dimension's evaluation inputs.
struct QuantityDimension<'a> {
    keys: &'a [&'a str],
    required: Quantity,
    incumbent: Quantity,
    parse: fn(&str) -> Option<Quantity>,
    dimension: &'static str,
    unit: QuantityUnit,
}

/// Evaluate one exact CPU/memory request or limit dimension.
fn quantity_violation(
    hard: &BTreeMap<String, String>,
    used: &BTreeMap<String, String>,
    dimension: QuantityDimension<'_>,
) -> Result<Option<String>, ExistingQuotaError> {
    let QuantityDimension {
        keys,
        required,
        incumbent,
        parse,
        dimension,
        unit,
    } = dimension;
    let Some(hard_value) = keys
        .iter()
        .find_map(|key| hard.get(*key).filter(|value| !value.is_empty()))
    else {
        return Ok(None);
    };
    let Some(hard_value) = parse(hard_value) else {
        return Ok(None);
    };
    let used_text = keys
        .iter()
        .find_map(|key| used.get(*key).filter(|value| !value.is_empty()));
    let used_value = match used_text {
        Some(value) => parse(value),
        None => Some(Quantity::zero()),
    };
    if let Some(used_value) = used_value {
        let needed = used_value
            .checked_add(required)
            .ok_or(ExistingQuotaError::InvalidData("quota addition overflow"))?;
        if !required.is_zero()
            && needed
                .checked_gt(hard_value)
                .ok_or(ExistingQuotaError::InvalidData("quota comparison overflow"))?
        {
            let display = match unit {
                QuantityUnit::Cpu => format_cpu(needed.to_f64()),
                QuantityUnit::Memory => format_memory(needed.to_f64() / 1_073_741_824.0),
            };
            let hard_text = keys
                .iter()
                .find_map(|key| hard.get(*key).filter(|value| !value.is_empty()))
                .map_or("", String::as_str);
            return Ok(Some(format!(
                "{dimension} quota: {display} needed vs {hard_text} limit"
            )));
        }
    } else if required
        .checked_gt(hard_value)
        .ok_or(ExistingQuotaError::InvalidData("quota comparison overflow"))?
    {
        // The unrepresented demand alone cannot fit, independently of stale
        // or malformed usage. Report that exact lower bound, not a warning.
        let display = match unit {
            QuantityUnit::Cpu => format_cpu(required.to_f64()),
            QuantityUnit::Memory => format_memory(required.to_f64() / 1_073_741_824.0),
        };
        let hard_text = keys
            .iter()
            .find_map(|key| hard.get(*key).filter(|value| !value.is_empty()))
            .map_or("", String::as_str);
        return Ok(Some(format!(
            "{dimension} quota: {display} needed vs {hard_text} limit"
        )));
    }
    let Some(used_value) = used_value else {
        if incumbent.is_zero() {
            return Ok(None);
        }
        return Err(ExistingQuotaError::Snapshot { dimension });
    };
    if used_value
        .checked_min(incumbent)
        .ok_or(ExistingQuotaError::InvalidData(
            "quota snapshot comparison overflow",
        ))?
        != incumbent
    {
        return Err(ExistingQuotaError::Snapshot { dimension });
    }
    if required.is_zero()
        && used_value
            .checked_gt(hard_value)
            .ok_or(ExistingQuotaError::InvalidData("quota comparison overflow"))?
    {
        return Err(ExistingQuotaError::Overcommitted { dimension });
    }
    Ok(None)
}

/// Genuine violations take precedence over uncertainty, which takes precedence
/// over a pass. The first violation/uncertainty retains diagnostic order.
fn quota_outcome(
    violation: Option<String>,
    uncertainty: Option<ExistingQuotaError>,
) -> Result<Option<String>, ExistingQuotaError> {
    if let Some(violation) = violation {
        return Ok(Some(violation));
    }
    if let Some(uncertainty) = uncertainty {
        return Err(uncertainty);
    }
    Ok(None)
}

/// Evaluate one lifecycle-Pod or stored-object count dimension independently.
fn pod_count_violation(
    hard: &BTreeMap<String, String>,
    used: &BTreeMap<String, String>,
    pod_key: &'static str,
    remaining: i64,
    incumbent: i64,
    violation: &mut Option<String>,
    uncertainty: &mut Option<ExistingQuotaError>,
) {
    let Some(hard_text) = hard.get(pod_key).filter(|value| !value.is_empty()) else {
        return;
    };
    let Some(hard_pods) = quantity::parse(hard_text).and_then(Quantity::to_i64) else {
        return;
    };
    let used_pods = match used.get(pod_key).filter(|value| !value.is_empty()) {
        Some(value) => quantity::parse(value).and_then(Quantity::to_i64),
        None => Some(0),
    };
    if let Some(used_pods) = used_pods {
        if remaining > 0 {
            match used_pods.checked_add(remaining) {
                Some(needed) if needed > hard_pods && violation.is_none() => {
                    *violation = Some(format!(
                        "{pod_key} quota: {needed} total vs {hard_pods} limit"
                    ));
                }
                Some(_) => {}
                None => {
                    if uncertainty.is_none() {
                        *uncertainty = Some(ExistingQuotaError::InvalidData(
                            "ResourceQuota Pod-count arithmetic overflow",
                        ));
                    }
                }
            }
        }
    } else if remaining > hard_pods && violation.is_none() {
        // The unrepresented count alone cannot fit even when usage is malformed.
        *violation = Some(format!(
            "{pod_key} quota: {remaining} total vs {hard_pods} limit"
        ));
    }
    match used_pods {
        Some(used_pods) if used_pods < incumbent => {
            if uncertainty.is_none() {
                *uncertainty = Some(ExistingQuotaError::Snapshot { dimension: pod_key });
            }
        }
        Some(used_pods) if remaining == 0 && used_pods > hard_pods => {
            if uncertainty.is_none() {
                *uncertainty = Some(ExistingQuotaError::Overcommitted { dimension: pod_key });
            }
        }
        Some(_) => {}
        None if incumbent > 0 && uncertainty.is_none() => {
            *uncertainty = Some(ExistingQuotaError::Snapshot { dimension: pod_key });
        }
        None => {}
    }
}

/// Evaluate only demand not already introduced, preserving the established
/// CPU request/limit, memory request/limit, Pod diagnostic order.
pub(crate) fn incremental_quota_violation(
    hard: &BTreeMap<String, String>,
    used: &BTreeMap<String, String>,
    accounting: &QuotaAccounting,
) -> Result<Option<String>, ExistingQuotaError> {
    let remaining = accounting
        .planned
        .total
        .remaining(accounting.existing)
        .ok_or(ExistingQuotaError::InvalidData(
            "remaining demand arithmetic overflow",
        ))?;
    let dimensions = [
        QuantityDimension {
            keys: &["cpu", "requests.cpu"],
            required: remaining.requests.cpu,
            incumbent: accounting.charged.requests.cpu,
            parse: quantity::cpu,
            dimension: "CPU requests",
            unit: QuantityUnit::Cpu,
        },
        QuantityDimension {
            keys: &["limits.cpu"],
            required: remaining.limits.cpu,
            incumbent: accounting.charged.limits.cpu,
            parse: quantity::cpu,
            dimension: "CPU limits",
            unit: QuantityUnit::Cpu,
        },
        QuantityDimension {
            keys: &["memory", "requests.memory"],
            required: remaining.requests.memory_bytes,
            incumbent: accounting.charged.requests.memory_bytes,
            parse: quantity::memory_bytes,
            dimension: "memory requests",
            unit: QuantityUnit::Memory,
        },
        QuantityDimension {
            keys: &["limits.memory"],
            required: remaining.limits.memory_bytes,
            incumbent: accounting.charged.limits.memory_bytes,
            parse: quantity::memory_bytes,
            dimension: "memory limits",
            unit: QuantityUnit::Memory,
        },
    ];
    let mut violation = None;
    let mut uncertainty = None;
    for dimension in dimensions {
        match quantity_violation(hard, used, dimension) {
            Ok(Some(found)) => {
                if violation.is_none() {
                    violation = Some(found);
                }
            }
            Ok(None) => {}
            Err(error) => {
                if uncertainty.is_none() {
                    uncertainty = Some(error);
                }
            }
        }
    }

    pod_count_violation(
        hard,
        used,
        "pods",
        remaining.pods,
        accounting.charged.pods,
        &mut violation,
        &mut uncertainty,
    );
    pod_count_violation(
        hard,
        used,
        "count/pods",
        remaining.stored_pods,
        accounting.charged.stored_pods,
        &mut violation,
        &mut uncertainty,
    );
    if accounting.has_grace_expired_pod && uncertainty.is_none() {
        uncertainty = Some(ExistingQuotaError::InvalidData(
            "owned grace-expired Pod replacement timing is unevaluable",
        ));
    }
    quota_outcome(violation, uncertainty)
}

#[cfg(test)]
mod tests {
    use k8s_openapi::api::core::v1::{Container, PodSpec, ResourceRequirements};
    use k8s_openapi::apimachinery::pkg::api::resource::Quantity as KubeQuantity;

    use super::*;

    /// Requests and limits remain exact and occupied slots represent planned demand.
    #[test]
    fn regular_container_charges_and_representation_are_exact() {
        let pod = Pod {
            spec: Some(PodSpec {
                containers: vec![Container {
                    resources: Some(ResourceRequirements {
                        requests: Some(BTreeMap::from([
                            ("cpu".to_owned(), KubeQuantity("500m".to_owned())),
                            ("memory".to_owned(), KubeQuantity("512Mi".to_owned())),
                        ])),
                        limits: Some(BTreeMap::from([
                            ("cpu".to_owned(), KubeQuantity("1".to_owned())),
                            ("memory".to_owned(), KubeQuantity("1Gi".to_owned())),
                        ])),
                        ..Default::default()
                    }),
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        };
        let actual = QuotaCharges {
            stored_pods: 1,
            ..pod_charges(&pod).unwrap()
        };
        let planned = QuotaCharges {
            requests: ResourceDemand {
                cpu: quantity::cpu("100m").unwrap(),
                memory_bytes: quantity::memory_bytes("128Mi").unwrap(),
            },
            limits: ResourceDemand::default(),
            pods: 1,
            stored_pods: 1,
        };
        let represented = actual.represented(planned, false, false, false);
        assert_eq!(represented, planned);
        assert!(
            actual
                .requests
                .cpu
                .checked_gt(represented.requests.cpu)
                .unwrap()
        );

        let mut invalid = pod;
        invalid.spec.as_mut().unwrap().containers[0]
            .resources
            .as_mut()
            .unwrap()
            .requests
            .as_mut()
            .unwrap()
            .insert("cpu".to_owned(), KubeQuantity("NaN".to_owned()));
        assert!(matches!(
            pod_charges(&invalid),
            Err(ExistingQuotaError::InvalidQuantity { kind: "CPU" })
        ));
    }

    /// Kubernetes retains compute at the exact expiry instant and drops it after.
    #[test]
    fn deletion_expiry_instant_matches_kubernetes() {
        use k8s_openapi::apimachinery::pkg::apis::meta::v1::{ObjectMeta, Time};

        const EXPIRES: i64 = 1_700_000_030_000_000_000;
        let deleted = chrono::DateTime::from_timestamp_nanos(EXPIRES - 30_000_000_000);
        let pod = Pod {
            metadata: ObjectMeta {
                deletion_timestamp: Some(Time(deleted)),
                deletion_grace_period_seconds: Some(30),
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(has_compute_charge(&pod, Some(EXPIRES - 1)).unwrap());
        assert!(has_compute_charge(&pod, Some(EXPIRES)).unwrap());
        assert!(!has_compute_charge(&pod, Some(EXPIRES + 1)).unwrap());
    }

    fn map(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect()
    }

    fn resources(cpu: &str, memory: &str) -> ResourceDemand {
        ResourceDemand {
            cpu: quantity::cpu(cpu).unwrap(),
            memory_bytes: quantity::memory_bytes(memory).unwrap(),
        }
    }

    fn accounting(
        planned: QuotaCharges,
        existing: QuotaCharges,
        charged: QuotaCharges,
    ) -> QuotaAccounting {
        QuotaAccounting {
            planned: PlannedWorkload {
                total: planned,
                roles: BTreeMap::new(),
            },
            scope: PodScopeFacts::unknown(),
            existing,
            charged,
            jobset_uid: None,
            jobs: BTreeMap::new(),
            incumbent_slots: BTreeMap::new(),
            has_grace_expired_pod: false,
        }
    }

    fn pod_accounting(planned_pods: i64, charged_pods: i64) -> QuotaAccounting {
        let planned = QuotaCharges {
            pods: planned_pods,
            stored_pods: planned_pods,
            ..Default::default()
        };
        let charged = QuotaCharges {
            pods: charged_pods,
            stored_pods: charged_pods,
            ..Default::default()
        };
        accounting(planned, charged, charged)
    }

    /// Malformed hard values, empty usage, and both malformed-usage lower
    /// bounds retain their exact live-path behavior.
    #[test]
    fn malformed_and_empty_usage_contract() {
        let hard = map(&[("pods", "abc")]);
        assert_eq!(
            incremental_quota_violation(&hard, &BTreeMap::new(), &pod_accounting(2, 0)).unwrap(),
            None
        );
        let hard = map(&[("pods", "1")]);
        let empty_used = map(&[("pods", "")]);
        assert_eq!(
            incremental_quota_violation(&hard, &empty_used, &pod_accounting(2, 0)).unwrap(),
            Some("pods quota: 2 total vs 1 limit".to_owned())
        );
        let malformed_used = map(&[("pods", "abc")]);
        let fitting_hard = map(&[("pods", "2")]);
        assert_eq!(
            incremental_quota_violation(&fitting_hard, &malformed_used, &pod_accounting(1, 0))
                .unwrap(),
            None
        );
        assert_eq!(
            incremental_quota_violation(&hard, &malformed_used, &pod_accounting(2, 0)).unwrap(),
            Some("pods quota: 2 total vs 1 limit".to_owned())
        );
    }

    /// CPU/memory lower bounds, zero-demand overcommit, and exact diagnostics
    /// are pinned on the exact evaluator.
    #[test]
    fn exact_resource_violation_contract() {
        let planned_cpu = QuotaCharges {
            requests: resources("2", "0"),
            ..Default::default()
        };
        let hard = map(&[("requests.cpu", "1")]);
        let used = map(&[("requests.cpu", "abc")]);
        assert_eq!(
            incremental_quota_violation(
                &hard,
                &used,
                &accounting(
                    planned_cpu,
                    QuotaCharges::default(),
                    QuotaCharges::default()
                )
            )
            .unwrap(),
            Some("CPU requests quota: 2.0 needed vs 1 limit".to_owned())
        );

        let planned_memory = QuotaCharges {
            requests: resources("0", "2Gi"),
            ..Default::default()
        };
        let hard = map(&[("requests.memory", "1Gi")]);
        let used = map(&[("requests.memory", "abc")]);
        assert_eq!(
            incremental_quota_violation(
                &hard,
                &used,
                &accounting(
                    planned_memory,
                    QuotaCharges::default(),
                    QuotaCharges::default()
                )
            )
            .unwrap(),
            Some("memory requests quota: 2.0Gi needed vs 1Gi limit".to_owned())
        );

        let occupied = QuotaCharges {
            requests: resources("1", "1Gi"),
            pods: 1,
            ..Default::default()
        };
        let hard = map(&[("requests.cpu", "1")]);
        let used = map(&[("requests.cpu", "2")]);
        assert!(matches!(
            incremental_quota_violation(&hard, &used, &accounting(occupied, occupied, occupied)),
            Err(ExistingQuotaError::Overcommitted {
                dimension: "CPU requests"
            })
        ));

        let planned_limits = QuotaCharges {
            limits: resources("1", "2Gi"),
            ..Default::default()
        };
        let hard = map(&[("limits.cpu", "4"), ("limits.memory", "8Gi")]);
        let used = map(&[("limits.cpu", "3500m"), ("limits.memory", "7Gi")]);
        assert_eq!(
            incremental_quota_violation(
                &hard,
                &used,
                &accounting(
                    planned_limits,
                    QuotaCharges::default(),
                    QuotaCharges::default()
                )
            )
            .unwrap(),
            Some("CPU limits quota: 4.5 needed vs 4 limit".to_owned())
        );
        let hard = map(&[("limits.memory", "8Gi")]);
        let used = map(&[("limits.memory", "7Gi")]);
        assert_eq!(
            incremental_quota_violation(
                &hard,
                &used,
                &accounting(
                    planned_limits,
                    QuotaCharges::default(),
                    QuotaCharges::default()
                )
            )
            .unwrap(),
            Some("memory limits quota: 9.0Gi needed vs 8Gi limit".to_owned())
        );
    }
}
