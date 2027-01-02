// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Independent, deliberately narrow ResourceQuota capacity observations.

use aiperf_core::kubernetes_contracts::{
    quantity::{self, nanounits},
    quota::{
        ContainerResourceDemand, DemandKind, PodResourceGeometry, ResourceDemand,
        pod_dimension_demand,
    },
};
use k8s_openapi::{
    api::core::v1::{Pod, ResourceQuota},
    apimachinery::pkg::api::resource::Quantity,
};
use kube::{Api, Client, api::ListParams};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Exact ResourceQuota identity and arithmetic retained for a capacity refusal.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuotaProof {
    /// Exact observed quota UID.
    pub quota_uid: String,
    /// Resource version of the observation.
    pub resource_version: String,
    /// Supported quota dimension.
    pub dimension: String,
    /// Exact nonnegative hard limit in normalized nanounits.
    pub hard: String,
    /// Exact observed use in normalized nanounits.
    pub used: String,
    /// Exact admitted Pod demand in normalized nanounits.
    pub demand: String,
}
impl QuotaProof {
    /// Recheck the closed supported dimension and non-overflowing capacity arithmetic.
    pub fn is_valid(&self) -> bool {
        !self.quota_uid.is_empty()
            && self.quota_uid.len() <= 256
            && !self.resource_version.is_empty()
            && self.resource_version.len() <= 256
            && supported(&self.dimension)
            && match (
                self.hard.parse::<i128>(),
                self.used.parse::<i128>(),
                self.demand.parse::<i128>(),
            ) {
                (Ok(hard), Ok(used), Ok(demand)) if hard >= 0 && used >= 0 && demand >= 0 => {
                    used.checked_add(demand).is_some_and(|value| value > hard)
                }
                _ => false,
            }
    }
}

fn supported(dimension: &str) -> bool {
    matches!(
        dimension,
        "pods"
            | "count/pods"
            | "cpu"
            | "memory"
            | "requests.cpu"
            | "requests.memory"
            | "limits.cpu"
            | "limits.memory"
    )
}

fn number(map: &BTreeMap<String, Quantity>, key: &str) -> Option<i128> {
    nanounits(&map.get(key)?.0).filter(|value| *value >= 0)
}

fn demand(pod: &Pod, dimension: &str) -> Option<i128> {
    if matches!(dimension, "pods" | "count/pods") {
        return Some(1_000_000_000);
    }
    let (kind, resource) = match dimension {
        "cpu" | "requests.cpu" => (DemandKind::Requests, "cpu"),
        "memory" | "requests.memory" => (DemandKind::Requests, "memory"),
        "limits.cpu" => (DemandKind::Limits, "cpu"),
        "limits.memory" => (DemandKind::Limits, "memory"),
        _ => return None,
    };
    let spec = pod.spec.as_ref()?;
    let translate = |container: &k8s_openapi::api::core::v1::Container| {
        let resources = container.resources.as_ref()?;
        let values = if kind == DemandKind::Limits {
            resources.limits.as_ref()?
        } else {
            resources.requests.as_ref()?
        };
        let value = nanounits(&values.get(resource)?.0)
            .and_then(quantity::Quantity::from_nanounits)
            .filter(|value| !value.is_negative())?;
        let selected = if resource == "cpu" {
            ResourceDemand {
                cpu: value,
                ..Default::default()
            }
        } else {
            ResourceDemand {
                memory_bytes: value,
                ..Default::default()
            }
        };
        Some(ContainerResourceDemand {
            requests: if kind == DemandKind::Limits {
                ResourceDemand::default()
            } else {
                selected
            },
            limits: if kind == DemandKind::Limits {
                selected
            } else {
                ResourceDemand::default()
            },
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
        geometry.containers.push(translate(container)?);
    }
    for container in spec.init_containers.as_deref().unwrap_or_default() {
        geometry.init_containers.push(translate(container)?);
    }
    if let Some(value) = spec
        .overhead
        .as_ref()
        .and_then(|values| values.get(resource))
    {
        let value = nanounits(&value.0)
            .and_then(quantity::Quantity::from_nanounits)
            .filter(|value| !value.is_negative())?;
        if resource == "cpu" {
            geometry.overhead.cpu = value;
        } else {
            geometry.overhead.memory_bytes = value;
        }
    }
    let demand = pod_dimension_demand(&geometry, kind).ok()?;
    if resource == "cpu" {
        demand.cpu
    } else {
        demand.memory_bytes
    }
    .to_nanounits()
}

fn prove(pod: &Pod, quotas: &[ResourceQuota]) -> Option<QuotaProof> {
    let mut proof = None;
    for quota in quotas {
        let spec = quota.spec.as_ref()?;
        if spec
            .scopes
            .as_ref()
            .is_some_and(|scopes| !scopes.is_empty())
            || spec.scope_selector.is_some()
        {
            return None;
        }
        let status = quota.status.as_ref()?;
        let hard = status.hard.as_ref()?;
        let used = status.used.as_ref()?;
        let authored = spec.hard.as_ref()?;
        if hard.len() != authored.len() || hard.is_empty() {
            return None;
        }
        for dimension in hard.keys() {
            if !supported(dimension) {
                return None;
            }
            let limit = number(hard, dimension)?;
            if number(authored, dimension)? != limit {
                return None;
            }
            let consumed = number(used, dimension)?;
            let requested = demand(pod, dimension)?;
            if consumed.checked_add(requested)? > limit {
                proof = Some(QuotaProof {
                    quota_uid: quota.metadata.uid.clone()?,
                    resource_version: quota.metadata.resource_version.clone()?,
                    dimension: dimension.clone(),
                    hard: limit.to_string(),
                    used: consumed.to_string(),
                    demand: requested.to_string(),
                });
            }
        }
    }
    proof.filter(QuotaProof::is_valid)
}

/// A quota snapshot proves current unavailable capacity, not why a 403 occurred.
/// Unsupported scopes/dimensions and missing authority/read permission prove nothing.
pub(crate) async fn observe(client: Client, namespace: &str, pod: &Pod) -> Option<QuotaProof> {
    let quotas = Api::<ResourceQuota>::namespaced(client, namespace)
        .list(&ListParams::default().limit(256))
        .await
        .ok()?;
    if quotas.items.len() > 256
        || quotas
            .metadata
            .continue_
            .as_deref()
            .is_some_and(|value| !value.is_empty())
    {
        return None;
    }
    prove(pod, &quotas.items)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn pod() -> Pod {
        serde_json::from_value(json!({"spec":{"containers":[{"name":"task","resources":{"requests":{"cpu":"1500m","memory":"1Gi"},"limits":{"cpu":"1500m","memory":"1Gi"}}}],"initContainers":[{"name":"helper","resources":{"requests":{"cpu":"100m","memory":"16Mi"},"limits":{"cpu":"100m","memory":"16Mi"}}}],"overhead":{"cpu":"100m","memory":"1Mi"}}})).unwrap()
    }
    fn quota(dimension: &str, hard: &str, used: &str) -> ResourceQuota {
        let hard = BTreeMap::from([(dimension.to_owned(), hard)]);
        let used = BTreeMap::from([(dimension.to_owned(), used)]);
        serde_json::from_value(json!({"metadata":{"uid":"quota-uid","resourceVersion":"10"},"spec":{"hard":hard},"status":{"hard":hard,"used":used}})).unwrap()
    }
    #[test]
    fn supported_counts_cpu_memory_include_init_max_and_overhead() {
        for (dimension, hard, used) in [
            ("pods", "2", "2"),
            ("count/pods", "2", "2"),
            ("requests.cpu", "2", "500m"),
            ("limits.cpu", "2", "500m"),
            ("requests.memory", "2Gi", "1Gi"),
            ("limits.memory", "2Gi", "1Gi"),
        ] {
            assert!(
                prove(&pod(), &[quota(dimension, hard, used)])
                    .unwrap()
                    .is_valid(),
                "{dimension}"
            );
        }
        assert!(prove(&pod(), &[quota("cpu", "3", "1")]).is_none());
        let mut pod = pod();
        pod.spec.as_mut().unwrap().init_containers.as_mut().unwrap()[0]
            .resources
            .as_mut()
            .unwrap()
            .requests
            .as_mut()
            .unwrap()
            .insert("cpu".into(), Quantity("3".into()));
        assert!(prove(&pod, &[quota("requests.cpu", "3", "0")]).is_some());
    }
    #[test]
    fn unknown_scope_dimension_or_incomplete_status_is_not_quota_proof() {
        let mut scoped = quota("pods", "1", "1");
        scoped.spec.as_mut().unwrap().scopes = Some(vec!["BestEffort".into()]);
        assert!(prove(&pod(), &[scoped]).is_none());
        assert!(prove(&pod(), &[quota("ephemeral-storage", "1Gi", "1Gi")]).is_none());
        let mut missing = quota("pods", "1", "1");
        missing.status.as_mut().unwrap().used = None;
        assert!(prove(&pod(), &[missing]).is_none());
    }
}
