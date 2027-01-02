// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Running-pod request estimates for operator capacity checks.
//!
//! Ports the Python AIPerf operator's `preflight._capacity`. This is not full scheduler
//! accounting: only regular containers of Running pods are counted, malformed
//! quantities are ignored, and free capacity clamps at zero.

use std::collections::BTreeMap;

use crate::operator::objects::resource_quota::{parse_cpu, parse_memory_gib};
use k8s_openapi::api::core::v1::{Node, Pod};
use kube::api::ListParams;

use crate::operator::handlers::preflight::error::PreflightError;

/// Per-node running-pod requests: node name → (CPU cores, memory GiB).
pub type NodeRequests = BTreeMap<String, (f64, f64)>;

/// Return (cpu cores, memory GiB) requested by a pod's regular containers.
///
/// Init containers are excluded: they have completed by the time the pod is
/// Running, so their requests are not part of its steady-state footprint. A
/// container whose quantity does not parse is one pod's problem, not a reason
/// to abandon the whole estimate. The oracle's
/// single `try` commits `cpu += parse_cpu(...)` before `parse_memory_gib`
/// can raise, so a failed CPU parse skips the whole container but a failed
/// memory parse drops only the memory — the CPU stays counted.
pub fn pod_requests(pod: &Pod) -> (f64, f64) {
    let mut cpu = 0.0;
    let mut memory = 0.0;
    let containers: &[k8s_openapi::api::core::v1::Container] = pod
        .spec
        .as_ref()
        .map(|spec| spec.containers.as_slice())
        .unwrap_or(&[]);
    for container in containers {
        let requests = container
            .resources
            .as_ref()
            .and_then(|resources| resources.requests.as_ref());
        let cpu_value = requests
            .and_then(|requests| requests.get("cpu"))
            .map_or("0", |quantity| quantity.0.as_str());
        let memory_value = requests
            .and_then(|requests| requests.get("memory"))
            .map_or("0", |quantity| quantity.0.as_str());
        // Match the oracle's partial commit: the CPU is added as soon as it
        // parses, independently of whether the memory parses.
        let Some(cpu_part) = parse_cpu(cpu_value) else {
            continue;
        };
        cpu += cpu_part;
        if let Some(memory_part) = parse_memory_gib(memory_value) {
            memory += memory_part;
        }
    }
    (cpu, memory)
}

/// Sum running-pod requests per node name.
///
/// Returns `None` when the pod list is unavailable, so the caller falls back
/// to raw allocatable and says so rather than silently claiming free
/// capacity. Free-capacity data is an improvement on allocatable, never a
/// reason to abort preflight.
///
/// # Errors
///
/// A response that cannot be decoded at all propagates as
/// [`PreflightError::Client`]: the Python client raises an uncaught
/// `ValueError` for an unparseable body (only `ApiException`/transport/OS
/// errors degrade to `None`), and the dispatcher turns that into a permanent
/// FAIL. The mock-only `items is None` degradation path has no typed-client
/// analog.
pub async fn requested_by_node(
    client: &kube::Client,
) -> Result<Option<NodeRequests>, PreflightError> {
    let api = kube::Api::<Pod>::all(client.clone());
    let params = ListParams::default().fields("status.phase=Running");
    let pods = match api.list(&params).await {
        Ok(list) => list.items,
        Err(kube::Error::SerdeError(error)) => {
            return Err(kube::Error::SerdeError(error).into());
        }
        Err(_) => return Ok(None),
    };

    let mut requested: NodeRequests = BTreeMap::new();
    for pod in &pods {
        let node_name = pod
            .spec
            .as_ref()
            .and_then(|spec| spec.node_name.as_deref())
            .unwrap_or("");
        if node_name.is_empty() {
            continue;
        }
        let (cpu, memory) = pod_requests(pod);
        let entry = requested.entry(node_name.to_owned()).or_insert((0.0, 0.0));
        entry.0 += cpu;
        entry.1 += memory;
    }
    Ok(Some(requested))
}

/// Return the node's allocatable capacity minus what running pods requested.
///
/// # Errors
///
/// A malformed allocatable quantity is an error the dispatcher surfaces as a
/// permanent FAIL — Python's `parse_cpu` raises `ValueError` there, which is
/// not caught inside the node loop.
pub fn node_free(
    node: &Node,
    requested: Option<&NodeRequests>,
) -> Result<(f64, f64), PreflightError> {
    let allocatable = node
        .status
        .as_ref()
        .and_then(|status| status.allocatable.as_ref());
    let cpu_value = allocatable
        .and_then(|allocatable| allocatable.get("cpu"))
        .map_or("0", |quantity| quantity.0.as_str());
    let memory_value = allocatable
        .and_then(|allocatable| allocatable.get("memory"))
        .map_or("0", |quantity| quantity.0.as_str());
    let cpu = parse_cpu(cpu_value).ok_or_else(|| PreflightError::InvalidQuantity {
        kind: "CPU",
        value: cpu_value.to_owned(),
    })?;
    let memory = parse_memory_gib(memory_value).ok_or_else(|| PreflightError::InvalidQuantity {
        kind: "memory",
        value: memory_value.to_owned(),
    })?;
    let Some(requested) = requested else {
        return Ok((cpu, memory));
    };
    let name = node.metadata.name.as_deref().unwrap_or("");
    let (used_cpu, used_memory) = requested.get(name).copied().unwrap_or((0.0, 0.0));
    Ok(((cpu - used_cpu).max(0.0), (memory - used_memory).max(0.0)))
}

#[cfg(test)]
mod tests {
    use k8s_openapi::api::core::v1::{
        Container, NodeSpec, NodeStatus, PodSpec, ResourceRequirements,
    };
    use k8s_openapi::apimachinery::pkg::api::resource::Quantity;
    use k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta;

    use super::*;

    fn build_node(name: &str, cpu: &str, memory: &str, has_allocatable: bool) -> Node {
        Node {
            metadata: ObjectMeta {
                name: Some(name.to_owned()),
                ..Default::default()
            },
            spec: Some(NodeSpec::default()),
            status: Some(NodeStatus {
                allocatable: has_allocatable.then(|| {
                    BTreeMap::from([
                        ("cpu".to_owned(), Quantity(cpu.to_owned())),
                        ("memory".to_owned(), Quantity(memory.to_owned())),
                    ])
                }),
                ..Default::default()
            }),
        }
    }

    fn build_running_pod(name: &str, node_name: &str, cpu: &str, memory: &str) -> Pod {
        Pod {
            metadata: ObjectMeta {
                name: Some(name.to_owned()),
                namespace: Some("other".to_owned()),
                ..Default::default()
            },
            spec: Some(PodSpec {
                node_name: Some(node_name.to_owned()),
                containers: vec![Container {
                    name: "app".to_owned(),
                    resources: Some(ResourceRequirements {
                        requests: Some(BTreeMap::from([
                            ("cpu".to_owned(), Quantity(cpu.to_owned())),
                            ("memory".to_owned(), Quantity(memory.to_owned())),
                        ])),
                        ..Default::default()
                    }),
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    #[test]
    fn pod_requests_counts_regular_containers_only() {
        let mut pod = build_running_pod("p", "n", "250m", "512Mi");
        pod.spec.as_mut().unwrap().containers.push(Container {
            name: "sidecar".to_owned(),
            resources: Some(ResourceRequirements {
                requests: Some(BTreeMap::from([
                    ("cpu".to_owned(), Quantity("500m".to_owned())),
                    ("memory".to_owned(), Quantity("1Gi".to_owned())),
                ])),
                ..Default::default()
            }),
            ..Default::default()
        });
        pod.spec.as_mut().unwrap().init_containers = Some(vec![Container {
            name: "init".to_owned(),
            resources: Some(ResourceRequirements {
                requests: Some(BTreeMap::from([
                    ("cpu".to_owned(), Quantity("10".to_owned())),
                    ("memory".to_owned(), Quantity("10Gi".to_owned())),
                ])),
                ..Default::default()
            }),
            ..Default::default()
        }]);
        assert_eq!(pod_requests(&pod), (0.75, 1.5));
    }

    #[test]
    fn malformed_quantity_does_not_abandon_other_containers() {
        let mut pod = build_running_pod("p", "n", "invalid", "1Gi");
        pod.spec.as_mut().unwrap().containers.push(Container {
            name: "ok".to_owned(),
            resources: Some(ResourceRequirements {
                requests: Some(BTreeMap::from([
                    ("cpu".to_owned(), Quantity("500m".to_owned())),
                    ("memory".to_owned(), Quantity("2Gi".to_owned())),
                ])),
                ..Default::default()
            }),
            ..Default::default()
        });
        assert_eq!(pod_requests(&pod), (0.5, 2.0));
    }

    /// Python's single `try` commits `cpu += parse_cpu(...)` before
    /// `parse_memory_gib` can raise, so a container
    /// with a valid CPU and a malformed memory still contributes its CPU;
    /// only the memory is dropped, and later containers still count.
    #[test]
    fn malformed_memory_still_counts_cpu() {
        let mut pod = build_running_pod("p", "n", "1", "bogus");
        pod.spec.as_mut().unwrap().containers.push(Container {
            name: "ok".to_owned(),
            resources: Some(ResourceRequirements {
                requests: Some(BTreeMap::from([
                    ("cpu".to_owned(), Quantity("500m".to_owned())),
                    ("memory".to_owned(), Quantity("2Gi".to_owned())),
                ])),
                ..Default::default()
            }),
            ..Default::default()
        });
        assert_eq!(pod_requests(&pod), (1.5, 2.0));
    }

    #[test]
    fn node_free_subtracts_requests_and_clamps() {
        let node = build_node("n", "4", "8Gi", true);
        let cases: [(Option<NodeRequests>, (f64, f64)); 4] = [
            (None, (4.0, 8.0)),
            (Some(NodeRequests::new()), (4.0, 8.0)),
            (
                Some(NodeRequests::from([("n".to_owned(), (1.5, 2.0))])),
                (2.5, 6.0),
            ),
            (
                Some(NodeRequests::from([("n".to_owned(), (10.0, 20.0))])),
                (0.0, 0.0),
            ),
        ];
        for (requested, expected) in cases {
            assert_eq!(node_free(&node, requested.as_ref()).unwrap(), expected);
        }
    }

    /// A malformed node allocatable is a permanent error, mirroring the
    /// uncaught `ValueError` from Python's `parse_cpu`.
    #[test]
    fn malformed_allocatable_is_an_error() {
        let node = build_node("n", "bogus", "8Gi", true);
        assert!(matches!(
            node_free(&node, None),
            Err(PreflightError::InvalidQuantity { kind: "CPU", .. })
        ));
        let node = build_node("n", "4", "bogus", true);
        assert!(matches!(
            node_free(&node, None),
            Err(PreflightError::InvalidQuantity { kind: "memory", .. })
        ));
    }

    /// A node without `status.allocatable` contributes zero capacity
    /// (`allocatable or {}`).
    #[test]
    fn absent_allocatable_is_zero() {
        let node = build_node("n", "4", "8Gi", false);
        assert_eq!(node_free(&node, None).unwrap(), (0.0, 0.0));
    }
}
