// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared Kubernetes Pod resource-demand and exact quantity semantics.
//!
//! ResourceQuota request and limit demand starts with `max(sum(app), max(init))`
//! for ordinary init containers. Overhead applies to requests and nonzero limits.
//! Restartable init sidecars use a
//! different scheduling formula and are deliberately unevaluable here. The
//! inputs are Kubernetes-neutral values so this semantic owner adds no cluster
//! client or API-type dependency to core.

use thiserror::Error;

use super::quantity::Quantity;

/// Exact CPU cores and memory bytes for one quota dimension.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ResourceDemand {
    /// Exact CPU cores.
    pub cpu: Quantity,
    /// Exact memory bytes.
    pub memory_bytes: Quantity,
}

impl ResourceDemand {
    /// Exact checked addition on both resource dimensions.
    pub fn checked_add(self, other: Self) -> Option<Self> {
        Some(Self {
            cpu: self.cpu.checked_add(other.cpu)?,
            memory_bytes: self.memory_bytes.checked_add(other.memory_bytes)?,
        })
    }

    /// Exact checked multiplication by an integer replica count.
    pub fn checked_mul(self, factor: i64) -> Option<Self> {
        Some(Self {
            cpu: self.cpu.checked_mul(i128::from(factor))?,
            memory_bytes: self.memory_bytes.checked_mul(i128::from(factor))?,
        })
    }

    /// Demand remaining after an existing observation, saturated per dimension.
    pub fn remaining(self, existing: Self) -> Option<Self> {
        let cpu = self.cpu.checked_sub(existing.cpu)?;
        let memory_bytes = self.memory_bytes.checked_sub(existing.memory_bytes)?;
        Some(Self {
            cpu: if cpu.is_negative() {
                Quantity::zero()
            } else {
                cpu
            },
            memory_bytes: if memory_bytes.is_negative() {
                Quantity::zero()
            } else {
                memory_bytes
            },
        })
    }
}

/// ResourceQuota dimension being evaluated.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DemandKind {
    /// Container/Pod requests.
    Requests,
    /// Container/Pod limits.
    Limits,
}

/// Exact request and limit demand for one container.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ContainerResourceDemand {
    /// Container requests, with absent entries represented as zero.
    pub requests: ResourceDemand,
    /// Container limits, with absent entries represented as zero.
    pub limits: ResourceDemand,
}

/// Kubernetes-neutral ordinary-Pod inputs to the shared quota formula.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PodResourceGeometry {
    /// Regular application containers.
    pub containers: Vec<ContainerResourceDemand>,
    /// Ordinary init containers.
    pub init_containers: Vec<ContainerResourceDemand>,
    /// Pod overhead, applied to requests and to nonzero limits.
    pub overhead: ResourceDemand,
    /// Whether any init container declares a restart policy; all are unevaluable.
    pub has_init_container_restart_policy: bool,
}

/// Exact request and limit demand for one ordinary Pod specification.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PodResourceDemand {
    /// Effective `requests.cpu` and `requests.memory` demand.
    pub requests: ResourceDemand,
    /// Effective `limits.cpu` and `limits.memory` demand.
    pub limits: ResourceDemand,
}

/// Why ordinary Pod quota demand cannot be evaluated exactly.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum PodDemandError {
    /// Explicit init-container restart policies use a different scheduling formula.
    #[error("init-container restart-policy quota demand is unsupported")]
    RestartableInitContainer,
    /// Exact demand arithmetic overflowed.
    #[error("resource demand arithmetic overflow")]
    Arithmetic,
}

fn dimension_demand(
    geometry: &PodResourceGeometry,
    kind: DemandKind,
) -> Result<ResourceDemand, PodDemandError> {
    let selected = |container: &ContainerResourceDemand| match kind {
        DemandKind::Requests => container.requests,
        DemandKind::Limits => container.limits,
    };
    let mut app = ResourceDemand::default();
    for container in &geometry.containers {
        app = app
            .checked_add(selected(container))
            .ok_or(PodDemandError::Arithmetic)?;
    }
    let mut init = ResourceDemand::default();
    for container in &geometry.init_containers {
        let candidate = selected(container);
        init = ResourceDemand {
            cpu: init
                .cpu
                .checked_max(candidate.cpu)
                .ok_or(PodDemandError::Arithmetic)?,
            memory_bytes: init
                .memory_bytes
                .checked_max(candidate.memory_bytes)
                .ok_or(PodDemandError::Arithmetic)?,
        };
    }
    let base = ResourceDemand {
        cpu: app
            .cpu
            .checked_max(init.cpu)
            .ok_or(PodDemandError::Arithmetic)?,
        memory_bytes: app
            .memory_bytes
            .checked_max(init.memory_bytes)
            .ok_or(PodDemandError::Arithmetic)?,
    };
    let overhead = |value: Quantity, maximum: Quantity| {
        if kind == DemandKind::Limits && maximum.is_zero() {
            Quantity::zero()
        } else {
            value
        }
    };
    Ok(ResourceDemand {
        cpu: base
            .cpu
            .checked_add(overhead(geometry.overhead.cpu, base.cpu))
            .ok_or(PodDemandError::Arithmetic)?,
        memory_bytes: base
            .memory_bytes
            .checked_add(overhead(geometry.overhead.memory_bytes, base.memory_bytes))
            .ok_or(PodDemandError::Arithmetic)?,
    })
}

/// Compute ordinary Kubernetes demand for either requests or limits.
pub fn pod_dimension_demand(
    geometry: &PodResourceGeometry,
    kind: DemandKind,
) -> Result<ResourceDemand, PodDemandError> {
    if geometry.has_init_container_restart_policy {
        return Err(PodDemandError::RestartableInitContainer);
    }
    dimension_demand(geometry, kind)
}

/// Compute ordinary Kubernetes request and limit demand for one Pod spec.
pub fn pod_resource_demand(
    geometry: &PodResourceGeometry,
) -> Result<PodResourceDemand, PodDemandError> {
    Ok(PodResourceDemand {
        requests: pod_dimension_demand(geometry, DemandKind::Requests)?,
        limits: pod_dimension_demand(geometry, DemandKind::Limits)?,
    })
}

#[cfg(test)]
mod tests {
    use super::super::quantity;
    use super::*;

    fn resources(cpu: &str, memory: &str) -> ResourceDemand {
        ResourceDemand {
            cpu: quantity::cpu(cpu).unwrap(),
            memory_bytes: quantity::memory_bytes(memory).unwrap(),
        }
    }

    fn geometry() -> PodResourceGeometry {
        PodResourceGeometry {
            containers: vec![ContainerResourceDemand {
                requests: resources("1500m", "1Gi"),
                limits: resources("2", "2Gi"),
            }],
            init_containers: vec![ContainerResourceDemand {
                requests: resources("3", "512Mi"),
                limits: resources("2500m", "3Gi"),
            }],
            overhead: resources("100m", "1Mi"),
            has_init_container_restart_policy: false,
        }
    }

    #[test]
    fn init_maxima_and_overhead_apply_to_requests_and_limits() {
        let demand = pod_resource_demand(&geometry()).unwrap();
        assert_eq!(demand.requests.cpu, quantity::cpu("3100m").unwrap());
        assert_eq!(demand.limits.cpu, quantity::cpu("2600m").unwrap());
        assert_eq!(
            demand.requests.memory_bytes,
            quantity::memory_bytes("1074790400").unwrap()
        );
        assert_eq!(
            demand.limits.memory_bytes,
            quantity::memory_bytes("3222274048").unwrap()
        );
    }

    #[test]
    fn overhead_applies_only_to_nonzero_limits() {
        let mut geometry = geometry();
        for container in &mut geometry.containers {
            container.limits = ResourceDemand::default();
        }
        for container in &mut geometry.init_containers {
            container.limits = ResourceDemand::default();
        }
        let demand = pod_resource_demand(&geometry).unwrap();
        assert!(demand.limits.cpu.is_zero());
        assert!(demand.limits.memory_bytes.is_zero());
        assert_eq!(demand.requests.cpu, quantity::cpu("3100m").unwrap());
    }

    #[test]
    fn restartable_init_sidecars_are_explicitly_unevaluable() {
        let mut geometry = geometry();
        geometry.has_init_container_restart_policy = true;
        assert_eq!(
            pod_resource_demand(&geometry),
            Err(PodDemandError::RestartableInitContainer)
        );
    }
}
