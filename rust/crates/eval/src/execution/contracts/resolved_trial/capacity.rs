// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Finite authored suite capacities retained in canonical NativeGraph identities.

use std::{collections::BTreeMap, fmt};

use crate::execution::contracts::resolved_trial::ModelCapacityKey;

/// Fixed resource capacities retained by an authored NativeGraph suite.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResourceLimits {
    pub trial_slots: usize,
    pub cpu_units: u32,
    pub memory_bytes: u64,
    pub model_binding_units: BTreeMap<ModelCapacityKey, u32>,
}

impl ResourceLimits {
    /// Creates finite positive capacities for the authored suite contract.
    #[cfg(any(test, feature = "test-util"))]
    pub fn new(
        trial_slots: usize,
        cpu_units: u32,
        memory_bytes: u64,
        model_binding_units: BTreeMap<ModelCapacityKey, u32>,
    ) -> Result<Self, ResourceLimitsError> {
        if trial_slots == 0 {
            return Err(ResourceLimitsError::ZeroCapacity("trial_slots"));
        }
        if cpu_units == 0 {
            return Err(ResourceLimitsError::ZeroCapacity("cpu_units"));
        }
        if memory_bytes == 0 {
            return Err(ResourceLimitsError::ZeroCapacity("memory_bytes"));
        }
        if model_binding_units.values().any(|units| *units == 0) {
            return Err(ResourceLimitsError::ZeroCapacity("model_binding_units"));
        }
        Ok(Self {
            trial_slots,
            cpu_units,
            memory_bytes,
            model_binding_units,
        })
    }

    /// Returns the maximum concurrently admitted trials.
    pub const fn trial_slots(&self) -> usize {
        self.trial_slots
    }

    /// Returns the global CPU admission capacity.
    #[cfg(any(test, feature = "test-util"))]
    pub const fn cpu_units(&self) -> u32 {
        self.cpu_units
    }

    /// Returns the global memory admission capacity in bytes.
    #[cfg(any(test, feature = "test-util"))]
    pub const fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    /// Returns package-scoped per-model capacities in deterministic key order.
    #[cfg(any(test, feature = "test-util"))]
    pub fn model_binding_units(&self) -> &BTreeMap<ModelCapacityKey, u32> {
        &self.model_binding_units
    }
}

/// An authored resource capacity was not positive.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ResourceLimitsError {
    /// An authored capacity was zero.
    ZeroCapacity(&'static str),
}

impl fmt::Display for ResourceLimitsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroCapacity(field) => {
                write!(
                    formatter,
                    "native graph matrix capacity {field} must be positive"
                )
            }
        }
    }
}

impl std::error::Error for ResourceLimitsError {}

#[cfg(test)]
mod tests {
    use super::{ResourceLimits, ResourceLimitsError};
    use std::collections::BTreeMap;

    #[test]
    fn authored_capacities_preserve_values_without_a_scheduler() {
        let limits = ResourceLimits::new(3, 5, 7, BTreeMap::new()).expect("positive capacities");
        assert_eq!(limits.trial_slots(), 3);
        assert_eq!(limits.cpu_units(), 5);
        assert_eq!(limits.memory_bytes(), 7);
        assert!(limits.model_binding_units().is_empty());
    }

    #[test]
    fn zero_capacity_preserves_the_authored_validation_diagnostic() {
        for (slots, cpu, memory, field) in [
            (0, 1, 1, "trial_slots"),
            (1, 0, 1, "cpu_units"),
            (1, 1, 0, "memory_bytes"),
        ] {
            let error = ResourceLimits::new(slots, cpu, memory, BTreeMap::new())
                .expect_err("zero authored capacity is invalid");
            assert_eq!(error, ResourceLimitsError::ZeroCapacity(field));
            assert_eq!(
                error.to_string(),
                format!("native graph matrix capacity {field} must be positive")
            );
        }
    }
}
