// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Authored accelerator requirements for an agent environment.
//!
//! These are the values a task authors and a sandbox backend interprets: a
//! GPU count and acceptable types, or one TPU slice. They are vocabulary, so
//! they live here rather than beside the environment lifecycle in
//! `aiperf_workloads::agent::api`; eval's execution plan and Kubernetes lowering
//! hold them without reaching the agent tier.

/// Authored accelerator requirements, interpreted by the selected backend.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AcceleratorRequest {
    /// GPU count; absent, zero and negative counts request no GPU, as in Harbor.
    pub gpus: Option<i64>,
    /// Acceptable GPU types in authored order; Docker ignores type selection.
    pub gpu_types: Option<Vec<String>>,
    /// One TPU slice; supported by the direct GKE profile, not Docker or DinD.
    pub tpu: Option<TpuRequest>,
}

impl AcceleratorRequest {
    /// Positive GPU count; nonpositive authored values leave allocation disabled.
    pub fn gpu_count(&self) -> u64 {
        self.gpus
            .and_then(|count| u64::try_from(count).ok())
            .unwrap_or(0)
    }
}

/// A TPU slice whose chip count is the product of its topology dimensions.
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize)]
pub struct TpuRequest {
    /// User-friendly alias or canonical accelerator label.
    #[serde(rename = "type")]
    pub accelerator_type: String,
    /// Dimensions separated by `x`, such as `2x2x1`.
    pub topology: String,
}

impl TpuRequest {
    /// Topology after Harbor/Python `str.strip`, including C0 FS/GS/RS/US.
    pub fn normalized_topology(&self) -> &str {
        self.topology
            .trim_matches(|c: char| c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}'))
    }

    /// Validate Harbor's positive-dimension topology and return its chip count.
    pub fn chip_count(&self) -> Option<u64> {
        let mut dimensions = self.normalized_topology().split('x');
        let first = dimensions.next()?;
        if first.starts_with('0') || !first.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        let mut count = first.parse::<u64>().ok()?;
        if count == 0 {
            return None;
        }
        let mut axes = 1;
        for dimension in dimensions {
            if dimension.starts_with('0') || !dimension.bytes().all(|byte| byte.is_ascii_digit()) {
                return None;
            }
            let value = dimension.parse::<u64>().ok()?;
            if value == 0 {
                return None;
            }
            count = count.checked_mul(value)?;
            axes += 1;
        }
        (axes >= 2).then_some(count)
    }
}
