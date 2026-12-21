// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Console grouping vocabulary shared by the metrics catalog and exporters.

use serde::Serialize;

/// Console display grouping for a metric.
///
/// Groups determine the section order in the fixed-width console artifact.
/// [`MetricConsoleGroup::None`] suppresses display.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricConsoleGroup {
    /// Suppressed — not displayed in the console artifact.
    None,
    /// Default group (ungrouped metrics).
    Default,
    /// Usage metrics (token counts, sequence lengths).
    Usage,
    /// Cache-related metrics.
    Cache,
    /// Prediction metrics.
    Prediction,
    /// Audio metrics.
    Audio,
    /// Reasoning metrics.
    Reasoning,
    /// Speculative decoding metrics.
    SpecDecode,
    /// Effective throughput metrics.
    Effective,
    /// Active-request metrics.
    Active,
    /// NVIDIA cross-GPU power-efficiency totals (dedicated avg-only table).
    GpuPowerEfficiencyNvidia,
    /// AMD cross-GPU power-efficiency totals (dedicated avg-only table).
    GpuPowerEfficiencyAmd,
}

impl MetricConsoleGroup {
    /// Stable snake-case name used as the definition group key.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Default => "default",
            Self::Usage => "usage",
            Self::Cache => "cache",
            Self::Prediction => "prediction",
            Self::Audio => "audio",
            Self::Reasoning => "reasoning",
            Self::SpecDecode => "spec_decode",
            Self::Effective => "effective",
            Self::Active => "active",
            Self::GpuPowerEfficiencyNvidia => "gpu_power_efficiency_nvidia",
            Self::GpuPowerEfficiencyAmd => "gpu_power_efficiency_amd",
        }
    }

    /// Map a configured console-group value onto the enum. Unknown values are
    /// hidden (`None`), matching every exporter's fallback for an
    /// unrecognized `console_group` catalog entry.
    pub fn from_config_str(group: &str) -> Self {
        match group {
            "default" => Self::Default,
            "usage" => Self::Usage,
            "cache" => Self::Cache,
            "prediction" => Self::Prediction,
            "audio" => Self::Audio,
            "reasoning" => Self::Reasoning,
            "spec_decode" => Self::SpecDecode,
            "effective" => Self::Effective,
            "active" => Self::Active,
            "gpu_power_efficiency_nvidia" => Self::GpuPowerEfficiencyNvidia,
            "gpu_power_efficiency_amd" => Self::GpuPowerEfficiencyAmd,
            _ => Self::None,
        }
    }
}
