# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Artifact-facing GPU display names, units, and field aliases for plots."""

from aiperf.common.enums import (
    EnergyMetricUnit,
    GenericMetricUnit,
    MetricSizeUnit,
    MetricTimeUnit,
    MetricUnitT,
    PowerMetricUnit,
    TemperatureMetricUnit,
)

NVIDIA_POWER_USAGE_FIELD = "nvidia_power_usage"
NVIDIA_ENERGY_CONSUMPTION_FIELD = "nvidia_energy_consumption"
AMD_POWER_FIELD = "amd_power"
AMD_ENERGY_CONSUMPTION_FIELD = "amd_energy_consumption"

NVIDIA_TELEMETRY_FIELD_ALIASES = {
    "gpu_power_usage": NVIDIA_POWER_USAGE_FIELD,
    "energy_consumption": NVIDIA_ENERGY_CONSUMPTION_FIELD,
    "gpu_utilization": "nvidia_gpu_utilization",
    "mem_utilization": "nvidia_memory_utilization",
    "gpu_memory_used": "nvidia_memory_used",
    "gpu_temperature": "nvidia_temperature",
    "decoder_utilization": "nvidia_decoder_utilization",
    "encoder_utilization": "nvidia_encoder_utilization",
    "jpg_utilization": "nvidia_jpg_utilization",
    "sm_utilization": "nvidia_sm_utilization",
    "xid_errors": "nvidia_xid_errors",
    "power_violation": "nvidia_power_violation",
}

GPU_TELEMETRY_METRICS_CONFIG: list[tuple[str, str, MetricUnitT]] = [
    ("NVIDIA GPU Power Usage", NVIDIA_POWER_USAGE_FIELD, PowerMetricUnit.WATT),
    (
        "NVIDIA Energy Consumption",
        NVIDIA_ENERGY_CONSUMPTION_FIELD,
        EnergyMetricUnit.MEGAJOULE,
    ),
    ("NVIDIA GPU Utilization", "nvidia_gpu_utilization", GenericMetricUnit.PERCENT),
    (
        "NVIDIA Memory Utilization",
        "nvidia_memory_utilization",
        GenericMetricUnit.PERCENT,
    ),
    ("NVIDIA GPU Memory Used", "nvidia_memory_used", MetricSizeUnit.GIGABYTES),
    ("NVIDIA GPU Temperature", "nvidia_temperature", TemperatureMetricUnit.CELSIUS),
    ("NVIDIA SM Utilization", "nvidia_sm_utilization", GenericMetricUnit.PERCENT),
    (
        "NVIDIA Decoder Utilization",
        "nvidia_decoder_utilization",
        GenericMetricUnit.PERCENT,
    ),
    (
        "NVIDIA Encoder Utilization",
        "nvidia_encoder_utilization",
        GenericMetricUnit.PERCENT,
    ),
    ("NVIDIA JPEG Utilization", "nvidia_jpg_utilization", GenericMetricUnit.PERCENT),
    ("NVIDIA XID Errors", "nvidia_xid_errors", GenericMetricUnit.COUNT),
    ("NVIDIA Power Violation", "nvidia_power_violation", MetricTimeUnit.MICROSECONDS),
    ("AMD GPU Power", AMD_POWER_FIELD, PowerMetricUnit.WATT),
    (
        "AMD Energy Consumption",
        AMD_ENERGY_CONSUMPTION_FIELD,
        EnergyMetricUnit.MEGAJOULE,
    ),
    ("AMD GFX Activity", "amd_gfx_activity", GenericMetricUnit.PERCENT),
    ("AMD UMC Activity", "amd_umc_activity", GenericMetricUnit.PERCENT),
    ("AMD MM Activity", "amd_mm_activity", GenericMetricUnit.PERCENT),
    ("AMD GPU Memory Used", "amd_memory_used", MetricSizeUnit.GIGABYTES),
    ("AMD GPU Temperature", "amd_temperature", TemperatureMetricUnit.CELSIUS),
    ("AMD ECC Uncorrectable", "amd_ecc_uncorrectable", GenericMetricUnit.COUNT),
    ("AMD Throttle Status", "amd_throttle_status", GenericMetricUnit.COUNT),
]
