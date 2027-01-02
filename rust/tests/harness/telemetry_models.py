# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import ClassVar

from pydantic import AliasChoices, ConfigDict, Field

from aiperf.common.constants import UNKNOWN_GPU_TELEMETRY_PLATFORM
from aiperf.common.models.base_models import AIPerfBaseModel


class TelemetryMetrics(AIPerfBaseModel):
    """GPU metrics collected at a single point in time.

    All fields are optional to handle cases where specific metrics are not available
    from the DCGM exporter or are filtered out due to invalid values.

    Custom metrics from user-provided CSV files are supported via extra='allow'.
    """

    model_config = ConfigDict(extra="allow")

    nvidia_power_usage: float | None = Field(
        default=None,
        validation_alias=AliasChoices("nvidia_power_usage", "gpu_power_usage"),
        description="Current NVIDIA GPU power usage in W",
    )
    nvidia_energy_consumption: float | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "nvidia_energy_consumption", "energy_consumption"
        ),
        description="NVIDIA GPU cumulative energy consumption in MJ",
    )
    nvidia_gpu_utilization: float | None = Field(
        default=None,
        validation_alias=AliasChoices("nvidia_gpu_utilization", "gpu_utilization"),
        description="NVIDIA GPU utilization percentage (0-100). "
        "Percent of time over the past sample period during which one or more kernels was executing on the GPU.",
    )
    nvidia_memory_utilization: float | None = Field(
        default=None,
        validation_alias=AliasChoices("nvidia_memory_utilization", "mem_utilization"),
        description="NVIDIA memory bandwidth utilization percentage (0-100). "
        "Percent of time over the past sample period during which global (device) memory was being read or written.",
    )
    nvidia_memory_used: float | None = Field(
        default=None,
        validation_alias=AliasChoices("nvidia_memory_used", "gpu_memory_used"),
        description="NVIDIA GPU memory used in GB",
    )
    nvidia_temperature: float | None = Field(
        default=None,
        validation_alias=AliasChoices("nvidia_temperature", "gpu_temperature"),
        description="NVIDIA GPU temperature in °C",
    )
    nvidia_sm_utilization: float | None = Field(
        default=None,
        validation_alias=AliasChoices("nvidia_sm_utilization", "sm_utilization"),
        description="NVIDIA streaming multiprocessor utilization percentage (0-100)",
    )
    nvidia_decoder_utilization: float | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "nvidia_decoder_utilization", "decoder_utilization"
        ),
        description="NVIDIA video decoder (NVDEC) utilization percentage (0-100)",
    )
    nvidia_encoder_utilization: float | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "nvidia_encoder_utilization", "encoder_utilization"
        ),
        description="NVIDIA video encoder (NVENC) utilization percentage (0-100)",
    )
    nvidia_jpg_utilization: float | None = Field(
        default=None,
        validation_alias=AliasChoices("nvidia_jpg_utilization", "jpg_utilization"),
        description="NVIDIA JPEG decoder utilization percentage (0-100)",
    )
    nvidia_xid_errors: float | None = Field(
        default=None,
        validation_alias=AliasChoices("nvidia_xid_errors", "xid_errors"),
        description="Value of the last NVIDIA XID error encountered",
    )
    nvidia_power_violation: float | None = Field(
        default=None,
        validation_alias=AliasChoices("nvidia_power_violation", "power_violation"),
        description="NVIDIA throttling duration due to power constraints in microseconds",
    )

    # AMD ROCm telemetry (collected by AMDSMITelemetryCollector). These mirror
    # the amdsmi field names rather than being aliased onto NVML-shaped fields,
    # because the underlying signals do not always measure the same physical
    # quantity (e.g. gfx_activity vs sm_utilization sample differently).
    amd_power: float | None = Field(
        default=None, description="AMD GPU current socket power in W"
    )
    amd_energy_consumption: float | None = Field(
        default=None,
        description="AMD GPU cumulative energy consumption in MJ "
        "(accumulator * counter_resolution)",
    )
    amd_gfx_activity: float | None = Field(
        default=None,
        description="AMD GPU graphics engine activity percentage (0-100)",
    )
    amd_umc_activity: float | None = Field(
        default=None,
        description="AMD GPU memory controller activity percentage (0-100)",
    )
    amd_mm_activity: float | None = Field(
        default=None,
        description="AMD GPU multimedia engine activity percentage (0-100). "
        "Not supported on Instinct GPUs.",
    )
    amd_memory_used: float | None = Field(
        default=None, description="AMD GPU VRAM used in GB"
    )
    amd_temperature: float | None = Field(
        default=None,
        description="AMD GPU temperature in °C (junction sensor preferred, "
        "hotspot fallback)",
    )
    amd_ecc_uncorrectable: float | None = Field(
        default=None,
        description="AMD GPU cumulative uncorrectable ECC error count",
    )
    amd_throttle_status: float | None = Field(
        default=None,
        description="AMD GPU throttle status snapshot (1.0 if any throttle "
        "indicator is active, 0.0 otherwise)",
    )


class GpuMetadata(AIPerfBaseModel):
    """Static metadata for a GPU that doesn't change over time.

    This is stored once per GPU and referenced by all telemetry data points
    to avoid duplicating metadata in every time-series entry.
    """

    gpu_index: int = Field(
        description="GPU index on this node (0, 1, 2, etc.) - used for display ordering"
    )
    gpu_uuid: str = Field(
        description="Unique GPU identifier (e.g., 'GPU-ef6ef310-...') - primary key for data"
    )
    gpu_model_name: str = Field(
        description="GPU model name (e.g., 'NVIDIA RTX 6000 Ada Generation')"
    )
    pci_bus_id: str | None = Field(
        default=None, description="PCI Bus ID (e.g., '00000000:02:00.0')"
    )
    device: str | None = Field(
        default=None, description="Device identifier (e.g., 'nvidia0')"
    )
    hostname: str | None = Field(
        default=None, description="Hostname where GPU is located"
    )
    namespace: str | None = Field(
        default=None, description="Namespace where the GPU is located (kubernetes only)"
    )
    pod_name: str | None = Field(
        default=None, description="Pod name where the GPU is located (kubernetes only)"
    )
    platform: str = Field(
        default=UNKNOWN_GPU_TELEMETRY_PLATFORM,
        description="GPU telemetry platform namespace, e.g. 'nvidia', 'amd', or 'unknown'",
    )


class TelemetryRecord(GpuMetadata):
    """Single telemetry data point from GPU monitoring.

    This record contains all telemetry data for one GPU at one point in time,
    along with metadata to identify the source endpoint and specific GPU.
    Used for hierarchical storage: telemetry_source_url -> gpu_uuid -> time series data.

    Inherits from GpuMetadata to avoid duplicating metadata fields.
    """

    record_type: ClassVar[str] = "gpu_telemetry"

    timestamp_ns: int = Field(
        description="Nanosecond wall-clock timestamp when telemetry was collected (time_ns)"
    )
    telemetry_source_url: str = Field(
        description=(
            "Source identifier for the collector "
            "(e.g. 'http://node1:9401/metrics', 'pynvml://localhost', 'amdsmi://localhost'). "
            "Serialized as 'telemetry_source_url' in gpu_telemetry_export.jsonl — "
            "renamed from 'dcgm_url' in v0.12."
        )
    )
    telemetry_data: TelemetryMetrics = Field(
        description="GPU metrics snapshot collected at this timestamp"
    )
