# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from functools import cached_property
from typing import TypeAlias

from aiperf.common.enums.base_enums import (
    BasePydanticBackedStrEnum,
    BasePydanticEnumInfo,
    CaseInsensitiveStrEnum,
)
from aiperf.common.exceptions import MetricUnitError

MetricValueTypeT: TypeAlias = int | float | list[float] | list[int]


class BaseMetricUnitInfo(BasePydanticEnumInfo):
    """Base class for all metric units. Provides a base implementation for converting between units which
    can be overridden by subclasses to support more complex conversions.
    """

    def convert_to(self, other_unit: "MetricUnitT", value: int | float) -> float:
        """Convert a value from this unit to another unit."""
        # If the other unit is the same as this unit, return the value. This allows for chaining conversions,
        # as well as if a type does not have a conversion method, we do not want to raise an error if the conversion is a no-op.
        if other_unit == self:
            return value

        # Otherwise, we cannot convert between the two units.
        raise MetricUnitError(
            f"Cannot convert from '{self}' to '{other_unit}'.",
        )


class BaseMetricUnit(BasePydanticBackedStrEnum):
    """Base class for all metric units."""

    def display_name(self) -> str:
        """Get the display name of the metric unit."""
        return self.name.lower().replace("_per_second", "/s")

    @cached_property
    def info(self) -> BaseMetricUnitInfo:
        """Get the info for the metric unit."""
        return self._info  # type: ignore

    def convert_to(self, other_unit: "MetricUnitT", value: int | float) -> float:
        """Convert a value from this unit to another unit. This is a passthrough to the info class."""
        return self.info.convert_to(other_unit, value)


# We allow either an actual enum unit, or an info object that can act like a unit.
MetricUnitT: TypeAlias = BaseMetricUnit | BaseMetricUnitInfo


class MetricSizeUnitInfo(BaseMetricUnitInfo):
    """Information about a size unit for metrics."""

    long_name: str
    num_bytes: int

    def convert_to(self, other_unit: "MetricUnitT", value: int | float) -> float:
        """Convert a value from this unit to another unit."""
        if not isinstance(other_unit, MetricSizeUnit | MetricSizeUnitInfo):
            return super().convert_to(other_unit, value)

        return value * (self.num_bytes / other_unit.num_bytes)


class MetricSizeUnit(BaseMetricUnit):
    """Defines the size types for metrics."""

    BYTES = MetricSizeUnitInfo(
        tag="B",
        long_name="bytes",
        num_bytes=1,
    )
    KILOBYTES = MetricSizeUnitInfo(
        tag="KB",
        long_name="kilobytes",
        num_bytes=1024,
    )
    MEGABYTES = MetricSizeUnitInfo(
        tag="MB",
        long_name="megabytes",
        num_bytes=1024 * 1024,
    )
    GIGABYTES = MetricSizeUnitInfo(
        tag="GB",
        long_name="gigabytes",
        num_bytes=1024 * 1024 * 1024,
    )
    TERABYTES = MetricSizeUnitInfo(
        tag="TB",
        long_name="terabytes",
        num_bytes=1024 * 1024 * 1024 * 1024,
    )

    @cached_property
    def info(self) -> MetricSizeUnitInfo:
        """Get the info for the metric size unit."""
        return self._info  # type: ignore

    @cached_property
    def num_bytes(self) -> int:
        """The number of bytes in the metric size unit."""
        return self.info.num_bytes

    @cached_property
    def long_name(self) -> str:
        """The long name of the metric size unit."""
        return self.info.long_name


class MetricTimeUnitInfo(BaseMetricUnitInfo):
    """Information about a time unit for metrics."""

    long_name: str
    per_second: int


class MetricTimeUnit(BaseMetricUnit):
    """Defines the various time units that can be used for metrics, as well as the conversion factor to convert to other units."""

    NANOSECONDS = MetricTimeUnitInfo(
        tag="ns",
        long_name="nanoseconds",
        per_second=1_000_000_000,
    )
    MICROSECONDS = MetricTimeUnitInfo(
        tag="us",
        long_name="microseconds",
        per_second=1_000_000,
    )
    MILLISECONDS = MetricTimeUnitInfo(
        tag="ms",
        long_name="milliseconds",
        per_second=1_000,
    )
    SECONDS = MetricTimeUnitInfo(
        tag="sec",
        long_name="seconds",
        per_second=1,
    )

    @cached_property
    def info(self) -> MetricTimeUnitInfo:
        """Get the info for the metric time unit."""
        return self._info  # type: ignore

    @cached_property
    def per_second(self) -> int:
        """How many of these units there are in one second. Used as a common conversion factor to convert to other units."""
        return self.info.per_second

    @cached_property
    def long_name(self) -> str:
        """The long name of the metric time unit."""
        return self.info.long_name

    def convert_to(self, other_unit: "MetricUnitT", value: int | float) -> float:
        """Convert a value from this unit to another unit."""
        if not isinstance(other_unit, MetricTimeUnit | MetricTimeUnitInfo):
            return super().convert_to(other_unit, value)

        return value * (other_unit.per_second / self.per_second)


# Syntactic sugar for creating BaseMetricUnitInfo instances with a tag
def _unit(tag: str) -> BaseMetricUnitInfo:
    return BaseMetricUnitInfo(tag=tag)


class GenericMetricUnit(BaseMetricUnit):
    """Defines generic units for metrics. These dont have any extra information other than the tag, which is used for display purposes."""

    BLOCKS = _unit("blocks")
    COUNT = _unit("count")
    ERRORS = _unit("errors")
    IMAGE = _unit("image")
    IMAGES = _unit("images")
    GOODPUT_PER_WATT = _unit("good-req/s/W")
    JOULES_PER_REQUEST = _unit("joules/request")
    JOULES_PER_USER = _unit("joules/user")
    JOULE_SECONDS = _unit("J*s")
    MILLIJOULES_PER_TOKEN = _unit("mJ/token")
    PERCENT = _unit("%")
    RATIO = _unit("ratio")
    REQUESTS = _unit("requests")
    REQUESTS_PER_SECOND_PER_WATT = _unit("requests/sec/W")
    TOKENS = _unit("tokens")
    TOKENS_PER_SECOND_PER_WATT = _unit("tokens/sec/W")
    TOKENS_PER_JOULE = _unit("tokens/J")
    USER = _unit("user")
    USERS = _unit("users")
    VIDEO = _unit("video")
    VIDEOS = _unit("videos")


class PowerMetricUnitInfo(BaseMetricUnitInfo):
    """Information about a power unit for metrics."""

    long_name: str
    watts: float

    def convert_to(self, other_unit: "MetricUnitT", value: int | float) -> float:
        """Convert a value from this unit to another unit."""
        if not isinstance(other_unit, PowerMetricUnit | PowerMetricUnitInfo):
            return super().convert_to(other_unit, value)

        return value * (self.watts / other_unit.watts)


class PowerMetricUnit(BaseMetricUnit):
    """Defines power units for metrics."""

    WATT = PowerMetricUnitInfo(
        tag="W",
        long_name="watts",
        watts=1.0,
    )
    MILLIWATT = PowerMetricUnitInfo(
        tag="mW",
        long_name="milliwatts",
        watts=0.001,
    )

    @cached_property
    def info(self) -> PowerMetricUnitInfo:
        """Get the info for the power unit."""
        return self._info  # type: ignore

    @cached_property
    def watts(self) -> float:
        """The number of watts in the power unit."""
        return self.info.watts

    @cached_property
    def long_name(self) -> str:
        """The long name of the power unit."""
        return self.info.long_name


class EnergyMetricUnitInfo(BaseMetricUnitInfo):
    """Information about an energy unit for metrics."""

    long_name: str
    joules: float

    def convert_to(self, other_unit: "MetricUnitT", value: int | float) -> float:
        """Convert a value from this unit to another unit."""
        if not isinstance(other_unit, EnergyMetricUnit | EnergyMetricUnitInfo):
            return super().convert_to(other_unit, value)

        return value * (self.joules / other_unit.joules)


class EnergyMetricUnit(BaseMetricUnit):
    """Defines energy units for metrics."""

    JOULE = EnergyMetricUnitInfo(
        tag="J",
        long_name="joules",
        joules=1.0,
    )
    MILLIJOULE = EnergyMetricUnitInfo(
        tag="mJ",
        long_name="millijoules",
        joules=0.001,
    )
    MEGAJOULE = EnergyMetricUnitInfo(
        tag="MJ",
        long_name="megajoules",
        joules=1_000_000.0,
    )

    @cached_property
    def info(self) -> EnergyMetricUnitInfo:
        """Get the info for the energy unit."""
        return self._info  # type: ignore

    @cached_property
    def joules(self) -> float:
        """The number of joules in the energy unit."""
        return self.info.joules

    @cached_property
    def long_name(self) -> str:
        """The long name of the energy unit."""
        return self.info.long_name


class PlotMetricDirection(CaseInsensitiveStrEnum):
    """Direction indicating whether higher or lower metric values are better for plotting purposes."""

    HIGHER = "higher"
    """Higher values are better (e.g., throughput, accuracy)."""

    LOWER = "lower"
    """Lower values are better (e.g., latency, error rate)."""


class FrequencyMetricUnitInfo(BaseMetricUnitInfo):
    """Information about a frequency unit for metrics."""

    long_name: str
    hertz: float

    def convert_to(self, other_unit: "MetricUnitT", value: int | float) -> float:
        """Convert a value from this unit to another unit."""
        if not isinstance(other_unit, FrequencyMetricUnit | FrequencyMetricUnitInfo):
            return super().convert_to(other_unit, value)

        return value * (self.hertz / other_unit.hertz)


class FrequencyMetricUnit(BaseMetricUnit):
    """Defines frequency units for metrics."""

    HERTZ = FrequencyMetricUnitInfo(
        tag="Hz",
        long_name="hertz",
        hertz=1.0,
    )
    MEGAHERTZ = FrequencyMetricUnitInfo(
        tag="MHz",
        long_name="megahertz",
        hertz=1_000_000.0,
    )
    GIGAHERTZ = FrequencyMetricUnitInfo(
        tag="GHz",
        long_name="gigahertz",
        hertz=1_000_000_000.0,
    )

    @cached_property
    def info(self) -> FrequencyMetricUnitInfo:
        """Get the info for the frequency unit."""
        return self._info  # type: ignore

    @cached_property
    def hertz(self) -> float:
        """The number of hertz in the frequency unit."""
        return self.info.hertz

    @cached_property
    def long_name(self) -> str:
        """The long name of the frequency unit."""
        return self.info.long_name


class TemperatureMetricUnitInfo(BaseMetricUnitInfo):
    """Information about a temperature unit for metrics."""

    long_name: str
    celsius: float
    offset: float = 0.0

    def convert_to(self, other_unit: "MetricUnitT", value: int | float) -> float:
        """Convert a value from this unit to another unit."""
        if not isinstance(
            other_unit, TemperatureMetricUnit | TemperatureMetricUnitInfo
        ):
            return super().convert_to(other_unit, value)

        # Convert to Celsius first, then to target unit
        celsius_value = (value + self.offset) * self.celsius
        return (celsius_value / other_unit.celsius) - other_unit.offset


class TemperatureMetricUnit(BaseMetricUnit):
    """Defines temperature units for metrics."""

    CELSIUS = TemperatureMetricUnitInfo(
        tag="°C",
        long_name="celsius",
        celsius=1.0,
        offset=0.0,
    )
    FAHRENHEIT = TemperatureMetricUnitInfo(
        tag="°F",
        long_name="fahrenheit",
        celsius=5.0 / 9.0,
        offset=-32.0,
    )
    KELVIN = TemperatureMetricUnitInfo(
        tag="K",
        long_name="kelvin",
        celsius=1.0,
        offset=-273.15,
    )

    @cached_property
    def info(self) -> TemperatureMetricUnitInfo:
        """Get the info for the temperature unit."""
        return self._info  # type: ignore

    @cached_property
    def celsius(self) -> float:
        """The celsius conversion factor."""
        return self.info.celsius

    @cached_property
    def offset(self) -> float:
        """The offset for temperature conversion."""
        return self.info.offset

    @cached_property
    def long_name(self) -> str:
        """The long name of the temperature unit."""
        return self.info.long_name


class MetricConsoleGroup(CaseInsensitiveStrEnum):
    """Artifact-facing console group identifiers emitted by native metrics."""

    NONE = "none"
    """The metric is not displayed in the console output, but is still exported to files."""

    DEFAULT = "default"
    """The metric is displayed in the standard console metrics table."""

    USAGE = "usage"
    """API-reported usage token metrics (prompt, completion, total, etc.)."""

    CACHE = "cache"
    """Cache-related token metrics (e.g. prompt cache hits)."""

    PREDICTION = "prediction"
    """Speculative prediction token metrics (e.g. accepted/rejected prediction tokens)."""

    AUDIO = "audio"
    """Audio token metrics."""

    REASONING = "reasoning"
    """Reasoning token metrics."""

    EFFECTIVE = "effective"
    """Full-window time-weighted analyzer outputs (sweep-line throughput, concurrency,
    tokens-in-flight, plus the coordinated-omission-aware effective_latency)."""

    ACTIVE = "active"
    """Phase-active-only time-weighted analyzer outputs — throughput restricted to
    intervals where the relevant phase has at least one request in flight."""

    SPEC_DECODE = "spec_decode"
    """Speculative-decoding acceptance metrics (acceptance length, draft
    acceptance rate, accepted-per-verified, spec-decode steps). Rendered in a
    dedicated `Spec Decode` console section, followed by a one-line pooled
    accepted-draft histogram from a separate exporter."""

    GPU_POWER_EFFICIENCY_NVIDIA = "gpu_power_efficiency_nvidia"
    """NVIDIA cross-GPU power efficiency totals (power, energy, tokens/J,
    energy/user). Rendered in their own vendor-attributed console section rather
    than the main metrics table."""

    GPU_POWER_EFFICIENCY_AMD = "gpu_power_efficiency_amd"
    """AMD cross-GPU power efficiency totals (power, energy, tokens/J,
    energy/user). Rendered in their own vendor-attributed console section rather
    than the main metrics table."""
