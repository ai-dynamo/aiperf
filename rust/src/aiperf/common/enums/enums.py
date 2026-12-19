# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Self

from aiperf.common.enums.base_enums import CaseInsensitiveStrEnum


class CacheBustTarget(CaseInsensitiveStrEnum):
    """Where (and how) to inject a per-conversation cache-bust marker.

    ``system_prefix`` inserts the marker at token 0 of the prompt (most aggressive --
    defeats KV-cache prefix matching for the entire prompt); ``first_turn_prefix``
    inserts it at the start of the first user message, after the system prompt,
    which stays prefix-cacheable. Suffix variants append after existing content
    (preserves leading-prefix caching).
    """

    NONE = "none"
    SYSTEM_PREFIX = "system_prefix"
    SYSTEM_SUFFIX = "system_suffix"
    FIRST_TURN_PREFIX = "first_turn_prefix"
    FIRST_TURN_SUFFIX = "first_turn_suffix"
    WARMUP_ISOLATION_SYSTEM = "warmup_isolation_system"
    WARMUP_ISOLATION_FIRST_TURN = "warmup_isolation_first_turn"


class CreditPhase(CaseInsensitiveStrEnum):
    """The type of credit phase. This is used to identify which phase of the
    benchmark the credit is being used in, for tracking and reporting purposes."""

    WARMUP = "warmup"
    """The credit phase while the warmup is active. This is used to warm up the model and
    ensure that the model is ready to be profiled."""

    PROFILING = "profiling"
    """The credit phase while profiling is active. This is the primary phase of the
    benchmark, and what is used to calculate the final results."""


class PrometheusMetricType(CaseInsensitiveStrEnum):
    """Prometheus metric types as defined in the Prometheus exposition format.

    See: https://prometheus.io/docs/concepts/metric_types/
    """

    COUNTER = "counter"
    """Counter: A cumulative metric that represents a single monotonically increasing counter."""

    GAUGE = "gauge"
    """Gauge: A metric that represents a single numerical value that can arbitrarily go up and down."""

    HISTOGRAM = "histogram"
    """Histogram: Samples observations and counts them in configurable buckets."""

    SUMMARY = "summary"
    """Summary: Not supported for collection (quantiles are cumulative over server lifetime).

    Note: Summary metrics are intentionally skipped during collection because their
    quantiles are computed cumulatively over the entire server lifetime, making them
    unsuitable for benchmark-specific analysis. No major LLM inference servers use
    Summary metrics - they all use Histograms instead.
    """

    UNKNOWN = "unknown"
    """Unknown: Untyped metric (prometheus_client uses 'unknown' instead of 'untyped')."""

    @classmethod
    def _missing_(cls, value: Any) -> Self:
        """Handle unrecognized metric type values by returning UNKNOWN.

        Called automatically when constructing a PrometheusMetricType with a value
        that doesn't match any defined member. Attempts case-insensitive matching
        via parent class, then falls back to UNKNOWN for unrecognized types.

        This ensures robust parsing of Prometheus metrics where servers may expose
        non-standard or future metric types.

        Args:
            value: The value to match against enum members

        Returns:
            Matching enum member (case-insensitive) or PrometheusMetricType.UNKNOWN
        """
        try:
            return super()._missing_(value)
        except ValueError:
            return cls.UNKNOWN


class SystemState(CaseInsensitiveStrEnum):
    """State of the system as a whole.

    This is used to track the state of the system as a whole, and is used to
    determine what actions to take when a signal is received.
    """

    INITIALIZING = "initializing"
    """The system is initializing. This is the initial state."""

    CONFIGURING = "configuring"
    """The system is configuring services."""

    READY = "ready"
    """The system is ready to start profiling. This is a temporary state that should be
    followed by PROFILING."""

    PROFILING = "profiling"
    """The system is running a profiling run."""

    PROCESSING = "processing"
    """The system is processing results."""

    STOPPING = "stopping"
    """The system is stopping."""

    SHUTDOWN = "shutdown"
    """The system is shutting down. This is the final state."""

    @property
    def rank(self) -> int:
        """Position in the forward-only lifecycle, for monotonicity checks.

        Consumers (``AIPerfJob.status.subPhase``, dashboards) treat this as a
        forward-only sequence, so a late message from a cancelled component
        must not walk it backwards.
        """
        return _SYSTEM_STATE_ORDER[self]


_SYSTEM_STATE_ORDER: dict[SystemState, int] = {
    state: index
    for index, state in enumerate(
        (
            SystemState.INITIALIZING,
            SystemState.CONFIGURING,
            SystemState.READY,
            SystemState.PROFILING,
            SystemState.PROCESSING,
            SystemState.STOPPING,
            SystemState.SHUTDOWN,
        )
    )
}


# =============================================================================
# Shared configuration and artifact enum surface.
# =============================================================================
