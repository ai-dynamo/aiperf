# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Kubernetes environment configuration.

All settings can be configured via environment variables with the AIPERF_K8S_ prefix.
Resource settings per container type use AIPERF_K8S_{SERVICE}_{FIELD} naming.

Examples:
    AIPERF_K8S_SYSTEM_CONTROLLER_CPU=250m
    AIPERF_K8S_RESULTS_SIDECAR_MEMORY=256Mi
    AIPERF_K8S_WORKER_POD_MEMORY=8Gi
    AIPERF_K8S_HEALTH_INITIAL_DELAY_SECONDS=10

See also: ``aiperf_kube::operator::config`` (the native operator's own process
tunables) and ``aiperf.common.environment.Environment`` (shared AIPerf runtime).
"""

from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

__all__ = [
    "CONTROLLER_RESOURCE_KEYS",
    "K8sEnvironment",
]


CONTROLLER_RESOURCE_KEYS = (
    "SYSTEM_CONTROLLER",
    "RESULTS_SIDECAR",
)
"""Resource settings for the native controller and its results sidecar."""


class ResourceSettings(BaseSettings):
    """Container resource settings (CPU/memory).

    Used by resource_mode to produce Kubernetes resource specs:
    - guaranteed: requests == limits (Guaranteed QoS)
    - burstable: requests only, no limits (Burstable QoS)
    - none: omits the resources block entirely
    """

    CPU: str = Field(description="CPU request (and limit in guaranteed mode)")
    MEMORY: str = Field(description="Memory request (and limit in guaranteed mode)")

    def to_k8s_resources(self, *, burstable: bool = False) -> dict[str, dict[str, str]]:
        """Convert to Kubernetes resource spec.

        Args:
            burstable: If True, emit requests only (no limits). Containers can
                burst beyond the request without being OOM-killed by cgroup.
        """
        resources: dict[str, dict[str, str]] = {
            "requests": {"cpu": self.CPU, "memory": self.MEMORY},
        }
        if not burstable:
            resources["limits"] = {"cpu": self.CPU, "memory": self.MEMORY}
        return resources


def _resource_settings(
    env_prefix: str,
    cpu: str,
    memory: str,
) -> ResourceSettings:
    """Create a ResourceSettings instance with the given env prefix and defaults.

    Each instance reads from AIPERF_K8S_{env_prefix}_{FIELD} environment
    variables, falling back to the provided defaults.
    """
    cls = type(
        f"_{env_prefix.rstrip('_')}Settings",
        (ResourceSettings,),
        {
            "__annotations__": {
                "CPU": str,
                "MEMORY": str,
            },
            "model_config": SettingsConfigDict(env_prefix=f"AIPERF_K8S_{env_prefix}"),
            "CPU": Field(
                default=cpu, description="CPU request and limit (Guaranteed QoS)"
            ),
            "MEMORY": Field(
                default=memory, description="Memory request and limit (Guaranteed QoS)"
            ),
        },
    )
    return cls()


class _HealthProbeSettings(BaseSettings):
    """Health probe configuration for all containers."""

    model_config = SettingsConfigDict(env_prefix="AIPERF_K8S_HEALTH_")

    INITIAL_DELAY_SECONDS: int = Field(
        default=5,
        ge=0,
        le=300,
        description="Seconds before starting probes after container starts",
    )
    PERIOD_SECONDS: int = Field(
        default=10,
        ge=1,
        le=300,
        description="Interval in seconds between probe checks",
    )
    TIMEOUT_SECONDS: int = Field(
        default=5, ge=1, le=60, description="Seconds before probe times out"
    )
    FAILURE_THRESHOLD: int = Field(
        default=10,
        ge=1,
        le=20,
        description="Consecutive failures before container is restarted/marked unready",
    )
    SUCCESS_THRESHOLD: int = Field(
        default=1,
        ge=1,
        le=10,
        description="Consecutive successes before container is marked healthy",
    )
    STARTUP_PERIOD_SECONDS: int = Field(
        default=5,
        ge=1,
        le=30,
        description="Interval between startup probe checks",
    )
    STARTUP_FAILURE_THRESHOLD: int = Field(
        default=30,
        ge=1,
        le=120,
        description="Consecutive startup probe failures before pod is killed. "
        "Total startup time = STARTUP_PERIOD_SECONDS * STARTUP_FAILURE_THRESHOLD",
    )


class _PortSettings(BaseSettings):
    """Ports exposed by the native controller and results sidecar."""

    model_config = SettingsConfigDict(env_prefix="AIPERF_K8S_PORT_")

    API_SERVICE: int = Field(
        default=9090, ge=1, le=65535, description="Native controller API port"
    )
    RESULTS_SIDECAR: int = Field(
        default=9091,
        ge=1,
        le=65535,
        description="Results sidecar port for serving exported files after controller failure",
    )


class _JobSetSettings(BaseSettings):
    """JobSet-level configuration."""

    model_config = SettingsConfigDict(env_prefix="AIPERF_K8S_JOBSET_")

    TTL_SECONDS_AFTER_FINISHED: int | None = Field(
        default=300,
        ge=0,
        description="Seconds to keep JobSet after completion (None to disable)",
    )
    DIRECT_MODE_TTL_SECONDS: int = Field(
        default=28800,
        ge=0,
        description="TTL for operator-less (direct) deployments. Pods stay alive "
        "for manual results retrieval. Default 8 hours (28800s).",
    )
    CONTROLLER_BACKOFF_LIMIT: int = Field(
        default=0,
        ge=0,
        le=10,
        description="Job backoff limit for controller (0 = no retries)",
    )
    WORKER_BACKOFF_LIMIT: int = Field(
        default=20,
        ge=0,
        le=20,
        description="Job backoff limit for workers (allows retries for transient failures)",
    )
    PATCH_INTERVAL: float = Field(
        default=10.0,
        ge=0.1,
        le=600.0,
        description="Interval in seconds between controller patches of JobSet progress annotations",
    )
    CONFIG_MOUNT_PATH: str = Field(
        default="/etc/aiperf", description="Path to mount ConfigMap with configs"
    )
    DATASETS_PATH: str = Field(
        default="/aiperf/datasets",
        description="Shared dataset path mounted into native benchmark roles",
    )
    SWEEP_AGGREGATE_INLINE_MAX_BYTES: int = Field(
        default=600_000,
        ge=10_000,
        le=900_000,
        description="Max encoded size of the AIPerfSweep aggregate bundle inlined "
        "into status.aggregate. K8s rejects CR patches over ~1 MiB with HTTP 413; "
        "if the bundle exceeds this cap, the sweep-controller drops `confidence` "
        "(the largest contributor on big sweeps) and relies on the disk-backed "
        "results sidecar to serve the full document. Default 600 KB leaves headroom "
        "for status fields and apiserver framing under the 1 MiB ceiling.",
    )
    KUEUE_DEFAULT_QUEUE_NAME: str = Field(
        default="",
        description="Operator-side default for Kueue gang-scheduling. When the "
        "AIPerfJob CR's spec.scheduling.queue_name is unset, the JobSet manifest "
        "falls back to this value. When non-empty, the JobSet gets the "
        "kueue.x-k8s.io/queue-name label, which Kueue's JobSet integration uses "
        "to admit the workload as a unit (gang-scheduling: controller + all "
        "worker pods admitted atomically, or none). Safe to leave unset on "
        "clusters without Kueue — the label is then never added. Set to e.g. "
        "'aiperf-lq' on clusters where Kueue is installed and a LocalQueue "
        "of that name exists in the benchmark namespace.",
    )
    KUEUE_DEFAULT_PRIORITY_CLASS: str = Field(
        default="",
        description="Operator-side default for Kueue WorkloadPriorityClass. "
        "Companion to KUEUE_DEFAULT_QUEUE_NAME. When unset, the JobSet gets "
        "no kueue.x-k8s.io/priority-class label and Kueue's default fairness "
        "applies.",
    )


class _ControllerHeartbeatSettings(BaseSettings):
    """Controller progress heartbeat policy shared with the operator."""

    model_config = SettingsConfigDict(env_prefix="AIPERF_K8S_CONTROLLER_HEARTBEAT_")

    INTERVAL_SECONDS: float = Field(
        default=10.0,
        gt=0.0,
        le=600.0,
        description="Interval in seconds between controller progress heartbeats",
    )
    EXPIRY_SECONDS: float = Field(
        default=30.0,
        gt=0.0,
        le=3600.0,
        description="Seconds without a controller progress heartbeat before expiry. "
        "Must be at least twice INTERVAL_SECONDS.",
    )

    @model_validator(mode="after")
    def _validate_expiry(self) -> "_ControllerHeartbeatSettings":
        if self.EXPIRY_SECONDS < 2 * self.INTERVAL_SECONDS:
            raise ValueError("EXPIRY_SECONDS must be at least twice INTERVAL_SECONDS")
        return self


class _ControllerPodReadySettings(BaseSettings):
    """Controller pod readiness polling policy."""

    model_config = SettingsConfigDict(env_prefix="AIPERF_K8S_CONTROLLER_POD_READY_")

    TIMEOUT_SECONDS: float = Field(
        default=300.0,
        gt=0.0,
        le=86400.0,
        description="Maximum seconds to wait for the controller pod to reach Running.",
    )
    POLL_INTERVAL_SECONDS: float = Field(
        default=2.0,
        gt=0.0,
        le=300.0,
        description="Seconds between controller pod readiness polls.",
    )
    STATUS_LOG_INTERVAL_SECONDS: float = Field(
        default=10.0,
        gt=0.0,
        le=3600.0,
        description="Seconds between controller pod readiness status log lines.",
    )


class _CredentialRetrySettings(BaseSettings):
    """Retry policy for recoverable Kubernetes credential failures."""

    model_config = SettingsConfigDict(env_prefix="AIPERF_K8S_CREDENTIAL_RETRY_")

    INITIAL_BACKOFF_SECONDS: float = Field(
        default=2.0,
        gt=0.0,
        le=3600.0,
        description="Initial delay before retrying a Kubernetes credential failure.",
    )
    BACKOFF_MULTIPLIER: float = Field(
        default=2.0,
        ge=1.0,
        le=100.0,
        description="Multiplier applied after each Kubernetes credential retry.",
    )
    MAX_BACKOFF_SECONDS: float = Field(
        default=15.0,
        gt=0.0,
        le=3600.0,
        description="Maximum delay between Kubernetes credential retries.",
    )

    @model_validator(mode="after")
    def _validate_backoff_range(self) -> "_CredentialRetrySettings":
        if self.INITIAL_BACKOFF_SECONDS > self.MAX_BACKOFF_SECONDS:
            raise ValueError(
                "INITIAL_BACKOFF_SECONDS must be less than or equal to "
                "MAX_BACKOFF_SECONDS"
            )
        return self


class _ResultRetrievalSettings(BaseSettings):
    """Kubernetes result retrieval timeouts and retry policy."""

    model_config = SettingsConfigDict(env_prefix="AIPERF_K8S_RESULTS_")

    REQUEST_TIMEOUT_SECONDS: float = Field(
        default=30.0,
        gt=0.0,
        le=86400.0,
        description="Timeout in seconds for short controller result API requests",
    )
    CONTROL_REQUEST_TIMEOUT_SECONDS: float = Field(
        default=10.0,
        gt=0.0,
        le=86400.0,
        description="Timeout in seconds for result retrieval control requests",
    )
    DOWNLOAD_TIMEOUT_SECONDS: float = Field(
        default=300.0,
        gt=0.0,
        le=86400.0,
        description="Timeout in seconds for bulk result artifact downloads",
    )
    KUBECTL_COPY_TIMEOUT_SECONDS: float = Field(
        default=1800.0,
        gt=0.0,
        le=86400.0,
        description="Timeout in seconds for kubectl result artifact copies",
    )
    DOWNLOAD_MAX_RETRIES: int = Field(
        default=2,
        ge=0,
        le=20,
        description="Maximum retries for individual result artifact downloads",
    )


class _ProgressStreamSettings(BaseSettings):
    """Settings for the operator's controller-progress WebSocket proxy."""

    model_config = SettingsConfigDict(env_prefix="AIPERF_K8S_PROGRESS_STREAM_")

    WS_INITIAL_BACKOFF_SECONDS: float = Field(
        default=1.0,
        ge=0.1,
        le=60.0,
        description="Initial reconnect backoff after a WebSocket transport error.",
    )
    WS_MAX_BACKOFF_SECONDS: float = Field(
        default=30.0,
        ge=1.0,
        le=300.0,
        description="Cap on the exponential reconnect backoff.",
    )
    WS_HEARTBEAT_SECONDS: int = Field(
        default=30,
        ge=1,
        le=300,
        description="Seconds between aiohttp WebSocket heartbeats.",
    )
    WS_MAX_RETRIES: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Maximum WebSocket reconnection attempts before failing.",
    )

    @model_validator(mode="after")
    def _validate_backoff_range(self) -> "_ProgressStreamSettings":
        if self.WS_INITIAL_BACKOFF_SECONDS > self.WS_MAX_BACKOFF_SECONDS:
            raise ValueError(
                "WS_INITIAL_BACKOFF_SECONDS must be less than or equal to "
                "WS_MAX_BACKOFF_SECONDS"
            )
        return self


class _DiagnosisSettings(BaseSettings):
    """Thresholds for the native operator's benchmark-diagnosis heuristics."""

    model_config = SettingsConfigDict(env_prefix="AIPERF_K8S_DIAGNOSIS_")

    STALLED_PENDING_THRESHOLD_SECONDS: float = Field(
        default=60.0,
        ge=1.0,
        le=3600.0,
        description="Pending job is flagged as stalled after this many seconds.",
    )
    STALLED_RUNNING_THRESHOLD_SECONDS: float = Field(
        default=30.0,
        ge=1.0,
        le=3600.0,
        description="Running job with no throughput and no completed requests is "
        "flagged as stalled after this many seconds.",
    )
    HIGH_ERROR_RATE_THRESHOLD: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
        description="Error rate (0.0-1.0) above which a high-error-rate finding "
        "is reported.",
    )
    FAIL_ABOVE_ERROR_RATE: float = Field(
        default=1.0,
        gt=0.0,
        le=1.0,
        description="Error rate (0.0-1.0) at or above which a finished benchmark "
        "is reported as Failed instead of Completed. Defaults to 1.0, so only a "
        "run in which every single request errored is failed outright; a run "
        "that merely errored heavily still completes and is flagged by the "
        "high-error-rate diagnosis. Lower it to enforce a stricter success bar.",
    )
    HIGH_LATENCY_P99_MULTIPLIER: float = Field(
        default=10.0,
        ge=1.0,
        le=1000.0,
        description="Multiplier on average latency above which p99 is flagged "
        "as a tail-latency outlier.",
    )


class _WatchdogSettings(BaseSettings):
    """Thresholds for the operator's pod-health monitor.

    These settings keep the operator's startup-failure policy configurable for
    clusters with slow image pulls or intentionally restart-tolerant workloads.
    """

    model_config = SettingsConfigDict(env_prefix="AIPERF_K8S_WATCHDOG_")

    POLL_INTERVAL_SECONDS: float = Field(
        default=5.0,
        ge=0.0,
        le=300.0,
        description="Seconds between operator pod-health monitor polls.",
    )
    STATUS_INTERVAL_SECONDS: float = Field(
        default=10.0,
        ge=0.0,
        le=3600.0,
        description="Seconds between operator pod-health monitor status log lines.",
    )
    PENDING_THRESHOLD_SECONDS: float = Field(
        default=30.0,
        ge=1.0,
        le=3600.0,
        description=(
            "Seconds a pod startup blocker may remain stable before the "
            "operator raises a warning."
        ),
    )
    PENDING_CRITICAL_THRESHOLD_SECONDS: float = Field(
        default=90.0,
        ge=1.0,
        le=3600.0,
        description=(
            "Seconds a pod startup blocker may remain stable before escalation "
            "to critical. The operator fails only known non-recoverable image, "
            "configuration, crash-loop, or structural scheduling blockers; "
            "capacity-related scheduling remains retryable."
        ),
    )
    CRASHLOOP_RESTART_THRESHOLD: int = Field(
        default=2,
        ge=1,
        le=100,
        description=(
            "Container restart count at which a crash-loop warning is raised "
            "and the operator may treat a stable CrashLoopBackOff as terminal."
        ),
    )
    EVENT_CHECK_INTERVAL_TICKS: int = Field(
        default=3,
        ge=1,
        le=1000,
        description="Watchdog ticks between Kubernetes event checks.",
    )
    RESOURCE_CHECK_INTERVAL_TICKS: int = Field(
        default=6,
        ge=1,
        le=1000,
        description="Watchdog ticks between pod resource-usage checks.",
    )


class _K8sEnvironment(BaseSettings):
    """Root Kubernetes environment configuration.

    Loads configuration from environment variables with the AIPERF_K8S_ prefix.
    Resource settings per container type are created via _resource_settings()
    with service-specific env prefixes and defaults.
    """

    model_config = SettingsConfigDict(
        env_prefix="AIPERF_K8S_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="allow",
    )

    # Resources apply directly to the three current Kubernetes workload roles.
    SYSTEM_CONTROLLER: ResourceSettings = Field(
        default_factory=lambda: _resource_settings(
            "SYSTEM_CONTROLLER_", "75m", "192Mi"
        ),
        description="Native controller container resources",
    )
    SWEEP_CONTROLLER: ResourceSettings = Field(
        default_factory=lambda: _resource_settings("SWEEP_CONTROLLER_", "75m", "512Mi"),
        description="Sweep-controller container resources",
    )
    RESULTS_SIDECAR: ResourceSettings = Field(
        default_factory=lambda: _resource_settings("RESULTS_SIDECAR_", "25m", "192Mi"),
        description="Results sidecar resources for serving exported files",
    )
    WORKER_POD: ResourceSettings = Field(
        default_factory=lambda: _resource_settings("WORKER_POD_", "3350m", "6Gi"),
        description="Native worker-group container resources",
    )

    SHARE_PROCESS_NAMESPACE: bool = Field(
        default=False,
        description="When true, JobSet pods spawned by the operator set "
        "podSpec.shareProcessNamespace=true so all containers share a PID "
        "namespace. Enables cross-container `kubectl exec kill -9 <pid>` "
        "for chaos-testing workflows. Keep false in production; chaos "
        "fixtures flip it on via AIPERF_K8S_SHARE_PROCESS_NAMESPACE=true.",
    )

    CONTROLLER_HTTP_URL_OVERRIDE: str | None = Field(
        default=None,
        description="Chaos-test hook: when set, the operator's progress-client "
        "uses this base URL (scheme+host+port, e.g. "
        "http://toxiproxy.aiperf-chaos-toxiproxy.svc:20002) instead of the "
        "per-CR JobSet pod DNS + API_SERVICE port for controller HTTP calls. "
        "Production MUST leave unset — it collapses multi-job isolation "
        "because every CR funnels through the same URL. Chaos fixtures set "
        "it via AIPERF_K8S_CONTROLLER_HTTP_URL_OVERRIDE to steer traffic "
        "through toxiproxy for latency/blackhole injection.",
    )
    APISERVER_TLS_SERVER_NAME_OVERRIDE: str | None = Field(
        default=None,
        description="Chaos-test hook: when KUBERNETES_SERVICE_HOST points at an "
        "L4 proxy rather than kubernetes.default.svc, verify the apiserver "
        "certificate against this hostname while still dialing the proxy. "
        "Production MUST leave unset; C15 sets it to kubernetes.default.svc.",
    )
    RESULTS_SIDECAR_LOG_LEVEL: Literal[
        "critical", "error", "warning", "info", "debug", "trace"
    ] = Field(
        default="info",
        description="Accepted results-sidecar log level injected into controller results sidecars.",
    )

    # Non-resource settings
    HEALTH: _HealthProbeSettings = Field(
        default_factory=_HealthProbeSettings,
        description="Health probe configuration",
    )
    PORTS: _PortSettings = Field(
        default_factory=_PortSettings,
        description="Container port assignments",
    )
    JOBSET: _JobSetSettings = Field(
        default_factory=_JobSetSettings,
        description="JobSet-level configuration",
    )
    CONTROLLER_HEARTBEAT: _ControllerHeartbeatSettings = Field(
        default_factory=_ControllerHeartbeatSettings,
        description="Controller progress heartbeat policy",
    )
    CONTROLLER_POD_READY: _ControllerPodReadySettings = Field(
        default_factory=_ControllerPodReadySettings,
        description="Controller pod readiness polling policy",
    )
    CREDENTIAL_RETRY: _CredentialRetrySettings = Field(
        default_factory=_CredentialRetrySettings,
        description="Kubernetes credential recovery retry policy",
    )
    RESULTS: _ResultRetrievalSettings = Field(
        default_factory=_ResultRetrievalSettings,
        description="Kubernetes result retrieval settings",
    )
    PROGRESS_STREAM: _ProgressStreamSettings = Field(
        default_factory=_ProgressStreamSettings,
        description="Progress-stream WebSocket reconnect tunables",
    )

    DIAGNOSIS: _DiagnosisSettings = Field(
        default_factory=_DiagnosisSettings,
        description="Benchmark-metric diagnosis thresholds",
    )

    WATCHDOG: _WatchdogSettings = Field(
        default_factory=_WatchdogSettings,
        description="Watchdog pod-health thresholds",
    )


# Global singleton instance
K8sEnvironment = _K8sEnvironment()
