# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kubernetes label, annotation, and container-name constants.

Defined in this dependency-free module so manifest-generation and operator
code can import them without circular dependencies.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Kubernetes ConfigMap data limit. Kept in this dependency-free module so
# native-run placement can import it without pulling in the Python Config-v2
# resource layer.
CONFIGMAP_MAX_SIZE_BYTES = 1_048_576


@dataclass(frozen=True)
class JobSetLabels:
    """Label keys from the JobSet controller (jobset.sigs.k8s.io)."""

    POD_INDEX: str = "jobset.sigs.k8s.io/job-index"
    """Pod index within the job."""

    JOBSET_NAME: str = "jobset.sigs.k8s.io/jobset-name"
    """Owning JobSet resource name."""

    REPLICATED_JOB_NAME: str = "jobset.sigs.k8s.io/replicatedjob-name"
    """Replicated job name within the JobSet."""


@dataclass(frozen=True)
class AIPerfLabels:
    """Label keys and values used to identify AIPerf resources."""

    APP_KEY: str = "app"
    """Standard app label key."""

    APP_VALUE: str = "aiperf"
    """Standard app label value."""

    JOB_ID: str = "aiperf.nvidia.com/job-id"
    """Unique benchmark job identifier."""

    NAME: str = "aiperf.nvidia.com/name"
    """Human-readable benchmark name."""

    PARENT: str = "aiperf.nvidia.com/parent"
    """Parent resource name."""

    TRIAL: str = "aiperf.nvidia.com/trial"
    """Trial number for repeated runs."""

    SELECTOR: str = "app=aiperf"
    """Label selector string for filtering AIPerf pods."""


@dataclass(frozen=True)
class Annotations:
    """Annotation keys used on AIPerf Kubernetes resources."""

    MODEL: str = "aiperf.nvidia.com/model"
    """Target model name for the benchmark."""

    ENDPOINT: str = "aiperf.nvidia.com/endpoint"
    """Target inference endpoint URL."""

    BENCHMARK_COMPLETE: str = "aiperf.nvidia.com/benchmark-complete"
    """Marks the benchmark as finished."""

    COMPLETION_CLAIMED: str = "aiperf.nvidia.com/completion-claimed"
    """Set by the operator when handle_completion begins for a job.

    Durable marker that survives operator pod restart so the completion
    branch is not re-entered if the previous run crashed before phase
    reached Completed."""

    STARTUP_FAILURE_CLAIMED: str = "aiperf.nvidia.com/startup-failure-claimed"
    """Durably assigns stable-startup failure cleanup to the operator.

    The value is the exact ``status.startupIssue.fingerprint``. The claim is
    mutually exclusive with ``COMPLETION_CLAIMED`` so cleanup cannot race a
    successful controller completion path.
    """

    CONTROLLER_HEARTBEAT: str = "aiperf.nvidia.com/controller-heartbeat"
    """RFC3339 timestamp of the latest direct controller status push."""


@dataclass(frozen=True)
class ProgressAnnotations:
    """Progress annotations patched onto the JobSet during benchmark execution.

    External tools can observe benchmark progress without connecting to the
    controller pod's API.
    """

    PHASE: str = "aiperf.nvidia.com/progress-phase"
    """Current benchmark phase name."""

    PERCENT: str = "aiperf.nvidia.com/progress-percent"
    """Completion percentage of the current phase."""

    REQUESTS: str = "aiperf.nvidia.com/progress-requests"
    """Completed and total request counts."""

    STATUS: str = "aiperf.nvidia.com/progress-status"
    """Human-readable status summary."""

    SYSTEM_STATE: str = "aiperf.nvidia.com/system-state"
    """Controller-side outer-lifecycle state (initializing/configuring/ready/
    profiling/processing/stopping/shutdown). Mirror of status.subPhase, exposed
    as an annotation so kubectl one-liner watchers can poll without parsing
    status objects."""


@dataclass(frozen=True)
class Containers:
    """Container names used in pod specs and CLI commands."""

    RESULTS_SIDECAR: str = "results-sidecar"
    """Lightweight sidecar serving exported result artifacts."""

    CONTROLLER: str = "controller"
    """Native benchmark controller launched by the Python Kubernetes operator."""

    WORKER_GROUP: str = "worker-group"
    """Native distributed worker group."""


@dataclass(frozen=True)
class KueueLabels:
    """Label keys for Kueue queue integration."""

    QUEUE_NAME: str = "kueue.x-k8s.io/queue-name"
    """Kueue local queue name for job admission."""

    PRIORITY_CLASS: str = "kueue.x-k8s.io/priority-class"
    """Kueue priority class for scheduling priority."""


# Default namespace for the aiperf-operator install. Matches the Helm chart's
# README install command (`helm install ... -n aiperf-system`). OperatorEnvironment
# uses it for the default results-server URL; chart-consistency checks and
# Kubernetes test/audit tooling use it as their install-namespace baseline.
# Explicit operator namespace/URL settings override these chart-default values.
DEFAULT_OPERATOR_NAMESPACE = "aiperf-system"

# Every ``patch_namespaced_*`` call MUST pass one of these as ``_content_type``
# rather than relying on the kubernetes_asyncio default. Pair
# JSON_PATCH_CONTENT_TYPE with a list of RFC 6902 operations and
# MERGE_PATCH_CONTENT_TYPE with a dict.
JSON_PATCH_CONTENT_TYPE = "application/json-patch+json"
MERGE_PATCH_CONTENT_TYPE = "application/merge-patch+json"

# RFC 1123 name shapes Kubernetes requires. Namespaces are DNS labels;
# object metadata.name (AIPerfJob, AIPerfSweep, JobSet) is a DNS subdomain,
# where each dot-separated label is non-empty and alphanumeric-bounded --
# so no traversal segment, scheme, port, or credential can match. These live
# here, in the dependency-free module, because both the operator's HTTP path
# validators and the DNS-name builders in jobset.py must agree on them.
DNS_LABEL_RE = re.compile(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$")
DNS_LABEL_MAX = 63
DNS_SUBDOMAIN_RE = re.compile(
    r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?(\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*$"
)
DNS_SUBDOMAIN_MAX = 253
