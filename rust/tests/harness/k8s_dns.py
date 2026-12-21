# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Controller pod DNS hostname for a JobSet, for the cluster test harness.

The native owner is the kube crate's operator ``objects::names`` module
(``controller_dns_name``). The chaos suites need the same host to point
toxiproxy at the deployed controller.
"""

from __future__ import annotations

from aiperf.kubernetes.constants import (
    DNS_LABEL_MAX,
    DNS_LABEL_RE,
    DNS_SUBDOMAIN_MAX,
    DNS_SUBDOMAIN_RE,
)


def controller_dns_name(jobset_name: str, namespace: str) -> str:
    """Build the controller pod DNS hostname for a JobSet.

    JobSet with enableDNSHostnames creates a headless service with the same name
    as the JobSet, and pods get DNS names like:
    {jobset-name}-{job-name}-{job-index}-{pod-index}.{jobset-name}.{namespace}.svc.cluster.local

    Since we have exactly 1 controller replica with 1 pod, indices are always 0-0.

    Both inputs are validated against the RFC 1123 shapes Kubernetes itself
    enforces, matching the native ``controller_dns_name``.

    Args:
        jobset_name: The JobSet resource name.
        namespace: Kubernetes namespace.

    Returns:
        Fully qualified DNS hostname for the controller pod.

    Raises:
        ValueError: ``jobset_name`` is not a DNS-1123 subdomain, or
            ``namespace`` is not a DNS-1123 label.
    """
    if not jobset_name or len(jobset_name) > DNS_SUBDOMAIN_MAX:
        raise ValueError(
            f"Invalid JobSet name {jobset_name!r}: Kubernetes object names are "
            f"DNS-1123 subdomains of 1-{DNS_SUBDOMAIN_MAX} characters"
        )
    if not DNS_SUBDOMAIN_RE.match(jobset_name):
        raise ValueError(
            f"Invalid JobSet name {jobset_name!r}: Kubernetes object names are "
            "DNS-1123 subdomains (lowercase alphanumeric, '-' or '.')"
        )
    if not namespace or len(namespace) > DNS_LABEL_MAX:
        raise ValueError(
            f"Invalid namespace {namespace!r}: Kubernetes namespaces are "
            f"DNS-1123 labels of 1-{DNS_LABEL_MAX} characters"
        )
    if not DNS_LABEL_RE.match(namespace):
        raise ValueError(
            f"Invalid namespace {namespace!r}: Kubernetes namespaces are "
            "DNS-1123 labels (lowercase alphanumeric or '-')"
        )
    return f"{jobset_name}-controller-0-0.{jobset_name}.{namespace}.svc.cluster.local"
