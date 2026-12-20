# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Isolated HTTP-origin lifecycle for Kubernetes acceptance tests.

Each deployer owns one uniquely labelled ConfigMap, Deployment, and Service in a
caller-owned namespace. The ConfigMap must contain ``origin.py`` and may contain
other non-secret fixture files; all are mounted read-only under ``/fixture``.
Callers choose a unique resource name, request the ``origin_images`` fixture to
build/load the image lazily, and must run :meth:`OriginDeployer.cleanup` in
``finally``. No cluster-scoped or shared origin resource is created.
"""

from __future__ import annotations

import re
import tempfile
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from aiperf.common.aiperf_logger import AIPerfLogger
from tests.kubernetes.helpers.kubectl import KubectlClient

logger = AIPerfLogger(__name__)

_OWNER_LABEL = "aiperf.nvidia.com/acceptance-owner"
_APP_LABEL = "app.kubernetes.io/name"
_CONFIG_MAP_KEY_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_RESOURCES = ("configmap", "deployment", "service")


class OriginDeployer:
    """Deploy and clean up one test-owned origin service.

    ``files`` contains non-secret ConfigMap values and must include the Python
    entrypoint as ``origin.py``. The image's fixed tini entrypoint executes that
    file with isolated Python. No Secret objects or external credentials are
    created by this helper.
    """

    def __init__(
        self,
        kubectl: KubectlClient,
        namespace: str,
        name: str,
        *,
        image: str = "aiperf-k8s-origin:latest",
        image_pull_policy: str = "Never",
        port: int = 8000,
    ) -> None:
        if not 1 <= port <= 65535:
            raise ValueError(f"Origin port must be in 1..65535, got {port}")
        self.kubectl = kubectl
        self.namespace = namespace
        self.name = name
        self.image = image
        self.image_pull_policy = image_pull_policy
        self.port = port
        self._owner_id = uuid.uuid4().hex
        self._selector = f"{_APP_LABEL}={self.name},{_OWNER_LABEL}={self._owner_id}"

    @property
    def url(self) -> str:
        """Cluster-local base URL for the deployed Service."""
        return f"http://{self.name}.{self.namespace}.svc.cluster.local:{self.port}"

    def _labels(self) -> dict[str, str]:
        return {
            _APP_LABEL: self.name,
            "app.kubernetes.io/managed-by": "aiperf-kind-acceptance",
            _OWNER_LABEL: self._owner_id,
        }

    def _metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "namespace": self.namespace,
            "labels": self._labels(),
        }

    def _manifests(self, files: Mapping[str, str]) -> dict[str, dict[str, Any]]:
        labels = self._labels()
        return {
            "configmap": {
                "apiVersion": "v1",
                "kind": "ConfigMap",
                "metadata": self._metadata(),
                "data": dict(sorted(files.items())),
            },
            "deployment": {
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "metadata": self._metadata(),
                "spec": {
                    "replicas": 1,
                    "selector": {"matchLabels": labels},
                    "template": {
                        "metadata": {"labels": labels},
                        "spec": {
                            "automountServiceAccountToken": False,
                            "securityContext": {
                                "seccompProfile": {"type": "RuntimeDefault"},
                                "runAsNonRoot": True,
                                "runAsUser": 10001,
                                "runAsGroup": 10001,
                            },
                            "containers": [
                                {
                                    "name": "origin",
                                    "image": self.image,
                                    "imagePullPolicy": self.image_pull_policy,
                                    "ports": [
                                        {
                                            "name": "http",
                                            "containerPort": self.port,
                                        }
                                    ],
                                    "readinessProbe": {
                                        "tcpSocket": {"port": self.port},
                                        "initialDelaySeconds": 1,
                                        "periodSeconds": 1,
                                        "timeoutSeconds": 1,
                                        "failureThreshold": 120,
                                    },
                                    "securityContext": {
                                        "allowPrivilegeEscalation": False,
                                        "readOnlyRootFilesystem": True,
                                        "capabilities": {"drop": ["ALL"]},
                                    },
                                    "resources": {
                                        "requests": {"cpu": "50m", "memory": "64Mi"},
                                        "limits": {"cpu": "500m", "memory": "256Mi"},
                                    },
                                    "volumeMounts": [
                                        {
                                            "name": "fixture",
                                            "mountPath": "/fixture",
                                            "readOnly": True,
                                        },
                                        {"name": "tmp", "mountPath": "/tmp"},
                                    ],
                                }
                            ],
                            "volumes": [
                                {
                                    "name": "fixture",
                                    "configMap": {"name": self.name},
                                },
                                {"name": "tmp", "emptyDir": {}},
                            ],
                            "terminationGracePeriodSeconds": 10,
                        },
                    },
                },
            },
            "service": {
                "apiVersion": "v1",
                "kind": "Service",
                "metadata": self._metadata(),
                "spec": {
                    "selector": labels,
                    "ports": [
                        {
                            "name": "http",
                            "port": self.port,
                            "targetPort": self.port,
                        }
                    ],
                },
            },
        }

    async def _create(self, resource: str, manifest: dict[str, Any]) -> None:
        """Atomically create one object; never apply over an existing object."""
        with tempfile.TemporaryDirectory(prefix="aiperf-origin-") as directory:
            path = Path(directory) / f"{resource}.yaml"
            path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
            result = await self.kubectl.run(
                "create",
                "-f",
                str(path),
                namespace=self.namespace,
                check=False,
            )
        if result.returncode != 0:
            raise RuntimeError(
                f"Failed to create {resource} {self.namespace}/{self.name}: "
                f"{result.stderr.strip()}"
            )

    async def deploy(
        self,
        files: Mapping[str, str],
        *,
        readiness_timeout: int = 120,
    ) -> None:
        """Create the three owned resources and wait for a ready Deployment.

        Atomic ``kubectl create`` rejects any existing object with the requested
        name instead of adopting it, including one created by a racing actor.
        Failure during creation or readiness triggers owner-scoped cleanup
        before the original exception is re-raised.
        """
        if "origin.py" not in files:
            raise ValueError("Origin ConfigMap data must contain 'origin.py'")
        for key, value in files.items():
            if (
                not isinstance(key, str)
                or not _CONFIG_MAP_KEY_RE.fullmatch(key)
                or key in {".", ".."}
            ):
                raise ValueError(f"Invalid ConfigMap key: {key!r}")
            if not isinstance(value, str):
                raise TypeError(f"ConfigMap value for {key!r} must be str")

        manifests = self._manifests(files)
        try:
            for resource in _RESOURCES:
                await self._create(resource, manifests[resource])
            await self.wait_ready(timeout=readiness_timeout)
        except BaseException as exc:
            try:
                await self.cleanup()
            except Exception as cleanup_exc:  # noqa: BLE001
                exc.add_note(f"Origin cleanup also failed: {cleanup_exc}")
            raise

    async def wait_ready(self, *, timeout: int = 120) -> None:
        """Wait for this Deployment's ready replicas, with logs on timeout."""
        ready = await self.kubectl.wait_for_rollout(
            "deployment",
            self.name,
            namespace=self.namespace,
            timeout=timeout,
        )
        if ready:
            return
        logs = await self.logs(tail=100)
        detail = "\n".join(
            f"--- {pod} ---\n{text}" for pod, text in sorted(logs.items())
        )
        raise RuntimeError(
            f"Origin deployment {self.namespace}/{self.name} did not become ready "
            f"within {timeout}s\n{detail}"
        )

    async def logs(self, *, tail: int | None = 200) -> dict[str, str]:
        """Return current origin-container logs keyed by owned pod name."""
        pods = await self.kubectl.get_pods(
            self.namespace, label_selector=self._selector
        )
        return {
            pod.name: await self.kubectl.get_logs(
                pod.name,
                container="origin",
                namespace=self.namespace,
                tail=tail,
            )
            for pod in sorted(pods, key=lambda pod: pod.name)
        }

    async def cleanup(self) -> None:
        """Delete only objects carrying this deployer's unique owner label.

        Selection happens in the apiserver, so replacing a same-name object with
        different ownership cannot make this cleanup delete the replacement.
        All three deletions are attempted; any failures are reported together.
        """
        errors: list[str] = []
        for resource in reversed(_RESOURCES):
            result = await self.kubectl.run(
                "delete",
                resource,
                "--selector",
                self._selector,
                "--ignore-not-found",
                namespace=self.namespace,
                check=False,
            )
            if result.returncode != 0:
                errors.append(f"{resource}: {result.stderr.strip()}")
        if errors:
            raise RuntimeError(
                f"Failed to clean up origin {self.namespace}/{self.name}: "
                + "; ".join(errors)
            )
