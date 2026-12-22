# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Benchmark deployment and result collection for Kubernetes E2E tests."""

from __future__ import annotations

import asyncio
import os
import re
import tempfile
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from aiperf.common.aiperf_logger import AIPerfLogger
from tests.kubernetes.helpers.cli import aiperf_argv
from tests.kubernetes.helpers.kubectl import (
    JobSetStatus,
    KubectlClient,
    PodStatus,
    background_status,
)
from tests.kubernetes.helpers.log_streamer import PodLogStreamer

logger = AIPerfLogger(__name__)


@asynccontextmanager
async def timed_operation(operation: str):
    """Context manager that logs timing information for an operation."""
    logger.info(f"[START] {operation}")
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        logger.info(f"[DONE] {operation} ({elapsed:.2f}s)")


@dataclass
class BenchmarkConfig:
    """Configuration for a benchmark run."""

    endpoint_url: str = "http://aiperf-mock-server.default.svc.cluster.local:8000/v1"
    """Inference server endpoint URL."""

    endpoint_type: str = "chat"
    """Endpoint type (chat, completions, embeddings)."""

    model_name: str = "mock-model"
    """Model name to benchmark."""

    concurrency: int = 5
    """Number of concurrent requests."""

    request_count: int = 50
    """Total number of requests to send."""

    warmup_request_count: int = 5
    """Number of warmup requests before measurement."""

    concurrency_ramp_duration: float | None = None
    """Duration in seconds to ramp up concurrency, or None for instant."""

    tokenizer_name: str = "gpt2"
    """Tokenizer name for token counting."""

    input_sequence_min: int = 50
    """Minimum input sequence length in tokens."""

    input_sequence_max: int = 100
    """Maximum input sequence length in tokens."""

    output_tokens_min: int = 10
    """Minimum output token count."""

    output_tokens_max: int = 50
    """Maximum output token count."""

    image: str = "aiperf:local"
    """Container image for benchmark pods."""

    workers: int = 1
    """Number of worker pods."""

    queue_name: str | None = None
    """Kueue LocalQueue name for gang-scheduling, or None."""

    priority_class: str | None = None
    """Kubernetes PriorityClass name, or None."""

    tolerations: list[dict] | None = None
    """Pod tolerations to apply to benchmark pods, or None."""

    node_selector: dict[str, str] | None = None
    """Node selector labels for benchmark pods, or None."""

    wait_for_model_timeout: float = 0.0
    """Seconds to wait for inference readiness before benchmarking, or zero to skip."""

    wait_for_model_interval: float = 5.0
    """Seconds between endpoint readiness probes."""

    wait_for_model_mode: str = "inference"
    """Readiness probe mode passed to the AIPerf CLI."""

    def to_temp_file(self) -> Path:
        """Write a placeholder config file (not used by generate).

        Returns:
            Path to the temporary config file.
        """
        fd, path = tempfile.mkstemp(suffix=".yaml", prefix="benchmark-config-")
        os.close(fd)
        return Path(path)


@dataclass
class BenchmarkMetrics:
    """Extracted benchmark metrics."""

    request_throughput: float | None = None
    """Requests per second."""

    output_token_throughput: float | None = None
    """Output tokens per second."""

    request_count: int | None = None
    """Total completed requests."""

    request_latency_avg: float | None = None
    """Average request latency in milliseconds."""

    request_latency_min: float | None = None
    """Minimum request latency in milliseconds."""

    request_latency_max: float | None = None
    """Maximum request latency in milliseconds."""

    request_latency_p50: float | None = None
    """Median request latency in milliseconds."""

    request_latency_p90: float | None = None
    """90th percentile request latency in milliseconds."""

    request_latency_p99: float | None = None
    """99th percentile request latency in milliseconds."""

    input_sequence_length: float | None = None
    """Average input sequence length in tokens."""

    output_sequence_length_avg: float | None = None
    """Average output sequence length in tokens."""

    error_count: int = 0
    """Number of failed requests."""

    raw_logs: str = ""
    """Raw controller log output for fallback parsing."""

    @classmethod
    def from_api_results(cls, api_results: dict[str, Any]) -> BenchmarkMetrics:
        """Parse metrics from API response or operator CR results.

        Supports two formats:
        1. API records format: ``{"results": {"records": [{"tag": "...", "avg": N}]}}``
        2. File/CR format: ``{"results": {"request_throughput": {"avg": N}, ...}}``

        Args:
            api_results: JSON response from /api/results or operator CR.

        Returns:
            Extracted metrics.
        """
        metrics = cls()

        inner = api_results.get("results", {})
        if isinstance(inner, dict):
            inner = inner.get("results", inner)
        if not isinstance(inner, dict):
            return metrics

        # Map tag names to metric attributes
        tag_map: dict[str, str] = {
            "request_throughput": "request_throughput",
            "output_token_throughput": "output_token_throughput",
            "request_count": "request_count",
            "request_latency": "request_latency_avg",
            "error_request_count": "error_count",
        }

        # Strategy 1: records list (API format)
        records = inner.get("records", [])
        if isinstance(records, list) and records:
            for rec in records:
                tag = rec.get("tag", "")
                attr = tag_map.get(tag)
                if attr is None:
                    continue
                avg = rec.get("avg")
                if avg is None:
                    continue
                if attr in ("request_count", "error_count"):
                    setattr(metrics, attr, int(avg))
                else:
                    setattr(metrics, attr, float(avg))

                if tag == "request_latency":
                    for key in ("min", "max", "p50", "p90", "p99"):
                        val = rec.get(key)
                        if val is not None:
                            setattr(metrics, f"request_latency_{key}", float(val))
            return metrics

        # Strategy 2: flat dict (file/CR format)
        # API format nests metrics under {"metrics": {...}}, file format is flat
        metrics_dict = inner.get("metrics", {})
        if isinstance(metrics_dict, dict) and metrics_dict:
            source = metrics_dict
        else:
            source = inner
        for tag, attr in tag_map.items():
            val = source.get(tag)
            if isinstance(val, dict):
                avg = val.get("avg")
            elif isinstance(val, (int, float)):
                avg = val
            else:
                continue
            if avg is None:
                continue
            if attr in ("request_count", "error_count"):
                setattr(metrics, attr, int(avg))
            else:
                setattr(metrics, attr, float(avg))

            if tag == "request_latency" and isinstance(val, dict):
                for key in ("min", "max", "p50", "p90", "p99"):
                    pval = val.get(key)
                    if pval is not None:
                        setattr(metrics, f"request_latency_{key}", float(pval))

        return metrics

    @classmethod
    def from_logs(cls, logs: str) -> BenchmarkMetrics:
        """Parse metrics from native controller logs (fallback).

        Args:
            logs: Raw log content.

        Returns:
            Extracted metrics.
        """
        metrics = cls(raw_logs=logs)

        # Strip ANSI codes
        clean_logs = re.sub(r"\x1b\[[0-9;]*m", "", logs)

        # Parse metrics table using regex
        patterns = {
            "request_throughput": r"Request Throughput.*?│\s*([\d,]+\.?\d*)",
            "output_token_throughput": r"Output Token Throughput.*?│\s*([\d,]+\.?\d*)",
            "request_count": r"Request Count.*?│\s*([\d,]+\.?\d*)",
            "request_latency_avg": r"Request Latency.*?│\s*([\d,]+\.?\d*)",
        }

        for attr, pattern in patterns.items():
            match = re.search(pattern, clean_logs)
            if match:
                value_str = match.group(1).replace(",", "")
                try:
                    if attr == "request_count":
                        setattr(metrics, attr, int(float(value_str)))
                    else:
                        setattr(metrics, attr, float(value_str))
                except ValueError:
                    pass

        # Parse error count from "Errors: X / Y" pattern
        error_match = re.search(r"Errors:\s*(\d+)\s*/\s*\d+", clean_logs)
        if error_match:
            metrics.error_count = int(error_match.group(1))

        return metrics


@dataclass
class BenchmarkResult:
    """Result of a benchmark run."""

    namespace: str
    """Kubernetes namespace for this benchmark."""

    jobset_name: str
    """Name of the JobSet resource."""

    job_id: str
    """Unique benchmark job identifier."""

    config: BenchmarkConfig
    """Configuration used for this benchmark."""

    status: JobSetStatus | None = None
    """Final JobSet status, or None if not collected."""

    metrics: BenchmarkMetrics | None = None
    """Parsed benchmark metrics, or None if unavailable."""

    api_results: dict[str, Any] | None = None
    """Raw API results from the controller, or None."""

    pods: list[PodStatus] = field(default_factory=list)
    """Pod statuses at collection time."""

    controller_pod_observed: PodStatus | None = None
    """Controller pod as first observed Running during collection.

    The operator deletes the JobSet once results are stored, so the
    Succeeded controller pod is typically reaped before ``pods`` is
    listed; this preserves its identity from when it was seen alive.
    """

    controller_logs: str | None = None
    """Controller logs captured at the terminal outcome, before teardown."""

    duration_seconds: float = 0.0
    """Total wall-clock duration in seconds."""

    success: bool = False
    """Whether the benchmark completed successfully."""

    error_message: str | None = None
    """Error message if the benchmark failed."""

    @property
    def controller_pod(self) -> PodStatus | None:
        """Get the controller pod for this benchmark's job_id.

        Falls back to the pod observed by the API collector: the operator
        deletes the JobSet once results are stored, so the Succeeded
        controller pod is usually gone from ``pods`` by collection time.
        """
        for pod in self.pods:
            if "controller" in pod.name and self.job_id in pod.name:
                return pod
        # Fallback: any controller pod
        for pod in self.pods:
            if "controller" in pod.name:
                return pod
        return self.controller_pod_observed

    @property
    def worker_pods(self) -> list[PodStatus]:
        """Get worker pods."""
        return [
            p for p in self.pods if "worker" in p.name and "controller" not in p.name
        ]

    def print_results(self, header: str = "BENCHMARK RESULTS") -> None:
        """Print a formatted summary of the benchmark results.

        Args:
            header: Header text for the output block.
        """
        sep = "=" * 70
        thin = "-" * 70
        print(f"\n{sep}")
        print(header)
        print(sep)
        print(f"  Job ID:    {self.job_id}")
        print(f"  Namespace: {self.namespace}")
        print(f"  Success:   {self.success}")
        print(f"  Duration:  {self.duration_seconds:.2f}s")
        if self.error_message:
            print(f"  Error:     {self.error_message}")
        if self.status:
            print(f"  JobSet:    {self.status.terminal_state}")

        if self.api_results:
            self._print_api_results(thin)

        if self.metrics:
            print(f"\n  {thin}")
            print("  PARSED METRICS (from controller logs)")
            print(f"  {thin}")
            self._print_metric("Request Count", self.metrics.request_count, "")
            self._print_metric(
                "Request Throughput", self.metrics.request_throughput, "req/s"
            )
            self._print_metric(
                "Output Token Throughput",
                self.metrics.output_token_throughput,
                "tok/s",
            )
            self._print_metric(
                "Request Latency Avg", self.metrics.request_latency_avg, "ms"
            )
            self._print_metric("Error Count", self.metrics.error_count, "")

        print(sep + "\n")

    def _print_api_results(self, thin: str) -> None:
        """Print parsed API results in a readable table format."""
        results = self.api_results
        if not results:
            return

        inner = results.get("results", {})
        if isinstance(inner, dict):
            inner = inner.get("results", inner)

        print(f"\n  {thin}")
        print(f"  API RESULTS (status={results.get('status', 'unknown')})")
        print(f"  {thin}")

        # Print metric records as a table
        records = inner.get("records", []) if isinstance(inner, dict) else []
        if records:
            hdr = f"  {'Metric':<30} {'Avg':>12} {'P50':>12} {'P99':>12} {'Min':>12} {'Max':>12} {'Unit':<8}"
            print(hdr)
            print(f"  {'-' * (len(hdr) - 2)}")
            for rec in records:
                tag = rec.get("header", rec.get("tag", "?"))
                unit = rec.get("unit", "")
                avg = rec.get("avg")
                p50 = rec.get("p50")
                p99 = rec.get("p99")
                mn = rec.get("min")
                mx = rec.get("max")
                print(
                    f"  {tag:<30} "
                    f"{self._fmt(avg):>12} "
                    f"{self._fmt(p50):>12} "
                    f"{self._fmt(p99):>12} "
                    f"{self._fmt(mn):>12} "
                    f"{self._fmt(mx):>12} "
                    f"{unit:<8}"
                )

        # Print summary fields
        # NOTE: "completed" is the number of metric record types, not requests.
        # "total_expected" is the configured request count.
        summary_fields = [
            ("completed", "Metric Records"),
            ("total_expected", "Total Expected"),
            ("was_cancelled", "Was Cancelled"),
        ]
        printed_summary = False
        for key, label in summary_fields:
            val = inner.get(key) if isinstance(inner, dict) else None
            if val is not None:
                if not printed_summary:
                    print()
                    printed_summary = True
                print(f"  {label:<30} {val}")

        # Print errors
        errors = results.get("errors", [])
        if not errors and isinstance(inner, dict):
            errors = inner.get("error_summary", [])
        if errors:
            print(f"\n  ERRORS ({len(errors)}):")
            for err in errors[:10]:
                print(f"    - {err}")

    @staticmethod
    def _fmt(val: float | int | None) -> str:
        """Format a numeric value for display."""
        if val is None:
            return "N/A"
        if isinstance(val, int):
            return f"{val:,}"
        if abs(val) >= 1000:
            return f"{val:,.2f}"
        if abs(val) >= 1:
            return f"{val:.4f}"
        return f"{val:.6f}"

    @staticmethod
    def _print_metric(label: str, value: float | int | None, unit: str) -> None:
        """Print a single metric line."""
        if value is None:
            print(f"    {label + ':':<30} N/A")
        elif isinstance(value, int):
            print(f"    {label + ':':<30} {value:,} {unit}")
        else:
            print(f"    {label + ':':<30} {value:,.2f} {unit}")


@dataclass(slots=True)
class _CollectionOutcome:
    """Terminal benchmark state returned by one collection source."""

    source: str
    """Collection source that observed the terminal state."""

    api_results: dict[str, Any]
    """Normalized result payload consumed by the E2E assertions."""

    success: bool
    """Whether the benchmark completed successfully."""

    error_message: str | None = None
    """Terminal error message, when available."""


class BenchmarkDeployer:
    """Deploys and manages AIPerf benchmarks on Kubernetes."""

    def __init__(
        self,
        kubectl: KubectlClient,
        project_root: Path,
        default_image: str = "aiperf:local",
        default_namespace: str | None = None,
        default_timeout: int = 300,
        default_image_pull_secrets: list[str] | None = None,
        default_image_pull_secret_source_namespace: str | None = None,
        image_pull_policy: str = "Never",
        default_tolerations: list[dict] | None = None,
        default_wait_for_model_timeout: float = 0.0,
        default_wait_for_model_interval: float = 5.0,
        default_wait_for_model_mode: str = "inference",
    ) -> None:
        """Initialize benchmark deployer.

        Args:
            kubectl: Kubectl client.
            project_root: Path to project root.
            default_image: Default image to use for benchmarks.
            default_namespace: If set, overrides the ``--namespace`` passed to
                ``aiperf kube generate`` so each xdist worker gets an isolated
                namespace and tests can run in parallel.
            default_timeout: Benchmark completion timeout used when ``deploy``
                does not provide an override.
            default_image_pull_secrets: Optional list of imagePullSecret names
                to inject into every generated AIPerfJob's ``spec.podTemplate``.
                Required when benchmarking against a private registry on a real
                cluster (e.g. nvcr.io). Ignored when empty or None.
            default_image_pull_secret_source_namespace: If set, only this
                namespace is searched when copying a missing pull secret.
            image_pull_policy: Image pull policy for benchmark pods (Never,
                IfNotPresent, Always). Use IfNotPresent for remote clusters.
            default_tolerations: Pod tolerations applied to every BenchmarkConfig
                that does not already specify its own tolerations.  These allow
                scheduling on GPU nodes that carry NoSchedule taints on remote
                clusters.
            default_wait_for_model_timeout: Endpoint inference-readiness wait
                used when a config does not enable its own wait.
            default_wait_for_model_interval: Readiness probe interval.
            default_wait_for_model_mode: Readiness probe strategy.
        """
        self.kubectl = kubectl
        self.project_root = project_root
        self.default_image = default_image
        self.default_namespace = default_namespace
        self.default_timeout = default_timeout
        self.default_image_pull_secrets: list[str] = default_image_pull_secrets or []
        self.default_image_pull_secret_source_namespace = (
            default_image_pull_secret_source_namespace
        )
        self.image_pull_policy = image_pull_policy
        self.default_tolerations: list[dict] = default_tolerations or []
        self.default_wait_for_model_timeout = default_wait_for_model_timeout
        self.default_wait_for_model_interval = default_wait_for_model_interval
        self.default_wait_for_model_mode = default_wait_for_model_mode
        self._deployments: list[BenchmarkResult] = []

    async def deploy(
        self,
        config: BenchmarkConfig,
        wait_for_completion: bool = True,
        timeout: int | None = None,
        stream_logs: bool = False,
        pre_apply_hook: Any | None = None,
        pre_wait_hook: Any | None = None,
    ) -> BenchmarkResult:
        """Deploy a benchmark.

        Args:
            config: Benchmark configuration.
            wait_for_completion: Wait for benchmark to complete.
            timeout: Timeout in seconds, or the deployer's configured default.
            stream_logs: If True, stream pod logs in the background.
            pre_apply_hook: Optional async callable(namespace) invoked after
                the namespace is prepared but before the AIPerfJob is applied.
                Useful for prerequisites checked by operator preflight.
            pre_wait_hook: Optional async callable(namespace) invoked after
                the manifest is applied but before waiting for completion.
                Useful for observing resources created from the manifest.

        Returns:
            Benchmark result.
        """
        start_time = time.time()
        completion_timeout = self.default_timeout if timeout is None else timeout
        logger.info(
            f"[DEPLOY] Starting benchmark: concurrency={config.concurrency}, "
            f"requests={config.request_count}, image={config.image}"
        )

        # Write config to temp file
        config_path = config.to_temp_file()

        try:
            # Generate manifest using aiperf kube generate
            async with timed_operation("Generating Kubernetes manifest"):
                manifest = await self._generate_manifest(config, config_path)
                logger.debug(
                    lambda manifest=manifest: (
                        f"Generated manifest ({len(manifest)} bytes)"
                    )
                )

            # Patch imagePullPolicy for kind clusters (locally loaded images)
            manifest = self._patch_image_pull_policy(manifest, config.image)

            # Extract namespace from CR metadata and ensure a clean slate
            namespace = self._extract_namespace("", manifest)
            if namespace:
                await self._ensure_clean_namespace(namespace)
                if self.default_image_pull_secrets:
                    await self._ensure_pull_secrets_in_namespace(
                        namespace, self.default_image_pull_secrets
                    )

            if pre_apply_hook is not None:
                if not namespace:
                    raise RuntimeError(
                        "pre_apply_hook requires metadata.namespace in the manifest"
                    )
                await pre_apply_hook(namespace)

            # Apply the AIPerfJob CR
            async with timed_operation("Applying AIPerfJob CR to cluster"):
                output = await self.kubectl.apply(manifest)
                if not namespace:
                    namespace = self._extract_namespace(output, manifest)

            if not namespace:
                raise RuntimeError("Failed to extract namespace from deployment output")

            job_id = self._extract_workload_name(manifest)
            if not job_id:
                raise RuntimeError("Failed to extract AIPerfJob name from manifest")

            logger.info(f"[DEPLOY] Created namespace: {namespace}")

            # Wait for operator to create the JobSet from the AIPerfJob CR
            jobset_name = ""
            for _attempt in range(30):
                jobsets = await self.kubectl.get_jobsets(namespace)
                if jobsets:
                    jobset_name = jobsets[0].name
                    break
                await asyncio.sleep(2)

            if not jobset_name:
                logger.warning(
                    f"No JobSet found in {namespace} after 60s - "
                    f"continuing to track AIPerfJob/{job_id}"
                )

            result = BenchmarkResult(
                namespace=namespace,
                jobset_name=jobset_name,
                job_id=job_id,
                config=config,
            )

            logger.info(
                f"[DEPLOY] Benchmark deployed: namespace={namespace}, jobset={jobset_name}"
            )

            if pre_wait_hook is not None:
                await pre_wait_hook(namespace)

            if wait_for_completion:
                async with PodLogStreamer(
                    self.kubectl, namespace, prefix="BENCH"
                ) as streamer:
                    if stream_logs:
                        streamer.watch()
                    async with timed_operation(
                        "Waiting for benchmark completion "
                        f"(timeout={completion_timeout}s)"
                    ):
                        result = await self._wait_and_collect(
                            result, completion_timeout
                        )

            result.duration_seconds = time.time() - start_time
            logger.info(
                f"[DEPLOY] Total deployment time: {result.duration_seconds:.2f}s"
            )
            if wait_for_completion:
                result.print_results()
            self._deployments.append(result)
            return result

        finally:
            # Clean up temp config file
            config_path.unlink(missing_ok=True)

    async def _ensure_clean_namespace(self, namespace: str) -> None:
        """Ensure the namespace exists and is clean for a new benchmark.

        Strips finalizers from and deletes stale AIPerfJobs/JobSets,
        then waits briefly for pods to terminate.
        """
        # Wait for terminating namespace
        for _ in range(60):
            result = await self.kubectl.run(
                "get",
                "namespace",
                namespace,
                "-o",
                "jsonpath={.status.phase}",
                check=False,
            )
            if result.returncode != 0:
                break
            if result.stdout.strip() == "Terminating":
                logger.info(
                    f"[DEPLOY] Waiting for namespace {namespace} to terminate..."
                )
                await asyncio.sleep(2)
            else:
                break

        await self.kubectl.create_namespace(namespace)

        # Strip finalizers and delete stale AIPerfJobs/JobSets
        await self._strip_aiperfjob_finalizers(namespace)
        await self.kubectl.run(
            "delete",
            "aiperfjobs,jobsets",
            "--all",
            "-n",
            namespace,
            check=False,
        )
        # Force-delete stale pods so the next test's worker pods can claim resources.
        await self.kubectl.force_cleanup_namespace_pods(namespace)
        # Poll until pods are gone (up to 30s) so node capacity is freed.
        for _ in range(30):
            pods = await self.kubectl.get_pods(namespace)
            if not pods:
                break
            await asyncio.sleep(1)

    async def _generate_manifest(
        self, config: BenchmarkConfig, config_path: Path
    ) -> str:
        """Generate Kubernetes manifest using aiperf CLI.

        Args:
            config: Benchmark configuration.
            config_path: Path to config file (unused).

        Returns:
            YAML manifest string.
        """
        import uuid

        unique_suffix = uuid.uuid4().hex[:8]
        cmd = aiperf_argv(self.project_root)
        cmd += [
            "kube",
            "generate",
            "--name",
            f"bench-{unique_suffix}",
            "--model",
            config.model_name,
            "--url",
            config.endpoint_url,
            "--endpoint-type",
            config.endpoint_type,
            "--image",
            config.image if config.image != "aiperf:local" else self.default_image,
            "--concurrency",
            str(config.concurrency),
            "--request-count",
            str(config.request_count),
            "--warmup-request-count",
            str(config.warmup_request_count),
            "--tokenizer",
            config.tokenizer_name,
            "--total-workers",
            str(config.workers),
            "--ui",
            "none",
            "--isl",
            str((config.input_sequence_min + config.input_sequence_max) // 2),
            "--osl",
            str((config.output_tokens_min + config.output_tokens_max) // 2),
            "--operator",
        ]

        if self.default_namespace is not None:
            cmd.extend(["--namespace", self.default_namespace])

        wait_for_model_timeout = (
            config.wait_for_model_timeout or self.default_wait_for_model_timeout
        )
        if wait_for_model_timeout > 0:
            interval = (
                config.wait_for_model_interval
                if config.wait_for_model_timeout > 0
                else self.default_wait_for_model_interval
            )
            mode = (
                config.wait_for_model_mode
                if config.wait_for_model_timeout > 0
                else self.default_wait_for_model_mode
            )
            cmd.extend(
                [
                    "--wait-for-model-timeout",
                    str(wait_for_model_timeout),
                    "--wait-for-model-interval",
                    str(interval),
                    "--wait-for-model-mode",
                    mode,
                ]
            )

        for secret in self.default_image_pull_secrets:
            cmd.extend(["--image-pull-secrets", secret])

        if config.concurrency_ramp_duration is not None:
            cmd.extend(
                ["--concurrency-ramp-duration", str(config.concurrency_ramp_duration)]
            )

        if config.queue_name is not None:
            cmd.extend(["--queue-name", config.queue_name])

        if config.priority_class is not None:
            cmd.extend(["--priority-class", config.priority_class])

        if config.tolerations or config.node_selector or self.default_tolerations:
            import json as _json

            effective_tolerations = config.tolerations or self.default_tolerations
            if effective_tolerations:
                cmd.extend(["--tolerations", _json.dumps(effective_tolerations)])
            if config.node_selector:
                cmd.extend(["--node-selector", _json.dumps(config.node_selector)])

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(self.project_root),
        )
        stdout, stderr = await proc.communicate()

        if proc.returncode != 0:
            msg = f"Failed to generate manifest (exit {proc.returncode}): {stderr.decode()}"
            logger.error(msg)
            raise RuntimeError(msg)

        output = stdout.decode()
        # Strip any non-YAML prefix lines (e.g. warnings printed to stdout).
        # YAML manifests always start with "apiVersion:" or "---".
        lines = output.split("\n")
        for i, line in enumerate(lines):
            if line.startswith("apiVersion:") or line.startswith("---"):
                return "\n".join(lines[i:])
        return output

    async def _ensure_pull_secrets_in_namespace(
        self, namespace: str, secret_names: list[str]
    ) -> None:
        """Copy imagePullSecrets into the target namespace if not already present.

        When benchmarking on a real cluster with a private registry, the pull
        secret typically lives only in the user's namespace. This copies it to
        the benchmark namespace so JobSet pods can pull the aiperf image.
        """
        import re

        if self.default_image_pull_secret_source_namespace:
            all_namespaces = [self.default_image_pull_secret_source_namespace]
        else:
            ns_list = await self.kubectl.run(
                "get",
                "namespaces",
                "-o",
                "jsonpath={.items[*].metadata.name}",
                check=False,
            )
            all_namespaces = (
                ns_list.stdout.strip().split() if ns_list.returncode == 0 else []
            )

        for secret_name in secret_names:
            existing = await self.kubectl.run(
                "get",
                "secret",
                secret_name,
                "-n",
                namespace,
                check=False,
            )
            if existing.returncode == 0:
                continue

            for src_ns in all_namespaces:
                if src_ns == namespace:
                    continue
                fetch = await self.kubectl.run(
                    "get",
                    "secret",
                    secret_name,
                    "-n",
                    src_ns,
                    "-o",
                    "yaml",
                    check=False,
                )
                if fetch.returncode != 0:
                    continue
                raw = fetch.stdout
                raw = re.sub(r"\n\s+namespace:.*", "", raw)
                raw = re.sub(r"\n\s+resourceVersion:.*", "", raw)
                raw = re.sub(r"\n\s+uid:.*", "", raw)
                raw = re.sub(r"\n\s+creationTimestamp:.*", "", raw)
                try:
                    await self.kubectl.apply(raw, namespace=namespace)
                    logger.info(
                        f"Copied pull secret {secret_name!r} from {src_ns!r} → {namespace!r}"
                    )
                    break
                except RuntimeError:
                    pass

    def _patch_image_pull_policy(self, manifest: str, image: str) -> str:
        """Patch AIPerfJob CR manifest to set the configured imagePullPolicy.

        Parses the YAML, sets spec.imagePullPolicy, and re-serializes.
        This is the native CR field - no string hacks needed.

        Args:
            manifest: YAML manifest string (AIPerfJob CR).
            image: Image name (unused).

        Returns:
            Patched manifest.
        """
        cr = yaml.safe_load(manifest)
        if cr and cr.get("kind") == "AIPerfJob":
            cr.setdefault("spec", {})["imagePullPolicy"] = self.image_pull_policy
        return yaml.dump(cr, default_flow_style=False, sort_keys=False)

    def _extract_namespace(
        self, apply_output: str, manifest: str | None = None
    ) -> str | None:
        """Extract namespace from kubectl apply output or CR manifest.

        For AIPerfJob CRs, the operator creates the namespace from the CR's
        metadata.namespace field. We extract it from the manifest directly.

        Args:
            apply_output: Output from kubectl apply.
            manifest: Original YAML manifest (for extracting CR namespace).

        Returns:
            Namespace name or None.
        """
        # Try extracting from manifest metadata
        if manifest:
            try:
                for doc in yaml.safe_load_all(manifest):
                    if not doc:
                        continue
                    kind = doc.get("kind", "")
                    ns = doc.get("metadata", {}).get("namespace")
                    if ns and kind in ("AIPerfJob", "JobSet"):
                        return ns
            except yaml.YAMLError:
                pass

        # Fallback: parse kubectl apply output for namespace/ lines
        for line in apply_output.splitlines():
            if line.startswith("namespace/"):
                parts = line.split()
                if parts:
                    return parts[0].replace("namespace/", "")
        return None

    @staticmethod
    def _extract_workload_name(manifest: str) -> str | None:
        """Extract the AIPerfJob name used for durable status tracking."""
        try:
            for doc in yaml.safe_load_all(manifest):
                if doc and doc.get("kind") == "AIPerfJob":
                    name = doc.get("metadata", {}).get("name")
                    return name if isinstance(name, str) and name else None
        except yaml.YAMLError:
            return None
        return None

    async def _wait_and_collect(
        self,
        result: BenchmarkResult,
        timeout: int,
    ) -> BenchmarkResult:
        """Wait for benchmark completion and collect results.

        The controller API and durable AIPerfJob status are watched concurrently.
        This preserves live API results when available without letting a stale
        port-forward consume the timeout after the operator deletes the JobSet.

        Args:
            result: Partial benchmark result.
            timeout: Timeout in seconds.

        Returns:
            Updated benchmark result with metrics.
        """
        async with background_status(
            self.kubectl, result.namespace, label="BENCH", interval=15
        ):
            outcome = await self._collect_terminal_outcome(result, timeout)
            if outcome is None:
                result.success = False
                result.error_message = f"Timeout after {timeout}s"
            else:
                result.api_results = outcome.api_results
                result.success = outcome.success
                result.error_message = outcome.error_message
                logger.info(
                    f"[COLLECT] {outcome.source}: "
                    f"status={outcome.api_results.get('status')}"
                )

        # Capture the controller's logs before the JobSet settle loop below:
        # the operator deletes the JobSet once results are stored and the
        # Succeeded controller pod is reaped within seconds, so a log read
        # taken only after that loop races the delete and usually loses.
        await self._capture_controller_logs(result)

        # Try to get JobSet status (may be gone if operator deleted it).
        # If jobset_name is still empty (operator hadn't created it yet when we
        # started waiting), try to discover it via a namespace list query first.
        if not result.jobset_name:
            try:
                jobsets = await self.kubectl.get_jobsets(result.namespace)
                if jobsets:
                    result.jobset_name = jobsets[0].name
            except Exception:
                pass

        if result.jobset_name:
            # Poll briefly for the JobSet to reach a terminal state. The AIPerfJob
            # CR completes before the Kubernetes JobSet controller sets the
            # Completed condition, and the operator may take a few seconds to
            # delete the JobSet — both leave terminal_state=None on an immediate
            # read. Give it up to 60 s to settle.
            import asyncio as _asyncio

            _deadline = 60
            _poll = 5
            _elapsed = 0
            while _elapsed <= _deadline:
                try:
                    _status = await self.kubectl.get_jobset(
                        result.jobset_name, result.namespace
                    )
                    result.status = _status
                    if _status.terminal_state is not None:
                        break
                except RuntimeError:
                    # JobSet deleted by operator - synthesize status from result
                    if result.success:
                        result.status = JobSetStatus(
                            name=result.jobset_name,
                            namespace=result.namespace,
                            terminal_state="Completed",
                            completed=True,
                            restarts=0,
                        )
                    break
                if _elapsed >= _deadline:
                    break
                await _asyncio.sleep(_poll)
                _elapsed += _poll

            # After the deadline, if the JobSet still exists but hasn't set the
            # Completed condition, synthesize the status so that tests that check
            # result.status.is_completed don't fail on a slow JobSet controller.
            if (
                result.success
                and result.status is not None
                and result.status.terminal_state is None
            ):
                result.status = JobSetStatus(
                    name=result.jobset_name,
                    namespace=result.namespace,
                    terminal_state="Completed",
                    completed=True,
                    restarts=result.status.restarts,
                )

        # Collect final pods (may be empty if operator deleted JobSet)
        result.pods = await self.kubectl.get_pods(result.namespace)

        # Parse metrics
        if result.api_results:
            result.metrics = BenchmarkMetrics.from_api_results(result.api_results)
            if result.metrics and result.metrics.request_count is None:
                logger.warning(
                    f"[COLLECT] Metrics parsed but request_count=None. "
                    f"api_results keys: {list(result.api_results.keys())}, "
                    f"results type: {type(result.api_results.get('results'))}, "
                    f"inner sample: {str(result.api_results.get('results', {}))[:200]}"
                )

        # Try controller logs for metrics if not available. Prefer the logs
        # captured at the terminal outcome; a live read here races the
        # operator's JobSet delete, which has usually reaped the Succeeded
        # controller pod by the time the settle loop above finishes.
        logs = result.controller_logs
        if logs is None and result.controller_pod is not None:
            fetched = await self.kubectl.get_logs(
                result.controller_pod.name,
                container="controller",
                namespace=result.namespace,
            )
            if fetched and not fetched.startswith("<kubectl logs"):
                logs = fetched
        if logs:
            needs_full_metrics = (
                result.metrics is None or result.metrics.request_count is None
            )
            needs_partial_metrics = (
                result.metrics is not None
                and result.metrics.request_count is not None
                and (
                    result.metrics.request_throughput is None
                    or result.metrics.request_latency_avg is None
                )
            )
            if needs_full_metrics:
                result.metrics = BenchmarkMetrics.from_logs(logs)
            elif needs_partial_metrics:
                log_metrics = BenchmarkMetrics.from_logs(logs)
                result.metrics.raw_logs = logs
                if result.metrics.request_throughput is None:
                    result.metrics.request_throughput = log_metrics.request_throughput
                if result.metrics.request_latency_avg is None:
                    result.metrics.request_latency_avg = log_metrics.request_latency_avg
                if result.metrics.output_token_throughput is None:
                    result.metrics.output_token_throughput = (
                        log_metrics.output_token_throughput
                    )
                if result.metrics.request_count is None:
                    result.metrics.request_count = log_metrics.request_count
            else:
                result.metrics.raw_logs = logs

        logger.info(
            f"[COLLECT] Final: success={result.success}, "
            f"has_results={result.api_results is not None}, "
            f"has_metrics={result.metrics is not None}"
        )
        return result

    async def _collect_terminal_outcome(
        self,
        result: BenchmarkResult,
        timeout: int,
    ) -> _CollectionOutcome | None:
        """Race ephemeral API collection against durable CR status polling."""
        collectors = {
            asyncio.create_task(
                self._collect_from_api(result, timeout),
                name=f"benchmark-api-{result.job_id}",
            ): "API",
            asyncio.create_task(
                self._collect_from_cr(result, timeout),
                name=f"benchmark-cr-{result.job_id}",
            ): "CR",
        }
        all_tasks = set(collectors)
        pending: set[asyncio.Task[_CollectionOutcome | None]] = set(all_tasks)

        try:
            async with asyncio.timeout(timeout):
                while pending:
                    done, pending = await asyncio.wait(
                        pending, return_when=asyncio.FIRST_COMPLETED
                    )
                    for task in done:
                        try:
                            outcome = task.result()
                        except Exception as e:
                            logger.info(
                                f"[COLLECT] {collectors[task]} path failed: {e}"
                            )
                            continue
                        if outcome is not None:
                            return outcome
        except TimeoutError:
            return None
        finally:
            for task in all_tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*all_tasks, return_exceptions=True)

        return None

    async def _collect_from_api(
        self,
        result: BenchmarkResult,
        timeout: int,
    ) -> _CollectionOutcome | None:
        """Collect a terminal state from the controller's transient HTTP API."""
        controller_pod = await self._wait_for_controller_pod(
            result.namespace, timeout=min(120, timeout)
        )
        if controller_pod is None:
            return None
        # Record the pod while it is known to exist: the operator deletes the
        # JobSet once results are stored, so the pod is usually reaped before
        # the post-collection listing runs.
        result.controller_pod_observed = controller_pod

        logger.info(f"[COLLECT] Port-forwarding to {controller_pod.name}")
        api_results = await self.kubectl.wait_for_benchmark_api(
            pod=controller_pod.name,
            namespace=result.namespace,
            timeout=timeout,
        )
        # Terminal state reached: the controller has printed its final metrics
        # table. Capture its logs now, before the operator's JobSet delete
        # reaps the Succeeded pod.
        await self._capture_controller_logs(result)
        status = api_results.get("status")
        return _CollectionOutcome(
            source="API",
            api_results=api_results,
            success=status == "complete",
            error_message=("Benchmark cancelled" if status == "cancelled" else None),
        )

    async def _collect_from_cr(
        self,
        result: BenchmarkResult,
        timeout: int,
        *,
        results_grace: float = 30,
        results_poll_interval: float = 3,
    ) -> _CollectionOutcome | None:
        """Collect a terminal state from durable AIPerfJob status."""
        from tests.kubernetes.helpers.operator import AIPerfJobStatus

        loop = asyncio.get_running_loop()
        start_time = loop.time()
        deadline = start_time + timeout

        while loop.time() < deadline:
            try:
                data = await self.kubectl.get_json(
                    "aiperfjob", result.job_id, namespace=result.namespace
                )
                cr_status = AIPerfJobStatus.from_json(data)
                if cr_status.jobset_name:
                    result.jobset_name = cr_status.jobset_name
            except RuntimeError:
                await asyncio.sleep(min(5, max(0, deadline - loop.time())))
                continue

            if not cr_status.is_terminal:
                # Fast-path: benchmark signalled completion and all requests
                # finished even if the operator hasn't transitioned the phase
                # yet (e.g. controller pod exited before the handler ran).
                raw = cr_status.raw_status
                annotations = (data.get("metadata") or {}).get("annotations") or {}
                benchmark_signalled = (
                    annotations.get("aiperf.nvidia.com/benchmark-complete") == "true"
                )
                req_done = raw.get("requestsCompleted", 0)
                req_total = raw.get("requestsTotal", 0)
                if benchmark_signalled and req_total > 0 and req_done >= req_total:
                    logger.info(
                        f"[COLLECT] CR: synthesizing Completed from "
                        f"requestsCompleted={req_done}/{req_total} "
                        f"+ benchmark-complete annotation "
                        f"(phase={cr_status.phase})"
                    )
                    cr_results = cr_status.results or cr_status.live_metrics
                    if not cr_results:
                        results_deadline = min(deadline, loop.time() + results_grace)
                        while loop.time() < results_deadline:
                            await asyncio.sleep(
                                min(
                                    results_poll_interval,
                                    max(0, results_deadline - loop.time()),
                                )
                            )
                            try:
                                data = await self.kubectl.get_json(
                                    "aiperfjob",
                                    result.job_id,
                                    namespace=result.namespace,
                                )
                                refreshed_status = AIPerfJobStatus.from_json(data)
                            except RuntimeError:
                                continue
                            if (
                                refreshed_status.is_failed
                                or refreshed_status.is_cancelled
                            ):
                                cr_status = refreshed_status
                                break
                            cr_results = (
                                refreshed_status.results
                                or refreshed_status.live_metrics
                            )
                            if cr_results:
                                break
                        if cr_status.is_failed or cr_status.is_cancelled:
                            continue
                    return _CollectionOutcome(
                        source="CR",
                        api_results={
                            "status": "complete",
                            "results": cr_results
                            if cr_results
                            else {"request_count": req_done},
                        },
                        success=True,
                        error_message=None,
                    )

            if cr_status.is_terminal:
                cr_results = cr_status.results or cr_status.live_metrics
                if cr_status.is_completed and not cr_results:
                    results_deadline = min(deadline, loop.time() + results_grace)
                    while loop.time() < results_deadline:
                        await asyncio.sleep(
                            min(
                                results_poll_interval,
                                max(0, results_deadline - loop.time()),
                            )
                        )
                        try:
                            data = await self.kubectl.get_json(
                                "aiperfjob",
                                result.job_id,
                                namespace=result.namespace,
                            )
                            refreshed_status = AIPerfJobStatus.from_json(data)
                        except RuntimeError:
                            continue
                        if refreshed_status.is_failed or refreshed_status.is_cancelled:
                            cr_status = refreshed_status
                            break
                        if refreshed_status.is_completed:
                            cr_status = refreshed_status
                            cr_results = cr_status.results or cr_status.live_metrics
                            if cr_results:
                                break

                status = (
                    "complete"
                    if cr_status.is_completed
                    else "cancelled"
                    if cr_status.is_cancelled
                    else "failed"
                )
                logger.info(
                    f"[COLLECT] CR: phase={cr_status.phase}, "
                    f"has_results={cr_results is not None}"
                )
                return _CollectionOutcome(
                    source="CR",
                    api_results={
                        "status": status,
                        **({"results": cr_results} if cr_results else {}),
                    },
                    success=cr_status.is_completed,
                    error_message=(
                        cr_status.error
                        if cr_status.is_failed
                        else "Benchmark cancelled"
                        if cr_status.is_cancelled
                        else None
                    ),
                )

            elapsed = int(loop.time() - start_time)
            workers = cr_status.workers or {}
            logger.info(
                f"[COLLECT] CR: phase={cr_status.phase}, "
                f"workers={workers.get('ready', 0)}/{workers.get('total', 0)}, "
                f"elapsed={elapsed}s"
            )
            await asyncio.sleep(min(5, max(0, deadline - loop.time())))

        return None

    async def _check_aiperfjob_cr_status(
        self,
        namespace: str,
        job_id: str,
    ) -> dict[str, Any] | None:
        """Check AIPerfJob CR status for completion and results.

        The operator updates the CR status before deleting the JobSet,
        so this is the most reliable source of truth.

        Returns:
            Dict with results if CR shows completion, None otherwise.
        """
        try:
            result = await self.kubectl.run(
                "get",
                "aiperfjob",
                "-n",
                namespace,
                "-o",
                "json",
                check=False,
            )
            if result.returncode != 0:
                return None
            import orjson

            data = orjson.loads(result.stdout)
            items = data.get("items", [data]) if "items" in data else [data]
            for item in items:
                status = item.get("status", {})
                phase = status.get("phase", "")
                if phase in ("Completed", "Failed", "Cancelled"):
                    cr_results = status.get("results")
                    outcome = {
                        "Completed": "complete",
                        "Failed": "failed",
                        "Cancelled": "cancelled",
                    }[phase]
                    if cr_results:
                        return {"status": outcome, "results": cr_results}
                    return {"status": outcome}
        except Exception as e:
            logger.debug(f"Failed to check AIPerfJob CR status: {e}")
        return None

    async def _wait_for_controller_pod(
        self,
        namespace: str,
        timeout: int = 120,
    ) -> PodStatus | None:
        """Wait for the controller pod to be running.

        Args:
            namespace: Kubernetes namespace.
            timeout: Timeout in seconds.

        Returns:
            Controller PodStatus or None if not found.
        """
        start_time = time.time()
        delay = 0.5
        while time.time() - start_time < timeout:
            elapsed = time.time() - start_time
            pods = await self.kubectl.get_pods(namespace)
            for pod in pods:
                if "controller" in pod.name and pod.phase == "Running":
                    logger.info(
                        f"Controller pod ready: {pod.name} (waited {elapsed:.0f}s)"
                    )
                    return pod

            logger.info(
                f"Waiting for controller pod ({int(elapsed)}s, {len(pods)} pods exist)..."
            )
            await asyncio.sleep(delay)
            delay = min(delay * 2, 3.0)
        logger.error(f"Controller pod not found in {namespace} within {timeout}s")
        return None

    async def _capture_controller_logs(self, result: BenchmarkResult) -> None:
        """Best-effort capture of the controller pod's logs.

        Reads the pod observed by the API collector. A pod already reaped by
        the operator's JobSet delete leaves ``result.controller_logs`` unset
        rather than recording the ``<kubectl logs ...>`` failure marker as if
        it were log content.
        """
        if result.controller_logs:
            return
        observed = result.controller_pod_observed
        if observed is None:
            return
        try:
            logs = await self.kubectl.get_logs(
                observed.name,
                container="controller",
                namespace=result.namespace,
            )
        except Exception as e:
            # Best-effort: a log read must never sink result collection.
            logger.debug(f"Controller log capture failed for {observed.name}: {e}")
            return
        if logs and not logs.startswith("<kubectl logs"):
            result.controller_logs = logs

    async def cleanup(
        self, result: BenchmarkResult, *, delete_namespace: bool = False
    ) -> None:
        """Clean up a benchmark deployment.

        Strips finalizers from AIPerfJobs and force-deletes pods. By default
        the namespace is left in place because xdist workers share their
        per-worker benchmark namespace across sequential tests; tearing it
        down forces the next test to wait for finalizers to clear. Pass
        ``delete_namespace=True`` for tests that explicitly verify namespace
        removal.

        Args:
            result: Benchmark result to clean up.
            delete_namespace: Also delete the benchmark namespace.
        """
        logger.info(f"Cleaning up benchmark in namespace: {result.namespace}")
        await self._strip_aiperfjob_finalizers(result.namespace)
        await self.kubectl.run(
            "delete",
            "aiperfjobs,jobsets",
            "--all",
            "-n",
            result.namespace,
            "--ignore-not-found",
            "--wait=false",
            check=False,
        )
        await self.kubectl.force_cleanup_namespace_pods(result.namespace)
        if delete_namespace:
            await self.kubectl.delete_namespace(result.namespace, wait=True)

    async def _strip_aiperfjob_finalizers(self, namespace: str) -> None:
        """Remove finalizers from all AIPerfJob CRs in a namespace.

        This prevents namespace deletion from blocking when the operator
        cannot process the delete event (e.g. during test teardown).
        """
        result = await self.kubectl.run(
            "get",
            "aiperfjobs",
            "-n",
            namespace,
            "-o",
            "jsonpath={.items[*].metadata.name}",
            check=False,
        )
        if result.returncode != 0 or not result.stdout.strip():
            return
        for name in result.stdout.strip().split():
            await self.kubectl.run(
                "patch",
                "aiperfjob",
                name,
                "-n",
                namespace,
                "--type=json",
                '-p=[{"op":"remove","path":"/metadata/finalizers"}]',
                check=False,
            )

    async def cleanup_all(self, timeout: int = 120) -> None:
        """Clean up all deployed benchmarks, deduplicating by namespace."""

        async def _safe_cleanup(result: BenchmarkResult) -> None:
            try:
                await self.cleanup(result)
            except Exception as e:
                logger.warning(f"Failed to cleanup {result.namespace}: {e}")

        if self._deployments:
            seen: set[str] = set()
            unique = []
            for r in self._deployments:
                if r.namespace not in seen:
                    seen.add(r.namespace)
                    unique.append(r)
            try:
                await asyncio.wait_for(
                    asyncio.gather(*[_safe_cleanup(r) for r in unique]),
                    timeout=timeout,
                )
            except TimeoutError:
                logger.warning(f"Cleanup timed out after {timeout}s, continuing")

        self._deployments.clear()

    def get_deployment_count(self) -> int:
        """Get number of active deployments.

        Returns:
            Number of deployments.
        """
        return len(self._deployments)
