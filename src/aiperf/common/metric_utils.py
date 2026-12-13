# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterable
from urllib.parse import urlsplit, urlunsplit


def normalize_metrics_endpoint_url(
    url: str, *, preserve_explicit_path: bool = False
) -> str:
    """Ensure a metrics endpoint URL has a scheme and a usable path.

    Works with Prometheus, DCGM, and other compatible endpoints.
    This utility is used by both TelemetryManager and ServerMetricsManager
    to ensure consistent URL formatting. If the URL does not start with
    "http://" or "https://", "http://" is prepended.

    Args:
        url: Base URL or full metrics URL (e.g., "http://localhost:9400" or
             "localhost:9400/metrics").
        preserve_explicit_path: Keep a non-root path supplied by the user instead
            of appending ``/metrics``. Root and pathless URLs still receive the
            default suffix.

    Returns:
        URL with an http/https scheme. Explicit paths are preserved verbatim
        when requested; otherwise trailing slashes are removed and the URL path
        ends with ``/metrics``.

    Raises:
        ValueError: If URL is empty or whitespace-only

    Examples:
        >>> normalize_metrics_endpoint_url("http://localhost:9400")
        "http://localhost:9400/metrics"
        >>> normalize_metrics_endpoint_url("localhost:9400")
        "http://localhost:9400/metrics"
        >>> normalize_metrics_endpoint_url("http://localhost:9400/metrics")
        "http://localhost:9400/metrics"
        >>> normalize_metrics_endpoint_url(
        ...     "https://localhost/prometheus", preserve_explicit_path=True
        ... )
        "https://localhost/prometheus"
    """
    if not url or not url.strip():
        raise ValueError("URL cannot be empty or whitespace-only")

    if not url.startswith(("http://", "https://")):
        url = f"http://{url}"

    parts = urlsplit(url)
    if preserve_explicit_path and parts.path not in ("", "/"):
        return url

    path = parts.path.rstrip("/")
    if not path.endswith("/metrics"):
        path = f"{path}/metrics"
    return urlunsplit(parts._replace(path=path))


def metrics_endpoint_key(url: str) -> str:
    """Ignore trailing path slashes for deduplication, keeping the request URL intact."""
    parts = urlsplit(url)
    return urlunsplit(parts._replace(path=parts.path.rstrip("/")))


def resolve_server_metrics_endpoints(
    inference_urls: Iterable[str], explicit_urls: Iterable[str]
) -> dict[str, bool]:
    """Map scrape URLs to whether they were explicitly configured.

    When URLs share a deduplication key, prefer the first explicit URL so its
    original path and header configuration are used.
    """
    explicit_by_key: dict[str, str] = {}
    for url in explicit_urls:
        normalized = normalize_metrics_endpoint_url(url, preserve_explicit_path=True)
        explicit_by_key.setdefault(metrics_endpoint_key(normalized), normalized)

    urls_by_key = {
        metrics_endpoint_key(url): url
        for url in map(normalize_metrics_endpoint_url, inference_urls)
    }
    urls_by_key.update(explicit_by_key)
    return {url: key in explicit_by_key for key, url in urls_by_key.items()}
