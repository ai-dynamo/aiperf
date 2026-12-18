# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Environment Configuration Module

Provides a hierarchical, type-safe configuration system using Pydantic BaseSettings.
All settings can be configured via environment variables with the AIPERF_ prefix.

Structure:
    Environment.ACCURACY.*       - Accuracy benchmark settings
    Environment.COMPRESSION.*    - Compression settings for streaming file transfers
    Environment.DEV.*            - Development and debugging settings
    Environment.HTTP.*           - HTTP client socket and connection settings

Examples:
    # Via environment variables:
    AIPERF_HTTP_SO_RCVBUF=20971520
    AIPERF_HTTP_CONNECTION_LIMIT=5000

    # In code:
    print(f"Buffer: {Environment.HTTP.SO_RCVBUF}")
    print(f"Limit: {Environment.HTTP.CONNECTION_LIMIT}")
"""

from typing import Literal, Self

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from aiperf.common.aiperf_logger import AIPerfLogger

_logger = AIPerfLogger(__name__)

__all__ = ["Environment"]


class _AccuracySettings(BaseSettings):
    """Accuracy benchmark settings.

    Tunables for accuracy benchmarking: the cancel-path result-wait timeout and
    the LiveCodeBench dataset release pin, so accuracy behavior and numbers are
    reproducible across runs without requiring source edits.
    """

    model_config = SettingsConfigDict(env_prefix="AIPERF_ACCURACY_")

    LCB_GRADE_TIMEOUT_MAX_S: float = Field(
        default=300.0,
        gt=0.0,
        description="Hard ceiling (seconds) on the client-side wall-clock timeout "
        "for a single LiveCodeBench code-execution grade. The per-grade timeout "
        "scales with the problem's test-case count (lighteval's internal budget "
        "plus a margin) but is capped here so one wedged grading worker cannot "
        "stall the whole run. Raise it if legitimately slow large problems are "
        "being prematurely failed; lower it to fail wedged workers faster. "
        "Consumed by ``aiperf.accuracy.graders.code_execution._derive_grade_timeout``.",
    )

    LCB_RELEASE_TAG: str = Field(
        default="v4_v5",
        description="LiveCodeBench dataset subset (HF config name) "
        "passed as the positional ``name`` arg to "
        '``load_dataset("livecodebench/code_generation_lite", name, split="test", trust_remote_code=True)``. '
        "Pins which monthly snapshot LCB serves so accuracy numbers "
        "are reproducible across runs and branches. Default "
        "``v4_v5`` matches lighteval's base subset; bump (e.g. to "
        "``v6``) when the team rebaselines against a newer snapshot. "
        "``trust_remote_code=True`` is required because LCB ships a "
        "repository loading script; this is only compatible with "
        "``datasets<4`` (``datasets>=4`` dropped loading-script support "
        "entirely — the loader surfaces a clear error with a "
        "``datasets<4`` pin). Consumed by "
        "``aiperf.accuracy.benchmarks.lcb_codegeneration``.",
    )


class _CompressionSettings(BaseSettings):
    """Compression settings for streaming file transfers.

    Controls chunk size and compression levels for zstd and gzip encodings
    used in dataset and results file transfers.
    """

    model_config = SettingsConfigDict(
        env_prefix="AIPERF_COMPRESSION_",
    )

    CHUNK_SIZE: int = Field(
        ge=1024,
        le=1048576,
        default=65536,
        description="Chunk size in bytes for streaming compressed data (default: 64KB)",
    )
    ZSTD_LEVEL: int = Field(
        ge=1,
        le=22,
        default=3,
        description="Zstandard compression level (1=fastest, 22=best compression, default: 3)",
    )
    GZIP_LEVEL: int = Field(
        ge=1,
        le=9,
        default=6,
        description="Gzip compression level (1=fastest, 9=best compression, default: 6)",
    )


class _DeveloperSettings(BaseSettings):
    """Development and debugging configuration.

    Controls developer-focused features like debug logging, profiling, and internal metrics.
    These settings are typically disabled in production environments.
    """

    model_config = SettingsConfigDict(
        env_prefix="AIPERF_DEV_",
    )

    MODE: bool = Field(
        default=False,
        description="Enable AIPerf Developer mode for internal metrics and debugging",
    )
    SHOW_EXPERIMENTAL_METRICS: bool = Field(
        default=False,
        description="[Developer use only] Show experimental metrics in output (requires DEV_MODE)",
    )


class _HTTPSettings(BaseSettings):
    """HTTP client socket and connection configuration.

    Controls low-level socket options, keepalive settings, DNS caching, and connection
    pooling for HTTP clients. These settings optimize performance for high-throughput
    streaming workloads.
    """

    model_config = SettingsConfigDict(
        env_prefix="AIPERF_HTTP_",
    )

    CONNECTION_LIMIT: int = Field(
        ge=1,
        le=65000,
        default=2500,
        description="Maximum number of concurrent HTTP connections",
    )
    KEEPALIVE_TIMEOUT: int = Field(
        ge=0,
        le=10000,
        default=300,
        description="HTTP connection keepalive timeout in seconds for connection pooling",
    )
    SO_RCVBUF: int = Field(
        ge=1024,
        default=10485760,  # 10MB
        description="Socket receive buffer size in bytes (default: 10MB for high-throughput streaming)",
    )
    SO_SNDBUF: int = Field(
        ge=1024,
        default=10485760,  # 10MB
        description="Socket send buffer size in bytes (default: 10MB for high-throughput streaming)",
    )
    TCP_KEEPCNT: int = Field(
        ge=1,
        le=100,
        default=1,
        description="Maximum number of keepalive probes to send before considering the connection dead",
    )
    TCP_KEEPIDLE: int = Field(
        ge=1,
        le=100000,
        default=60,
        description="Time in seconds before starting TCP keepalive probes on idle connections",
    )
    TCP_KEEPINTVL: int = Field(
        ge=1,
        le=100000,
        default=30,
        description="Interval in seconds between TCP keepalive probes",
    )
    TCP_USER_TIMEOUT: int = Field(
        ge=1,
        le=1000000,
        default=30000,
        description="TCP user timeout in milliseconds (Linux-specific, detects dead connections)",
    )
    TTL_DNS_CACHE: int = Field(
        ge=0,
        le=1000000,
        default=300,
        description="DNS cache TTL in seconds for aiohttp client sessions",
    )
    FORCE_CLOSE: bool = Field(
        default=False,
        description="Force close connections after each request",
    )
    ENABLE_CLEANUP_CLOSED: bool = Field(
        default=False,
        description="Enable cleanup of closed ssl connections",
    )
    USE_DNS_CACHE: bool = Field(
        default=True,
        description="Enable DNS cache",
    )
    SSL_VERIFY: bool = Field(
        default=True,
        description="Enable SSL certificate verification. Set to False to disable verification. "
        "WARNING: Disabling this is insecure and should only be used for testing in a trusted environment.",
    )
    REQUEST_CANCELLATION_SEND_TIMEOUT: float = Field(
        ge=10.0,
        le=3600.0,
        default=300.0,
        description="Safety net timeout in seconds for waiting for HTTP request to be fully sent "
        "when request cancellation is enabled. Used as fallback when no explicit timeout is configured "
        "to prevent hanging indefinitely while waiting for the request to be written to the socket.",
    )
    IP_VERSION: Literal["4", "6", "auto"] = Field(
        default="4",
        description="IP version for HTTP socket connections. "
        "Options: '4' (AF_INET, default), '6' (AF_INET6), or 'auto' (AF_UNSPEC, system chooses).",
    )
    TRUST_ENV: bool = Field(
        default=False,
        description="Trust environment variables for HTTP client configuration. "
        "When enabled, aiohttp will read proxy settings from HTTP_PROXY, HTTPS_PROXY, "
        "and NO_PROXY environment variables.",
    )
    X_SESSION_ID_FROM_CORRELATION_ID: bool = Field(
        default=False,
        description="Also send X-Session-ID with the stable X-Correlation-ID value. "
        "This transport setting is the supported way to enable generic HTTP session "
        "affinity. It is ADDITIVE (both headers are sent); --session-header only "
        "RENAMES the single correlation header.",
    )
    X_SESSION_AFFINITY_FROM_CORRELATION_ID: bool = Field(
        default=True,
        description="Also send X-Session-Affinity with the stable X-Correlation-ID value.",
    )
    X_SMG_ROUTING_KEY_FROM_CORRELATION_ID: bool = Field(
        default=False,
        description="Also send X-SMG-Routing-Key with the stable X-Correlation-ID value. "
        "This transport setting is the supported affinity path for the SGLang Model "
        "Gateway manual routing policy.",
    )
    X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID: bool = Field(
        default=False,
        description="Also send X-Dynamo-Session-ID with the stable X-Correlation-ID value, "
        "plus X-Dynamo-Parent-Session-ID on subagent children. This transport setting "
        "is the supported affinity path for a Dynamo frontend running "
        "--router-session-affinity-ttl-secs, pinning every turn of a session to the "
        "replica holding its KV prefix.",
    )
    METRICS_SCRAPE_READ_TIMEOUT: float = Field(
        ge=1.0,
        le=3600.0,
        default=30.0,
        description="Socket read timeout in seconds for metrics scrape sessions "
        "(server metrics and GPU telemetry). Bounds an endpoint that sends response "
        "headers and then stalls, which a connect-only timeout cannot detect.",
    )


class _Environment(BaseSettings):
    """
    Root environment configuration with nested subsystem settings.

    This is a singleton instance that loads configuration from environment variables
    with the AIPERF_ prefix. Settings are organized into logical subsystems for
    better discoverability and maintainability.

    All nested settings can be configured via environment variables using the pattern:
    AIPERF_{SUBSYSTEM}_{SETTING_NAME}

    Example:
        AIPERF_HTTP_CONNECTION_LIMIT=5000
        AIPERF_HTTP_SO_RCVBUF=20971520
    """

    model_config = SettingsConfigDict(
        env_prefix="AIPERF_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="allow",
    )

    # Nested subsystem settings (alphabetically ordered)
    ACCURACY: _AccuracySettings = Field(
        default_factory=_AccuracySettings,
        description="Accuracy benchmark settings (dataset version pins, etc.)",
    )
    COMPRESSION: _CompressionSettings = Field(
        default_factory=_CompressionSettings,
        description="Compression settings for streaming file transfers",
    )
    DEV: _DeveloperSettings = Field(
        default_factory=_DeveloperSettings,
        description="Development and debugging settings",
    )
    HTTP: _HTTPSettings = Field(
        default_factory=_HTTPSettings,
        description="HTTP client socket and connection settings",
    )

    @model_validator(mode="after")
    def validate_dev_mode(self) -> Self:
        """Validate that developer mode is enabled for features that require it."""
        if self.DEV.SHOW_EXPERIMENTAL_METRICS and not self.DEV.MODE:
            _logger.warning(
                "Developer mode is not enabled, disabling AIPERF_DEV_SHOW_EXPERIMENTAL_METRICS"
            )
            self.DEV.SHOW_EXPERIMENTAL_METRICS = False

        return self


# Global singleton instance
Environment = _Environment()
