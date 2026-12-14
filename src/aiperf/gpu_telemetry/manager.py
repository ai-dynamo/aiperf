# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from aiperf.common.base_component_service import BaseComponentService
from aiperf.common.control_structs import Command
from aiperf.common.enums import (
    CommAddress,
    CommandType,
    make_result_producer_capability,
)
from aiperf.common.environment import Environment
from aiperf.common.hooks import on_command, on_init, on_stop
from aiperf.common.messages import (
    PhaseBaselineRequestMessage,
    TelemetryRecordsMessage,
    TelemetryStatusMessage,
)
from aiperf.common.mixins import BaselineCollectorMixin
from aiperf.common.models import ErrorDetails, TelemetryRecord
from aiperf.common.protocols import PushClientProtocol
from aiperf.common.redact import redact_url
from aiperf.gpu_telemetry.protocols import GPUTelemetryCollectorProtocol
from aiperf.plugin import plugins
from aiperf.plugin.enums import GPUTelemetryCollectorType, PluginType

if TYPE_CHECKING:
    from aiperf.config.resolution.plan import BenchmarkRun

__all__ = ["GPUTelemetryManager"]


def _redacted(value: object) -> str:
    """Text with endpoint credentials removed; aiohttp errors embed the URL."""
    return redact_url(str(value))


@dataclass(slots=True)
class _CollectorCandidate:
    collector_type: GPUTelemetryCollectorType
    collector_id: str
    url: str | None = None


class GPUTelemetryManager(BaselineCollectorMixin, BaseComponentService):
    """Coordinates multiple TelemetryDataCollector instances for GPU telemetry collection.

    The GPUTelemetryManager coordinates multiple TelemetryDataCollector instances
    to collect GPU telemetry from multiple DCGM endpoints and send unified
    TelemetryRecordsMessage to RecordsManager.

    This service:
    - Manages lifecycle of TelemetryDataCollector instances
    - Collects telemetry from multiple DCGM endpoints
    - Sends TelemetryRecordsMessage to RecordsManager via message system
    - Handles errors gracefully with ErrorDetails
    - Follows centralized architecture patterns

    Args:
        run: BenchmarkRun carrying the BenchmarkConfig + per-run state.
        service_id: Optional unique identifier for this service instance
    """

    extra_capabilities: ClassVar[tuple[str, ...]] = (
        make_result_producer_capability("telemetry"),
    )

    def __init__(
        self,
        run: BenchmarkRun,
        service_id: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__(
            run=run,
            service_id=service_id,
            **kwargs,
        )

        self.records_push_client: PushClientProtocol = self.comms.create_push_client(
            CommAddress.RECORDS,
        )

        self._collectors: dict[str, GPUTelemetryCollectorProtocol] = {}
        self._collector_id_to_url: dict[str, str] = {}

        gpu_telemetry_cfg = self.run.cfg.gpu_telemetry
        self._telemetry_disabled = not gpu_telemetry_cfg.enabled
        # "Explicitly configured" means the user supplied URLs or a replay
        # metrics file. ``urls`` is always ``[]`` when unset (no None vs []
        # distinction), so emptiness alone is the unset signal.
        self._user_explicitly_configured_telemetry = (
            bool(gpu_telemetry_cfg.urls or gpu_telemetry_cfg.metrics_file)
            and not self._telemetry_disabled
        )

        self._collector_type = gpu_telemetry_cfg.collector

        # DCGM-specific endpoint configuration
        user_endpoints = gpu_telemetry_cfg.urls or []
        if isinstance(user_endpoints, str):
            user_endpoints = [user_endpoints]

        valid_endpoints = [self._normalize_dcgm_url(url) for url in user_endpoints]

        # Store user-provided endpoints separately for display filtering (excluding auto-inserted defaults)
        self._user_provided_endpoints = [
            ep
            for ep in valid_endpoints
            if ep not in Environment.GPU.DEFAULT_DCGM_ENDPOINTS
        ]

        # DCGM has well-known localhost defaults; every other remote exporter
        # must be declared explicitly. Avoid scraping DCGM defaults with an
        # NPU/other vendor collector.
        default_endpoints = (
            list(Environment.GPU.DEFAULT_DCGM_ENDPOINTS)
            if self._collector_type == GPUTelemetryCollectorType.DCGM
            else []
        )
        self._dcgm_endpoints = list(
            dict.fromkeys(default_endpoints + self._user_provided_endpoints)
        )

        self._collection_interval = Environment.GPU.COLLECTION_INTERVAL

        # Task for delayed shutdown, created when no endpoints are reachable
        self._shutdown_task: asyncio.Task[None] | None = None
        # Records and the terminal marker share one PUSH socket and one lock.
        # Closing admission under that lock makes the marker a causal boundary:
        # every accepted record is queued before it and none can follow it.
        self._records_push_lock = asyncio.Lock()
        self._telemetry_records_closed = False
        self._completion_marker_sent = False
        self._telemetry_sequence = 0

    @staticmethod
    def _normalize_dcgm_url(url: str) -> str:
        """Ensure DCGM URL ends with /metrics endpoint.

        Args:
            url: Base URL or full metrics URL

        Returns:
            str: URL ending with /metrics
        """
        url = url.rstrip("/")
        # Prometheus query endpoints are already complete; appending /metrics
        # would corrupt query parameters such as interval=60.
        from urllib.parse import urlparse

        if urlparse(url).path.rstrip("/").endswith("/api/v1/query"):
            return url
        if not url.endswith("/metrics"):
            url = f"{url}/metrics"
        return url

    def _compute_endpoints_for_display(
        self, reachable_defaults: list[str]
    ) -> list[str]:
        """Compute which DCGM endpoints should be displayed to the user.

        Filters endpoints for clean console output based on user configuration
        and reachability. This intentional filtering prevents cluttering the UI
        with unreachable default endpoints that the user didn't explicitly configure.

        Args:
            reachable_defaults: List of default DCGM endpoints that are reachable

        Returns:
            List of endpoint URLs to display in console/export output:
            - reachable_defaults if any defaults are reachable
            - user_provided_endpoints + reachable_defaults if custom endpoints and defaults reachable
            - user_provided_endpoints if user configured but no defaults reachable
            - Empty list if no reachable defaults and user did not configure telemetry
        """
        if reachable_defaults and self._user_provided_endpoints:
            return list(self._user_provided_endpoints) + reachable_defaults
        elif reachable_defaults:
            return reachable_defaults
        elif self._user_provided_endpoints:
            return self._user_provided_endpoints
        return []

    @on_init
    async def _initialize(self) -> None:
        """Initialize telemetry manager.

        Called automatically during service startup via @on_init hook.
        Actual collector initialization happens in _profile_configure_command
        after configuration is received from SystemController.
        """
        pass

    @on_command(CommandType.PROFILE_CONFIGURE)
    async def _profile_configure_command(self, message: Command) -> None:
        """Configure the telemetry collectors but don't start them yet.

        Creates collector instances based on the configured collector type,
        tests reachability, and sends status message to RecordsManager.
        If no collectors can be created, disables telemetry and stops the service.

        Args:
            message: Profile configuration command from SystemController
        """
        if self._telemetry_disabled:
            await self._send_telemetry_status(
                enabled=False,
                reason="disabled via --no-gpu-telemetry",
                endpoints_configured=[],
                endpoints_reachable=[],
            )
            return

        self._collectors.clear()
        self._collector_id_to_url.clear()

        candidates = self._collector_candidates()
        configured_sources, failure_reason = await self._configure_reachable_collectors(
            candidates
        )
        await self._send_configure_status(configured_sources, failure_reason)

    def _collector_candidates(self) -> list[_CollectorCandidate]:
        collector_name = str(self._collector_type)
        if plugins.get_gpu_telemetry_collector_metadata(self._collector_type).is_local:
            return [
                _CollectorCandidate(
                    collector_type=self._collector_type,
                    collector_id=f"{collector_name}_collector",
                )
            ]
        candidates: list[_CollectorCandidate] = []
        seen: dict[str, int] = {}
        for dcgm_url in self._dcgm_endpoints:
            # Built from the redacted URL so the id carries no credentials, and
            # suffixed so endpoints that differ only in credentials stay distinct.
            base_id = (
                f"collector_{redact_url(dcgm_url).replace(':', '_').replace('/', '_')}"
            )
            count = seen.get(base_id, 0)
            seen[base_id] = count + 1
            candidates.append(
                _CollectorCandidate(
                    collector_type=self._collector_type,
                    collector_id=base_id if count == 0 else f"{base_id}_{count}",
                    url=dcgm_url,
                )
            )
        return candidates

    async def _configure_reachable_collectors(
        self, candidates: list[_CollectorCandidate]
    ) -> tuple[list[str], str | None]:
        configured_sources: list[str] = []
        failure_reason: str | None = None
        for candidate in candidates:
            collector_name = str(candidate.collector_type)
            self.debug(f"GPU Telemetry: Configuring {collector_name} collector")
            try:
                CollectorClass = plugins.get_class(
                    PluginType.GPU_TELEMETRY_COLLECTOR,
                    candidate.collector_type,
                )
                collector = CollectorClass(
                    *([candidate.url] if candidate.url else []),
                    collection_interval=self._collection_interval,
                    record_callback=self._on_telemetry_records,
                    error_callback=self._on_telemetry_error,
                    collector_id=candidate.collector_id,
                )
                # Collectors stay keyed by the real URL, which is unique; every
                # value that reaches records, logs or status uses the redacted one.
                source_identifier = collector.endpoint_url
                shown = redact_url(source_identifier)
                configured_sources.append(shown)
                is_reachable = await collector.is_url_reachable()
                if not is_reachable:
                    self.warning(f"GPU Telemetry: {shown} is not reachable")
                    continue

                self._collectors[source_identifier] = collector
                self._collector_id_to_url[candidate.collector_id] = shown
                self.debug(f"GPU Telemetry: {shown} is reachable")
                baseline_failure_reason = await self._capture_collector_baseline(
                    collector,
                    candidate.collector_id,
                    source_identifier,
                )
                if baseline_failure_reason is not None:
                    failure_reason = baseline_failure_reason
            except RuntimeError as e:
                failure_reason = _redacted(e)
                self.error(f"GPU Telemetry: {failure_reason}")
            except Exception as e:  # fault-tolerant telemetry
                failure_reason = (
                    f"{collector_name} configuration failed: {_redacted(e)}"
                )
                self.error(
                    f"GPU Telemetry: Failed to configure {collector_name} collector: "
                    f"{_redacted(e)}"
                )
        return configured_sources, failure_reason

    async def _capture_collector_baseline(
        self,
        collector: GPUTelemetryCollectorProtocol,
        collector_id: str,
        source_identifier: str,
    ) -> str | None:
        shown = redact_url(source_identifier)
        self.info(f"GPU Telemetry: Capturing baseline metrics from {shown}")
        try:
            await collector.initialize()
        except (Exception, asyncio.CancelledError) as e:
            self.warning(
                f"GPU Telemetry: Failed to initialize {shown} during "
                f"baseline capture, disabling collector: {redact_url(repr(e))}"
            )
            self._collectors.pop(source_identifier, None)
            self._collector_id_to_url.pop(collector_id, None)
            return f"{shown} initialization failed: {_redacted(e)}"

        try:
            await collector.collect_and_process_metrics()
            self.debug(f"GPU Telemetry: Captured baseline from {shown}")
        except Exception as e:  # baseline scrape best-effort
            self.warning(
                f"GPU Telemetry: Failed to capture baseline from {shown} "
                f"(collector remains enabled): {_redacted(e)}"
            )
        return None

    async def _send_configure_status(
        self, configured_sources: list[str], failure_reason: str | None
    ) -> None:
        reachable_endpoints = [redact_url(url) for url in self._collectors]
        reachable_defaults = [
            ep
            for ep in Environment.GPU.DEFAULT_DCGM_ENDPOINTS
            if ep in reachable_endpoints
        ]
        is_local = plugins.get_gpu_telemetry_collector_metadata(
            self._collector_type
        ).is_local
        endpoints_for_display = (
            configured_sources
            if is_local
            else self._compute_endpoints_for_display(reachable_defaults)
        )

        if not self._collectors:
            reason = failure_reason or (
                f"{self._collector_type} not available or no GPUs found"
                if is_local
                else "no telemetry sources reachable"
            )
            await self._send_telemetry_status(
                enabled=False,
                reason=reason,
                endpoints_configured=endpoints_for_display,
                endpoints_reachable=[],
            )
            return

        await self._send_telemetry_status(
            enabled=True,
            reason=None,
            endpoints_configured=endpoints_for_display,
            endpoints_reachable=reachable_endpoints,
        )

    async def collect_baseline(self, message: PhaseBaselineRequestMessage) -> None:
        """Capture a one-shot telemetry scrape for a phase boundary."""
        if self._telemetry_disabled or not self._collectors:
            return
        errors: list[str] = []
        for telemetry_source_url, collector in list(self._collectors.items()):
            try:
                await collector.collect_and_process_metrics()
            except Exception as exc:  # one failed endpoint should not skip others
                errors.append(
                    f"{redact_url(telemetry_source_url)}: {type(exc).__name__}: {_redacted(exc)}"
                )
        if errors:
            raise RuntimeError("; ".join(errors))

    @on_command(CommandType.PROFILE_START)
    async def _on_start_profiling(self, message: Command) -> None:
        """Start all telemetry collectors.

        Initializes and starts each configured collector.
        If no collectors start successfully, sends disabled status to SystemController.

        Args:
            message: Profile start command from SystemController
        """
        if not self._collectors:
            # Telemetry disabled status was sent during configuration. Its
            # records completion marker must be sent before scheduling teardown:
            # the service may be reaped before the delayed shutdown runs.
            await self._send_collection_complete_marker()
            self._shutdown_task = self.execute_async(self._delayed_shutdown())
            return

        started_count = 0
        for telemetry_source_url, collector in self._collectors.items():
            try:
                await collector.start()
                started_count += 1
            except Exception as e:  # fault-tolerant telemetry
                self.error(
                    f"Failed to start collector for {redact_url(telemetry_source_url)}: "
                    f"{_redacted(e)}"
                )

        if started_count == 0:
            self.warning("No GPU telemetry collectors successfully started")
            await self._send_telemetry_status(
                enabled=False,
                reason="all collectors failed to start",
                endpoints_configured=self._compute_endpoints_for_display([]),
                endpoints_reachable=[],
            )
            self._shutdown_task = self.execute_async(self._delayed_shutdown())
            return

    @on_command(CommandType.PROFILE_CANCEL)
    async def _handle_profile_cancel_command(self, message: Command) -> None:
        """Stop all telemetry collectors when profiling is cancelled.

        Called when user cancels profiling or an error occurs during profiling.
        Stops all running collectors gracefully and cleans up resources.

        Args:
            message: Profile cancel command from SystemController
        """
        await self._stop_all_collectors()
        await self._send_collection_complete_marker()

    @on_command(CommandType.PROFILE_COMPLETE)
    async def _handle_profile_complete_command(self, message: Command) -> None:
        """Trigger final scrape when profiling completes.

        Ensures GPU telemetry captures final state for accurate counter deltas.
        This final scrape provides the end-point values needed for metrics like
        nvidia_energy_consumption and amd_energy_consumption, which are computed
        as (final - baseline).

        Args:
            message: Profile complete command from SystemController
        """
        if not self._collectors:
            self.debug("GPU Telemetry: Already stopped, skipping final scrape")
            await self._send_collection_complete_marker()
            return

        self.info("GPU Telemetry: Profiling complete, capturing final metrics...")

        for telemetry_source_url, collector in list(self._collectors.items()):
            try:
                await collector.collect_and_process_metrics()
                self.debug(
                    f"GPU Telemetry: Captured final state from "
                    f"{redact_url(telemetry_source_url)}"
                )
            except Exception as e:
                self.warning(
                    f"GPU Telemetry: Failed to capture final state from "
                    f"{redact_url(telemetry_source_url)}: {_redacted(e)}"
                )

        await self._stop_all_collectors()
        await self._send_collection_complete_marker()

    @on_stop
    async def _telemetry_manager_stop(self) -> None:
        """Stop all telemetry collectors during service shutdown.

        Called automatically by BaseComponentService lifecycle management via @on_stop hook.
        Ensures all collectors are properly stopped and cleaned up even if shutdown
        command was not received.
        """
        await self._stop_all_collectors()

    async def _delayed_shutdown(self) -> None:
        """Shutdown service after a delay to allow command response to be sent.

        Waits before calling stop() to ensure the command response
        has time to be published and transmitted to the SystemController.
        """
        await asyncio.sleep(Environment.GPU.SHUTDOWN_DELAY)
        await self._send_collection_complete_marker()
        await asyncio.shield(self.stop())

    async def _stop_all_collectors(self) -> None:
        """Stop all telemetry collectors.

        Attempts to stop each collector gracefully, logging errors but continuing with
        remaining collectors to ensure all resources are released. Does nothing if no
        collectors are configured.

        Errors during individual collector shutdown do not prevent other collectors
        from being stopped.
        """

        if not self._collectors:
            return

        for telemetry_source_url, collector in self._collectors.items():
            try:
                await collector.stop()
            except Exception as e:  # fault-tolerant telemetry
                self.error(
                    f"Failed to stop collector for {redact_url(telemetry_source_url)}: "
                    f"{_redacted(e)}"
                )

    async def _on_telemetry_records(
        self, records: list[TelemetryRecord], collector_id: str
    ) -> None:
        """Async callback for receiving telemetry records from collectors.

        Sends TelemetryRecordsMessage to RecordsManager via message system.
        Empty record lists are ignored.

        Args:
            records: List of TelemetryRecord objects from a collector
            collector_id: Unique identifier of the collector that sent the records
        """

        if not records:
            return

        try:
            async with self._records_push_lock:
                if self._telemetry_records_closed:
                    self.debug(
                        "GPU Telemetry: Ignoring a collector callback after the "
                        "completion boundary"
                    )
                    return
                telemetry_source_url = self._collector_id_to_url.get(collector_id, "")
                sequence = self._telemetry_sequence + 1
                message = TelemetryRecordsMessage(
                    service_id=self.service_id,
                    collector_id=collector_id,
                    telemetry_source_url=telemetry_source_url,
                    records=records,
                    error=None,
                    sequence=sequence,
                )
                await self.records_push_client.push(message)
                self._telemetry_sequence = sequence

        except Exception as e:
            self.error(f"Failed to send telemetry records: {e}")

    async def _send_collection_complete_marker(self) -> None:
        """Close record admission and queue an in-band completion marker.

        The command response travels over PUB/SUB and can overtake telemetry on
        the records PUSH/PULL socket. This marker shares the records socket, so
        RecordsManager can wait for a causal boundary before finalizing its
        JSONL stream exporters.

        Best-effort: several callers are shutdown paths, so a dead push
        transport must not turn a clean teardown into an exception. Both the
        closed-admission flag and the sent-flag are only latched on success,
        leaving a later caller free to retry. Records/errors that arrive
        while this call is in flight still see admission open, since the
        flag flip and the push happen under the same lock they check.
        ``CancelledError`` is not an ``Exception`` and so still propagates.
        """
        async with self._records_push_lock:
            if self._completion_marker_sent:
                return
            try:
                await self.records_push_client.push(
                    TelemetryRecordsMessage(
                        service_id=self.service_id,
                        collector_id=self.service_id,
                        telemetry_source_url="",
                        records=[],
                        error=None,
                        sequence=self._telemetry_sequence,
                        collection_complete=True,
                    )
                )
            except Exception as e:
                self.warning(
                    f"GPU Telemetry: Failed to send collection-complete marker: {e!r}"
                )
                return
            self._telemetry_records_closed = True
            self._completion_marker_sent = True

    async def _on_telemetry_error(self, error: ErrorDetails, collector_id: str) -> None:
        """Async callback for receiving telemetry errors from collectors.

        Sends error TelemetryRecordsMessage to RecordsManager via message system.
        The message contains an empty records list and the error details.

        Args:
            error: ErrorDetails describing the collection error
            collector_id: Unique identifier of the collector that encountered the error
        """

        try:
            async with self._records_push_lock:
                if self._telemetry_records_closed:
                    self.debug(
                        "GPU Telemetry: Ignoring a collector error after the "
                        "completion boundary"
                    )
                    return
                telemetry_source_url = self._collector_id_to_url.get(collector_id, "")
                sequence = self._telemetry_sequence + 1
                error_message = TelemetryRecordsMessage(
                    service_id=self.service_id,
                    collector_id=collector_id,
                    telemetry_source_url=telemetry_source_url,
                    records=[],
                    # aiohttp errors embed the request URL, credentials included.
                    error=error.model_copy(
                        update={
                            "message": _redacted(error.message),
                            "cause": _redacted(error.cause) if error.cause else None,
                        }
                    ),
                    sequence=sequence,
                )

                await self.records_push_client.push(error_message)
                self._telemetry_sequence = sequence

        except Exception as e:
            self.error(f"Failed to send telemetry error message: {e}")

    async def _send_telemetry_status(
        self,
        enabled: bool,
        reason: str | None = None,
        endpoints_configured: list[str] | None = None,
        endpoints_reachable: list[str] | None = None,
    ) -> None:
        """Send telemetry status message to SystemController.

        Publishes TelemetryStatusMessage to inform SystemController about telemetry
        availability and endpoint reachability. Used during configuration phase and
        when telemetry is disabled due to errors.

        Args:
            enabled: Whether telemetry collection is enabled/available
            reason: Optional human-readable reason for status
            endpoints_configured: Telemetry source URLs in configured scope for display
            endpoints_reachable: Telemetry source URLs that are accessible
        """
        try:
            # Every status path goes through here, so this is where endpoint
            # credentials are kept out of the published message.
            status_message = TelemetryStatusMessage(
                service_id=self.service_id,
                enabled=enabled,
                reason=redact_url(reason) if reason else reason,
                endpoints_configured=[
                    redact_url(u) for u in endpoints_configured or []
                ],
                endpoints_reachable=[redact_url(u) for u in endpoints_reachable or []],
            )

            await self.publish(status_message)

        except Exception as e:
            self.error(f"Failed to send telemetry status message: {e}")
