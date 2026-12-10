# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ascend NPU telemetry collector using the ``npu-smi`` CLI.

Collects board power, die temperature and AI Core utilization for every NPU
visible to the current process. ``npu-smi`` ships with the Ascend driver, so no
Python package is required; the collector shells out to it once per collection
interval and parses the human-readable tables emitted by the driver.

Power is reported in W and is the only metric required by the energy-efficiency
analyzer. ``npu-smi`` does not expose a cumulative energy counter on all driver
versions, so ``ascend_energy_consumption`` is intentionally optional and the
analyzer falls back to integrating ``ascend_power`` over the profiling window.
"""

from __future__ import annotations

import asyncio
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass

from aiperf.common.environment import Environment
from aiperf.common.hooks import background_task, on_init, on_stop
from aiperf.common.mixins import AIPerfLifecycleMixin
from aiperf.common.models import (
    ErrorDetails,
    GpuMetadata,
    TelemetryMetrics,
    TelemetryRecord,
)
from aiperf.gpu_telemetry.constants import (
    ASCEND_GPU_TELEMETRY_PLATFORM,
    NPU_SOURCE_IDENTIFIER,
)
from aiperf.gpu_telemetry.protocols import TErrorCallback, TRecordCallback

__all__ = ["NpuSmiTelemetryCollector"]

NPU_SMI_BINARY = "npu-smi"
_NPU_SMI_TIMEOUT_S = 5.0
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_POWER_KV_RE = re.compile(r"power\s*\(w\)\s*:\s*([0-9.]+)", re.IGNORECASE)
_NPU_ID_KV_RE = re.compile(r"NPU ID\s*:\s*(\d+)", re.IGNORECASE)


def _run_npu_smi(args: list[str]) -> str:
    """Run ``npu-smi`` with ``args`` and return stdout.

    Raises:
        RuntimeError: if the binary is missing, exits non-zero, or times out.
    """
    try:
        completed = subprocess.run(
            [NPU_SMI_BINARY, *args],
            capture_output=True,
            text=True,
            timeout=_NPU_SMI_TIMEOUT_S,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "npu-smi not found. The Ascend driver/toolkit must be installed and "
            "on PATH to collect NPU telemetry."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"npu-smi {' '.join(args)} timed out") from exc
    if completed.returncode != 0:
        raise RuntimeError(
            f"npu-smi {' '.join(args)} exited {completed.returncode}: "
            f"{completed.stderr.strip()}"
        )
    return completed.stdout


def _split_table_row(line: str) -> list[str] | None:
    """Split a ``|``-delimited ``npu-smi`` table row into stripped cells."""
    stripped = line.strip()
    if not stripped.startswith("|") or not stripped.endswith("|"):
        return None
    return [cell.strip() for cell in stripped.strip("|").split("|")]


def _table_rows(text: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for line in text.splitlines():
        cells = _split_table_row(line)
        if cells:
            rows.append(cells)
    return rows


def _first_number(text: str) -> float | None:
    match = _NUMBER_RE.search(text)
    return float(match.group()) if match else None


def _numbers(text: str) -> list[float]:
    return [float(value) for value in _NUMBER_RE.findall(text)]


def _find_row(rows: list[list[str]], keyword: str) -> tuple[int, int] | None:
    """Return ``(row, cell)`` of the first cell containing ``keyword``."""
    for row_index, cells in enumerate(rows):
        for cell_index, cell in enumerate(cells):
            if keyword.lower() in cell.lower():
                return row_index, cell_index
    return None


def _parse_key_value_power(text: str) -> dict[int, dict[str, float]]:
    """Parse the key/value power view (``npu-smi info -t power -i N``)."""
    devices: dict[int, dict[str, float]] = {}
    current_id: int | None = None
    for line in text.splitlines():
        id_match = _NPU_ID_KV_RE.search(line)
        if id_match:
            current_id = int(id_match.group(1))
            continue
        power_match = _POWER_KV_RE.search(line)
        if power_match:
            devices[current_id or 0] = {"power": float(power_match.group(1))}
    return devices


def _parse_power_table(text: str) -> dict[int, dict[str, float]]:
    """Parse per-NPU power/temperature/AICore samples from ``npu-smi`` output.

    Supports the two-line-per-NPU overview table (``npu-smi info``) and the
    single-NPU detail view (``npu-smi info -t power -i N``). The overview's
    header packs ``Power(W)`` and ``Temp(C)`` into one cell, so numbers are
    matched positionally against the header tokens rather than assuming one
    value per cell.

    Returns:
        Mapping of NPU id to ``{"power": W, "temperature": C, "aicore": %}``.
        Values whose column is absent from the output are omitted.
    """
    rows = _table_rows(text)
    power_header = _find_row(rows, "power")
    if power_header is None:
        return _parse_key_value_power(text)
    power_header_row, power_cell_index = power_header

    header_cell = rows[power_header_row][power_cell_index].lower()
    packed_temperature = "temp" in header_cell
    packed_aicore = "aicore" in header_cell
    temperature_header = _find_row(rows, "temp")
    aicore_header = _find_row(rows, "aicore")

    devices: dict[int, dict[str, float]] = {}
    for cells in rows[power_header_row + 1 :]:
        if len(cells) <= power_cell_index:
            continue
        first_tokens = cells[0].split()
        if not first_tokens or not first_tokens[0].isdigit():
            continue
        npu_id = int(first_tokens[0])
        power_values = _numbers(cells[power_cell_index])
        if not power_values:
            continue
        sample: dict[str, float] = {"power": power_values[0]}
        if packed_temperature and len(power_values) > 1:
            sample["temperature"] = power_values[1]
        elif (
            temperature_header is not None
            and temperature_header[0] == power_header_row
            and temperature_header[1] != power_cell_index
        ):
            _, temperature_cell = temperature_header
            if len(cells) > temperature_cell:
                temperature = _first_number(cells[temperature_cell])
                if temperature is not None:
                    sample["temperature"] = temperature
        if packed_aicore and len(power_values) > 2:
            sample["aicore"] = power_values[2]
        elif (
            aicore_header is not None
            and aicore_header[0] == power_header_row
            and aicore_header[1] != power_cell_index
        ):
            _, aicore_cell = aicore_header
            if len(cells) > aicore_cell:
                aicore = _first_number(cells[aicore_cell])
                if aicore is not None:
                    sample["aicore"] = aicore
        devices.setdefault(npu_id, sample)
    return devices


def _parse_npu_ids(text: str) -> list[int]:
    """Extract NPU ids from ``npu-smi info -l``, key/value, or overview output."""
    ids: set[int] = {int(match.group(1)) for match in _NPU_ID_KV_RE.finditer(text)}
    for cells in _table_rows(text):
        tokens = cells[0].split()
        if tokens and tokens[0].isdigit():
            ids.add(int(tokens[0]))
    return sorted(ids)


@dataclass(frozen=True, slots=True)
class _NpuDevice:
    npu_id: int
    metadata: GpuMetadata


class NpuSmiTelemetryCollector(AIPerfLifecycleMixin):
    """Collects Ascend NPU telemetry by scraping ``npu-smi``.

    Args:
        collection_interval: Seconds between collections (defaults to the
            shared GPU telemetry interval).
        record_callback: Async callback receiving ``TelemetryRecord`` batches.
        error_callback: Async callback receiving collection errors.
        collector_id: Unique collector identifier.
    """

    def __init__(
        self,
        collection_interval: float = Environment.GPU.COLLECTION_INTERVAL,
        record_callback: TRecordCallback | None = None,
        error_callback: TErrorCallback | None = None,
        collector_id: str = "npu_collector",
    ) -> None:
        super().__init__(id=collector_id)
        self._collection_interval = collection_interval
        self._record_callback = record_callback
        self._error_callback = error_callback
        self._devices: list[_NpuDevice] = []
        self._initialized = False
        self._lock = threading.Lock()
        self._warned_unsupported_format = False

    @classmethod
    def validate_environment(cls) -> None:
        """Verify that ``npu-smi`` is installed and at least one NPU exists."""
        if shutil.which(NPU_SMI_BINARY) is None:
            raise RuntimeError(
                "npu-smi not found. Install the Ascend driver/toolkit or use a "
                "remote NPU exporter instead."
            )
        try:
            ids = _parse_npu_ids(_run_npu_smi(["info", "-l"]))
        except RuntimeError as exc:  # surface a concise, actionable message
            raise RuntimeError(f"npu-smi is not usable: {exc}") from exc
        if not ids:
            raise RuntimeError("npu-smi did not report any NPU")

    @property
    def endpoint_url(self) -> str:
        return NPU_SOURCE_IDENTIFIER

    @property
    def collection_interval(self) -> float:
        return self._collection_interval

    async def is_url_reachable(self) -> bool:
        """Return True when ``npu-smi`` reports at least one NPU."""
        try:
            return await asyncio.to_thread(self._probe_devices)
        except Exception:
            return False

    def _probe_devices(self) -> bool:
        return bool(self._discover_npu_ids())

    @staticmethod
    def _discover_npu_ids() -> list[int]:
        try:
            ids = _parse_npu_ids(_run_npu_smi(["info", "-l"]))
        except RuntimeError:
            ids = []
        if not ids:
            ids = _parse_npu_ids(_run_npu_smi(["info"]))
        return ids

    @staticmethod
    def _query_model_name(npu_id: int) -> str:
        try:
            text = _run_npu_smi(["info", "-t", "board", "-i", str(npu_id)])
        except RuntimeError:
            return "Ascend NPU"
        for cells in _table_rows(text):
            for cell in cells:
                lowered = cell.lower()
                if "product name" in lowered or "chip name" in lowered:
                    value = cell.split(":", 1)[-1].strip()
                    if value and value.lower() not in {"product name", "chip name"}:
                        return value
        return "Ascend NPU"

    @on_init
    async def _initialize_devices(self) -> None:
        with self._lock:
            devices = self._build_devices()
            if not devices:
                raise RuntimeError("No Ascend NPU detected via npu-smi")
            self._devices = devices
            self._initialized = True
        self.info(f"npu-smi initialized with {len(devices)} NPU(s)")

    def _build_devices(self) -> list[_NpuDevice]:
        return [
            _NpuDevice(
                npu_id=npu_id,
                metadata=GpuMetadata(
                    gpu_index=index,
                    gpu_uuid=f"NPU-{npu_id}",
                    gpu_model_name=self._query_model_name(npu_id),
                    device=f"npu{npu_id}",
                    hostname="localhost",
                    platform=ASCEND_GPU_TELEMETRY_PLATFORM,
                ),
            )
            for index, npu_id in enumerate(self._discover_npu_ids())
        ]

    @on_stop
    async def _shutdown(self) -> None:
        with self._lock:
            self._initialized = False
            self._devices = []
        self.debug("npu-smi collector shutdown complete")

    @background_task(immediate=True, interval=lambda self: self.collection_interval)
    async def _collect_metrics_loop(self) -> None:
        """Periodic collection task that runs while the collector is RUNNING."""
        await self._collect_and_process_metrics()

    async def collect_and_process_metrics(self) -> None:
        """Perform a one-shot scrape and dispatch records via the callback."""
        await self._collect_and_process_metrics()

    async def _collect_and_process_metrics(self) -> None:
        try:
            records = await asyncio.to_thread(self._collect_records)
            if records and self._record_callback:
                await self._record_callback(records, self.id)
        except Exception as exc:  # telemetry must never crash the benchmark
            if self._error_callback:
                try:
                    await self._error_callback(
                        ErrorDetails.from_exception(exc), self.id
                    )
                except Exception as callback_error:
                    self.error(f"Failed to send error via callback: {callback_error}")
            else:
                self.error(f"NPU telemetry collection error: {exc}")

    def _collect_records(self) -> list[TelemetryRecord]:
        with self._lock:
            if not self._initialized or not self._devices:
                return []
            devices = list(self._devices)

        samples = self._scrape_power_table()
        if not samples:
            if not self._warned_unsupported_format:
                self.warning(
                    "npu-smi output does not expose a parsable power table; "
                    "NPU power telemetry is unavailable"
                )
                self._warned_unsupported_format = True
            return []

        now_ns = time.time_ns()
        records: list[TelemetryRecord] = []
        for device in devices:
            sample = samples.get(device.npu_id)
            if sample is None:
                sample = self._query_single_power(device.npu_id)
            if not sample:
                continue
            metrics = TelemetryMetrics(
                ascend_power=sample.get("power"),
                ascend_temperature=sample.get("temperature"),
                ascend_aicore_utilization=sample.get("aicore"),
            )
            records.append(
                TelemetryRecord(
                    timestamp_ns=now_ns,
                    telemetry_source_url=NPU_SOURCE_IDENTIFIER,
                    **device.metadata.model_dump(),
                    telemetry_data=metrics,
                )
            )
        return records

    @staticmethod
    def _scrape_power_table() -> dict[int, dict[str, float]]:
        """Scrape all NPUs in one or two ``npu-smi`` calls.

        Tries the overview table first, then the driver's all-device
        ``-t power`` table for environments where the overview format is not
        parseable. Per-device ``-i`` queries are reserved for partial results
        because they cost one subprocess per NPU per collection interval.
        """
        for args in (["info"], ["info", "-t", "power"]):
            try:
                samples = _parse_power_table(_run_npu_smi(args))
            except RuntimeError:
                samples = {}
            if samples:
                return samples
        return {}

    @staticmethod
    def _query_single_power(npu_id: int) -> dict[str, float]:
        try:
            samples = _parse_power_table(
                _run_npu_smi(["info", "-t", "power", "-i", str(npu_id)])
            )
        except RuntimeError:
            return {}
        return samples.get(npu_id) or next(
            (sample for sample in samples.values() if sample), {}
        )
