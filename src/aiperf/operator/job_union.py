# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unified view of AIPerfJobs: cluster CRs + PVC result directories.

The operator UI treats "a job" as a single logical concept, but the data lives
in two planes:

1. Cluster CRs (ephemeral, live state: workers, pods, phase).
2. PVC result directories (persistent, historical state: metrics, config).

This module joins the two by `(namespace, name)` and stamps each entry with a
`source` field so callers can reason about provenance.
"""

from __future__ import annotations

import asyncio
import logging
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any

import orjson
import zstandard

from aiperf.common.results_markers import ready_marker_path

# Import at module level so tests can monkeypatch these bindings directly.
from aiperf.kubernetes.client import find_aiperf_job, list_aiperf_jobs
from aiperf.kubernetes.crd_models import MetricsSummary
from aiperf.kubernetes.models import AIPerfJobInfo
from aiperf.operator import runs_index
from aiperf.operator.artifact_names import find_summary_path
from aiperf.operator.results_layout import resolve_run_dir
from aiperf.operator.runs_index import zstd_decompress

if TYPE_CHECKING:
    from kubernetes_asyncio.client import ApiClient

    from aiperf.operator.runs_index_models import RunIndexRow

logger = logging.getLogger("aiperf.operator.job_union")

# Marker filename the sweep-controller drops into each child's results dir at
# CR-create time. Persisting the sweep linkage on disk preserves the parent
# pointer after the AIPerfJob CR is TTL-reaped.
_SWEEP_MARKER_FILE = "sweep.json"
_ARCHIVED_PHASE_PLACEHOLDER = "Archived"
_PVC_SCAN_CACHE_TTL_SECONDS = 5.0
_MAX_PVC_SCAN_CACHE_ENTRIES = 32


@dataclass(slots=True)
class _PVCScanCache:
    """Bounded snapshots of archived PVC jobs."""

    entries: OrderedDict[
        tuple[str, str | None], tuple[float, tuple[AIPerfJobInfo, ...]]
    ] = field(default_factory=OrderedDict)


# A list request must always fetch live CR status, but completed PVC artifacts
# change much less frequently. Caching this half avoids a full directory walk
# for each dashboard poll while bounded storage prevents one-off results roots
# from accumulating in a long-lived results server.
_pvc_scan_cache = _PVCScanCache()


@dataclass(frozen=True, slots=True)
class SweepLinkage:
    """Sweep lineage retained with an archived child run."""

    sweep_name: str | None = None
    variation_index: int | None = None
    variation_label: str | None = None
    trial_index: int | None = None
    sweep_run_epoch: str | None = None
    """Parent sweep's run epoch, used to locate that epoch's children.json."""

    variation_values: str | None = None
    """Swept parameter values as a bounded JSON object string.

    Adaptive planners label variations ``search_iter_NNNN``, so the label alone
    says nothing about what was tried; these values are what a reader wants.
    ``sweep.json`` predates the field, so it is normally resolved from the
    parent sweep epoch's ``children.json`` -- see
    :func:`_variation_values_from_children_manifest`.
    """


def _coerce_index(raw: Any) -> int | None:
    try:
        return int(raw) if raw is not None else None
    except (TypeError, ValueError):
        return None


def _sweep_linkage(job_dir: Path) -> SweepLinkage:
    """Read complete sweep lineage from a child's on-disk marker."""
    marker = job_dir / _SWEEP_MARKER_FILE
    if not marker.is_file():
        return SweepLinkage()
    try:
        doc = orjson.loads(marker.read_bytes())
    except (OSError, orjson.JSONDecodeError) as e:
        logger.warning(f"sweep.json unreadable at {marker}: {e}")
        return SweepLinkage()
    return SweepLinkage(
        sweep_name=doc.get("sweep_name") or None,
        variation_index=_coerce_index(doc.get("variation_index")),
        variation_label=doc.get("variation_label") or None,
        trial_index=_coerce_index(doc.get("trial_index")),
        sweep_run_epoch=str(doc.get("sweep_run_epoch") or "") or None,
        variation_values=doc.get("variation_values") or None,
    )


def _variation_values_from_children_manifest(
    base_dir: Path,
    namespace: str,
    linkage: SweepLinkage,
    child_name: str,
) -> str | None:
    """Read this child's swept values from its sweep epoch's ``children.json``.

    ``sweep.json`` carries the linkage but not the values (the marker predates
    the field), while ``children.json`` -- the same manifest ``GET
    /sweeps/{ns}/{name}/children`` serves -- carries both. Without this the
    archived half of ``detail.children`` is structurally value-less, and an
    archived adaptive sweep renders nothing but ``search_iter_NNNN``: the
    marker's mere presence makes ``detail.children`` non-empty, which is
    exactly the condition under which SweepDetail skips the children fetch.

    Returns None whenever the manifest is missing, unreadable, or has no entry
    for ``child_name`` -- callers fall back to ``variation_label``.
    """
    if not linkage.sweep_name or not linkage.sweep_run_epoch:
        return None
    manifest = (
        base_dir
        / namespace
        / "sweeps"
        / linkage.sweep_name
        / linkage.sweep_run_epoch
        / "children.json"
    )
    try:
        doc = orjson.loads(manifest.read_bytes())
    except (OSError, orjson.JSONDecodeError) as e:
        logger.debug(f"children.json unavailable at {manifest}: {e}")
        return None
    if not isinstance(doc, dict):
        return None
    for entry in doc.get("children") or []:
        if isinstance(entry, dict) and entry.get("name") == child_name:
            return entry.get("variation_values") or None
    return None


def _sweep_linkage_from_marker(
    job_dir: Path,
) -> tuple[str | None, int | None, str | None]:
    """Read sweep linkage from the per-child ``sweep.json`` marker.

    Returns ``(None, None, None)`` if the marker is absent or unreadable —
    this is the expected path for standalone (non-sweep) jobs.
    """
    linkage = _sweep_linkage(job_dir)
    return linkage.sweep_name, linkage.variation_index, linkage.variation_label


def _read_summary(path: Path) -> dict[str, Any] | None:
    """Load a profile export summary or return None if unreadable."""
    try:
        payload = path.read_bytes()
        if path.suffix == ".zst":
            payload = zstd_decompress(payload)
        summary = orjson.loads(payload)
        return summary if isinstance(summary, dict) else None
    except (OSError, ValueError, zstandard.ZstdError) as e:
        logger.warning(f"Skipping unreadable summary {path}: {e}")
        return None


def _summary_path(run: Path) -> Path | None:
    return find_summary_path(run)


def _mtime_iso(path: Path) -> str:
    """Return the file's mtime as an ISO-8601 UTC timestamp with a Z suffix."""
    return (
        datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
        .isoformat()
        .replace("+00:00", "Z")
    )


def archived_stub(
    namespace: str,
    name: str,
    *,
    run_dir: Path,
    name_dir: Path,
) -> AIPerfJobInfo:
    """Build a minimal archived ``AIPerfJobInfo`` for a run dir with no summary.

    A historical epoch directory may exist on disk (and be enumerated by
    ``GET /api/v1/jobs/{ns}/{name}/epochs``) before any
    ``profile_export_aiperf.json`` is written -- typically a run that failed or
    was cancelled mid-flight. ``_archived_from_summary`` can't be used because
    it requires a parsed summary, so this returns a stub that ``find_any_job``
    hands back instead of ``None``, letting the run-detail page render an
    "Unknown / archived" placeholder rather than 404ing the SPA into the
    "Operator API unreachable" banner.

    ``name_dir`` is the per-name parent (one above the epoch dir); the sweep
    linkage marker -- when present -- is read from there so child jobs of a
    sweep keep their breadcrumb wiring even when the controller never wrote
    a summary. ``run_dir``'s mtime populates ``created`` for deterministic
    ordering on archived list pages.
    """
    phase, error = _archived_outcome(run_dir, {})
    sweep_name, variation_index, variation_label = _sweep_linkage_from_marker(name_dir)
    return AIPerfJobInfo(
        name=name,
        namespace=namespace,
        phase=phase or "Unknown",
        error=error,
        job_id=name,
        created=_mtime_iso(run_dir),
        source="archived",
        sweep_name=sweep_name,
        variation_index=variation_index,
        variation_label=variation_label,
    )


def _utc_iso(value: Any) -> str | None:
    """Return an API timestamp as an RFC 3339 UTC string when it is parseable."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return value
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _archived_request_count(
    summary: dict[str, Any], projected: dict[str, Any]
) -> int | None:
    """Prefer successes plus errors, retaining zero and legacy count-only exports."""
    count = projected.get("total_requests")
    if count is None:
        raw = summary.get("request_count")
        count = raw.get("avg", raw.get("count")) if isinstance(raw, dict) else raw
    try:
        return int(count) if count is not None else None
    except (ValueError, TypeError, OverflowError):
        return None


def _kpi_fields_from_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """Project the KPI fields the live ``AIPerfJobCR.to_info`` path emits.

    Returns a dict with ``ttft_ms``, ``output_token_throughput_tps``,
    ``inter_token_latency_ms``, ``total_requests``, ``error_rate``, all
    ``None`` when the corresponding metric / scalar is absent. The lookup
    shape matches live ``status.summary`` because we project through
    :class:`MetricsSummary` first.
    """
    projected = MetricsSummary.from_metrics(summary).to_status_dict()

    def _stat(tag: str, stat: str) -> float | None:
        entry = projected.get(tag)
        if not isinstance(entry, dict):
            return None
        val = entry.get(stat)
        return float(val) if isinstance(val, (int, float)) else None

    error_rate: float | None = None
    raw_err = projected.get("error_rate")
    if isinstance(raw_err, (int, float)):
        error_rate = float(raw_err)

    return {
        "ttft_ms": _stat("time_to_first_token", "avg"),
        "output_token_throughput_tps": _stat("output_token_throughput", "avg"),
        "inter_token_latency_ms": _stat("inter_token_latency", "avg"),
        "total_requests": _archived_request_count(summary, projected),
        "error_rate": error_rate,
    }


def _archived_outcome(
    run_dir: Path | None, summary: dict[str, Any]
) -> tuple[str | None, str | None]:
    """Keep legacy archives neutral when there is no explicit terminal evidence."""
    marker = runs_index._read_run_marker(run_dir) if run_dir else {}
    phase, error = runs_index._disk_run_outcome(marker, summary)
    return (None, None) if phase == "Succeeded" else (phase, error)


def _archived_progress(
    summary: dict[str, Any], completed: int | None
) -> tuple[int | None, float | None]:
    """The exported request count spans profiling phases, excluding warmup."""
    config = summary.get("input_config")
    phases = config.get("phases") if isinstance(config, dict) else None
    if not isinstance(phases, list):
        return None, None
    total = 0
    for phase in phases:
        if not isinstance(phase, dict):
            return None, None
        kind = phase.get("kind") or phase.get("name")
        if kind == "warmup":
            continue
        # With another stop condition, requests is a cap rather than a target.
        if phase.get("duration") is not None or phase.get("sessions") is not None:
            return None, None
        count = phase.get("requests")
        if kind != "profiling" or type(count) is not int or count <= 0:
            return None, None
        total += count
    if not total or completed is None:
        return total or None, None
    return total, min(100.0, max(0, completed) / total * 100)


def _archived_from_summary(
    namespace: str,
    name: str,
    summary: dict[str, Any],
    *,
    mtime_iso: str,
    run_dir: Path | None = None,
    name_dir: Path | None = None,
    base_dir: Path | None = None,
) -> AIPerfJobInfo:
    """Build an archived ``AIPerfJobInfo`` from a summary JSON dict.

    When ``name_dir`` is supplied, also reads ``sweep.json`` from that
    directory to populate sweep linkage for archived sweep children whose
    parent CR has been TTL-reaped. ``base_dir`` additionally enables the
    swept-values lookup in the parent sweep epoch's ``children.json``; without
    it the entry still carries linkage, just no values.
    """
    phase, error = _archived_outcome(run_dir, summary)
    start_time = _utc_iso(summary.get("start_time"))
    end_time = _utc_iso(summary.get("end_time"))

    rt = summary.get("request_throughput") or {}
    throughput = rt.get("avg") if isinstance(rt, dict) else None
    lat = summary.get("request_latency") or {}
    latency_p99 = lat.get("p99") if isinstance(lat, dict) else None

    kpi = _kpi_fields_from_summary(summary)
    _, progress = _archived_progress(summary, kpi["total_requests"])

    ic = summary.get("input_config") or {}
    models = (ic.get("models") or {}).get("items") or []
    model: str | None = None
    if models:
        first = models[0]
        model = first.get("name") if isinstance(first, dict) else first
    endpoint = ic.get("endpoint") or {}
    urls = endpoint.get("urls") or []
    endpoint_url = urls[0] if urls else None

    linkage = _sweep_linkage(name_dir) if name_dir is not None else SweepLinkage()
    variation_values = linkage.variation_values
    if variation_values is None and base_dir is not None:
        variation_values = _variation_values_from_children_manifest(
            base_dir, namespace, linkage, name
        )

    return AIPerfJobInfo(
        name=name,
        namespace=namespace,
        phase=phase or _ARCHIVED_PHASE_PLACEHOLDER,
        job_id=name,
        workers_ready=0,
        workers_total=0,
        current_phase=None,
        error=error,
        start_time=start_time,
        completion_time=end_time,
        created=start_time or mtime_iso,
        progress_percent=progress,
        throughput_rps=float(throughput) if throughput is not None else None,
        latency_p99_ms=float(latency_p99) if latency_p99 is not None else None,
        ttft_ms=kpi["ttft_ms"],
        output_token_throughput_tps=kpi["output_token_throughput_tps"],
        inter_token_latency_ms=kpi["inter_token_latency_ms"],
        total_requests=kpi["total_requests"],
        error_rate=kpi["error_rate"],
        model=model,
        endpoint=endpoint_url,
        source="archived",
        sweep_name=linkage.sweep_name,
        variation_index=linkage.variation_index,
        variation_label=linkage.variation_label,
        variation_values=variation_values,
        trial_index=linkage.trial_index,
    )


def _scan_pvc_jobs(
    base_dir: Path,
    *,
    namespace: str | None = None,
) -> list[AIPerfJobInfo]:
    """Walk completed PVC run directories and build archived entries.

    Skips namespaces other than ``namespace`` if supplied; skips dirs with no
    resolvable run dir. Runs without a summary JSON are represented by a
    minimal stub when the readiness marker is present, because
    ``artifacts.summary: false`` still produces a valid CSV-only completed run.
    """
    if not base_dir.exists() or not base_dir.is_dir():
        return []

    out: list[AIPerfJobInfo] = []
    for ns_dir in sorted(base_dir.iterdir()):
        if not ns_dir.is_dir() or (namespace is not None and ns_dir.name != namespace):
            continue
        for name_dir in sorted(ns_dir.iterdir()):
            if not name_dir.is_dir():
                continue
            archived = _archived_job_from_dir(base_dir, ns_dir, name_dir)
            if archived is not None:
                out.append(archived)
    return out


async def _recent_pvc_jobs(
    results_dir: Path,
    *,
    namespace: str | None,
) -> list[AIPerfJobInfo]:
    """Return a short-lived snapshot of archived jobs without sharing models."""
    key = (str(results_dir), namespace)
    now = monotonic()
    cached = _pvc_scan_cache.entries.get(key)
    if cached is not None and cached[0] > now:
        _pvc_scan_cache.entries.move_to_end(key)
        return [job.model_copy(deep=True) for job in cached[1]]

    scanned = await asyncio.to_thread(_scan_pvc_jobs, results_dir, namespace=namespace)
    snapshot = tuple(job.model_copy(deep=True) for job in scanned)
    _pvc_scan_cache.entries[key] = (
        monotonic() + _PVC_SCAN_CACHE_TTL_SECONDS,
        snapshot,
    )
    _pvc_scan_cache.entries.move_to_end(key)
    while len(_pvc_scan_cache.entries) > _MAX_PVC_SCAN_CACHE_ENTRIES:
        _pvc_scan_cache.entries.popitem(last=False)
    return [job.model_copy(deep=True) for job in snapshot]


def _archived_job_from_dir(
    base_dir: Path,
    namespace_dir: Path,
    name_dir: Path,
) -> AIPerfJobInfo | None:
    """Build one archived job entry from a PVC name directory, if complete."""
    run = resolve_run_dir(base_dir, namespace_dir.name, name_dir.name)
    if run is None:
        return None
    summary_path = _summary_path(run)
    if summary_path is None:
        if not ready_marker_path(run).is_file():
            return None
        return archived_stub(
            namespace_dir.name,
            name_dir.name,
            run_dir=run,
            name_dir=name_dir,
        )
    summary = _read_summary(summary_path)
    if summary is None:
        return None
    return _archived_from_summary(
        namespace_dir.name,
        name_dir.name,
        summary,
        mtime_iso=_mtime_iso(summary_path),
        run_dir=run,
        name_dir=name_dir,
        base_dir=base_dir,
    )


# Map from profile_export nested metric path -> flat status.summary key.
# Each entry: (flat_key, summary_key, nested_field). A source of None
# (value absent or nested missing) means the key is OMITTED from the output,
# so downstream UI code that does ``summary.throughput_rps ?? null`` picks
# up the fall-through instead of a silently-null key.
def _summary_from_profile_export(summary: dict[str, Any]) -> dict[str, Any]:
    """Project a curated nested metric view from a profile_export summary.

    ``profile_export_aiperf.json`` stores AIPerf metric tags
    (``request_throughput``, ``request_latency``, ...) at the top level of
    the dict. This helper passes that through ``MetricsSummary.from_metrics``
    so archived jobs land in ``status.summary`` with the same nested
    ``{tag: {avg, p50, p99, ...}}`` shape as live CRs.
    """
    return MetricsSummary.from_metrics(summary).to_status_dict()


def synthesize_status_from_summary(
    namespace: str,
    name: str,
    summary: dict[str, Any],
    conditions: list[dict[str, Any]] | None = None,
    *,
    phase: str | None = None,
) -> dict[str, Any]:
    """Build a ``status``-shaped dict for an archived (PVC-only) job.

    The returned dict matches the schema a live CR's ``status`` subresource
    exposes (jobId, phase, workers, conditions, phases, summary, timestamps),
    so the UI can consume it through the same code path as live jobs — just
    with pods/workers empty. ``status.summary`` is a curated nested
    ``{metric_tag: {avg, p50, p99, ...}}`` projection of the
    ``profile_export_aiperf.json`` payload via :func:`_summary_from_profile_export`.

    Args:
        namespace: Kubernetes namespace of the original job (retained for
            symmetry with the live-CR caller; not currently embedded).
        name: AIPerfJob name — written into ``status.jobId``.
        summary: The parsed ``profile_export_aiperf.json`` dict.
        conditions: Optional list of condition dicts to pass through verbatim.
            When omitted, a single ``{type: <phase>, status: "True"}`` entry
            is synthesized from the resolved ``phase`` argument, which
            defaults to ``"Archived"``.

    Returns:
        A dict with keys ``jobId, phase, startTime, completionTime,
        currentPhase, workers, conditions, phases, summary``. Archived is
        terminal. Incomplete runs report progress only for known request plans.
    """
    del namespace  # reserved for future use
    resolved_phase = str(phase or _ARCHIVED_PHASE_PLACEHOLDER)
    if conditions is None:
        conditions = [{"type": resolved_phase, "status": "True"}]

    projected = _summary_from_profile_export(summary)
    completed = _archived_request_count(summary, projected)
    total, percent = _archived_progress(summary, completed)
    if percent is None and resolved_phase not in {"Failed", "Cancelled", "Unknown"}:
        total = completed or 0
        percent = 100.0

    return {
        "jobId": name,
        "phase": resolved_phase,
        "startTime": summary.get("start_time"),
        "completionTime": summary.get("end_time"),
        "currentPhase": "completed",
        "workers": {"ready": 0, "total": 0},
        "conditions": conditions,
        "phases": {
            "benchmark": {
                "requestsCompleted": completed or 0,
                "requestsTotal": total,
                "requestsProgressPercent": percent,
            }
        },
        "summary": projected,
    }


def _apply_indexed_phase(job: AIPerfJobInfo, row: RunIndexRow | None) -> None:
    """Overlay the durable indexed terminal phase onto an archived job."""
    if row is not None and row.phase:
        if job.phase != row.phase or row.error:
            job.error = row.error
        job.phase = row.phase
    # Apply the legacy fallback only after resolving the verdict. A measured
    # 100% is still valid when every request ran but the benchmark failed.
    if job.progress_percent is None and job.phase in {
        _ARCHIVED_PHASE_PLACEHOLDER,
        "Succeeded",
        "Completed",
    }:
        job.progress_percent = 100.0


async def _indexed_rows_by_key(
    jobs: list[AIPerfJobInfo],
) -> dict[tuple[str, str], RunIndexRow]:
    """Return latest indexed rows for the archived jobs on a list page."""
    if not jobs or not runs_index.is_open():
        return {}
    try:
        rows = await runs_index.list_all_latest()
    except Exception as e:  # noqa: BLE001 - disk history remains available
        logger.warning(f"runs_index.list_all_latest failed, phases stay archived: {e}")
        return {}
    return {(row.namespace, row.job_id): row for row in rows}


async def _indexed_row_for(
    namespace: str,
    name: str,
    epoch: str | None,
) -> RunIndexRow | None:
    """Return the pinned or latest indexed row for one archived job."""
    if not runs_index.is_open():
        return None
    try:
        if epoch is not None and epoch != "latest":
            return await runs_index.get_run(namespace, name, epoch)
        return await runs_index.get_latest_run(namespace, name)
    except Exception as e:  # noqa: BLE001 - disk history remains available
        logger.warning(f"runs_index lookup failed for {namespace}/{name}: {e}")
        return None


def _parse_sort_ts(ts: str | None) -> float:
    if not ts:
        return 0.0
    candidate = ts[:-1] + "+00:00" if ts.endswith("Z") else ts
    try:
        return datetime.fromisoformat(candidate).astimezone(UTC).timestamp()
    except ValueError:
        return 0.0


def _backfill_cr_from_archived(cr: AIPerfJobInfo, pvc: AIPerfJobInfo) -> None:
    """Promote a live CR entry to ``source="both"`` and backfill PVC-only fields.

    Mutates ``cr`` in place. The CR wins on every field it already carries
    (it has live worker/phase data); the archived half only fills the
    historical fields the CR is silent about.
    """
    cr.source = "both"
    if cr.throughput_rps is None:
        cr.throughput_rps = pvc.throughput_rps
    if cr.latency_p99_ms is None:
        cr.latency_p99_ms = pvc.latency_p99_ms
    if cr.model is None:
        cr.model = pvc.model
    if cr.endpoint is None:
        cr.endpoint = pvc.endpoint
    if cr.sweep_name is None:
        cr.sweep_name = pvc.sweep_name
    if cr.variation_index is None:
        cr.variation_index = pvc.variation_index
    if cr.variation_label is None:
        cr.variation_label = pvc.variation_label
    if cr.variation_values is None:
        cr.variation_values = pvc.variation_values
    if cr.trial_index is None:
        cr.trial_index = pvc.trial_index


async def list_all_jobs(
    api: ApiClient | None,
    results_dir: Path,
    *,
    all_namespaces: bool = True,
    namespace: str | None = None,
) -> list[AIPerfJobInfo]:
    """Return the union of cluster CRs and PVC result directories.

    Keyed by (namespace, name). Overlap entries are tagged ``source="both"``
    using the CR's values as the base (it has live worker/phase data) and
    letting PVC fields through only where the CR doesn't already carry them.
    """
    cr_jobs: list[AIPerfJobInfo] = []
    try:
        cr_jobs = await list_aiperf_jobs(
            api,
            all_namespaces=all_namespaces,
            namespace=namespace,
        )
    except Exception as e:  # noqa: BLE001 - broad by design: PVC still usable
        logger.warning(f"list_aiperf_jobs failed, continuing PVC-only: {e}")
        cr_jobs = []
    # Freshly stamped source=live (even though the default is live, make it
    # explicit so the "both" promotion below is unambiguous).
    for j in cr_jobs:
        j.source = "live"

    # Archived artifacts are immutable after publication. Keep a short-lived,
    # bounded snapshot so dashboard polling does not repeatedly walk a large
    # results PVC, while every request still reads fresh live CR status.
    pvc_jobs = await _recent_pvc_jobs(results_dir, namespace=namespace)

    indexed = await _indexed_rows_by_key(pvc_jobs)
    for pvc_job in pvc_jobs:
        _apply_indexed_phase(
            pvc_job,
            indexed.get((pvc_job.namespace, pvc_job.name)),
        )

    cr_keys = {(j.namespace, j.name) for j in cr_jobs}
    out: list[AIPerfJobInfo] = list(cr_jobs)
    for pj in pvc_jobs:
        key = (pj.namespace, pj.name)
        if key in cr_keys:
            for cj in out:
                if (cj.namespace, cj.name) == key:
                    _backfill_cr_from_archived(cj, pj)
                    break
        else:
            out.append(pj)
    return sorted(out, key=lambda j: _parse_sort_ts(j.created), reverse=True)


async def _find_live_cr(
    api: ApiClient | None, namespace: str, name: str
) -> AIPerfJobInfo | None:
    """Look up the live CR half of a job, returning None on lookup failure."""
    try:
        cr = await find_aiperf_job(api, name, namespace)
    except Exception as e:  # noqa: BLE001
        logger.warning(f"find_aiperf_job failed, falling back to PVC: {e}")
        return None
    if cr is not None:
        cr.source = "live"
    return cr


def _find_archived_job(
    results_dir: Path,
    namespace: str,
    name: str,
    epoch: str | None,
) -> AIPerfJobInfo | None:
    """Load the archived (PVC) half of a job, or None when absent/unreadable."""
    run = resolve_run_dir(results_dir, namespace, name, epoch=epoch)
    if run is None:
        return None
    summary_path = _summary_path(run)
    if summary_path is None:
        if epoch is not None and epoch != "latest" or ready_marker_path(run).is_file():
            # Pinned incomplete runs and ready CSV-only runs remain addressable
            # even though no JSON summary is available.
            return archived_stub(namespace, name, run_dir=run, name_dir=run.parent)
        return None
    data = _read_summary(summary_path)
    if data is None:
        return None
    # ``run`` is the epoch-specific dir; the sweep marker lives at the
    # per-name root one level up since sweep linkage is fixed for a
    # given child name (not per-epoch). ``run.parent`` resolves to
    # ``<results_dir>/<ns>/<name>`` for any epoch, latest or pinned.
    return _archived_from_summary(
        namespace,
        name,
        data,
        mtime_iso=_mtime_iso(summary_path),
        run_dir=run,
        name_dir=run.parent,
        base_dir=results_dir,
    )


async def find_any_job(
    api: ApiClient | None,
    results_dir: Path,
    namespace: str,
    name: str,
    *,
    epoch: str | None = None,
) -> AIPerfJobInfo | None:
    """Return the unified view of a single job or None if neither source has it.

    If both sources have it, CR wins on live fields and ``source="both"``.

    When ``epoch`` is supplied, the archived half is pinned to
    ``<results_dir>/<ns>/<name>/<epoch>/`` rather than the ``latest.txt``
    pointer, and the live CR half is dropped — the
    live CR always reflects the *current* run, so merging it into a request
    for a historical epoch would conflate epochs. ``epoch`` of ``"latest"``
    or ``None`` falls through to ``latest.txt`` (legacy behavior).
    """
    cr = await _find_live_cr(api, namespace, name)
    pvc = await asyncio.to_thread(
        _find_archived_job, results_dir, namespace, name, epoch
    )
    if pvc is not None:
        _apply_indexed_phase(pvc, await _indexed_row_for(namespace, name, epoch))

    # Caller asked for a specific historical epoch: never merge the live CR.
    if epoch is not None and epoch != "latest":
        return pvc

    if cr is None:
        return pvc
    if pvc is None:
        return cr
    # Both present: backfill missing CR fields from PVC.
    _backfill_cr_from_archived(cr, pvc)
    return cr
