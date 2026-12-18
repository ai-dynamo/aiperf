# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared JSONL loader for reading per-request profiling records."""

import logging
from collections.abc import Generator
from pathlib import Path

import orjson

from aiperf.config.artifacts import OutputDefaults

logger = logging.getLogger(__name__)

DEFAULT_JSONL_FILENAME = str(OutputDefaults.PROFILE_EXPORT_JSONL_FILE)


def iter_profiling_records(
    artifacts_path: Path,
    jsonl_filename: str = DEFAULT_JSONL_FILENAME,
    *,
    raise_on_read_error: bool = False,
) -> Generator[dict, None, None]:
    """Yield validated profiling-phase metric records from a run's JSONL export.

    Filters to profiling phase, skips error records, malformed lines, and
    records with missing/invalid structure. Each yielded dict is the
    ``"metrics"`` mapping from a valid record.

    Args:
        artifacts_path: Path to the run's artifacts directory.
        jsonl_filename: JSONL filename within the artifacts directory.
        raise_on_read_error: Re-raise an ``OSError`` hit while reading instead
            of logging it and ending iteration, and raise ``FileNotFoundError``
            when the file is missing instead of yielding nothing. Records
            already yielded are then known to be a partial read, so callers
            that must not use a truncated file can discard them.

    Yields:
        The ``metrics`` dict from each valid profiling-phase record.
    """
    jsonl_path = artifacts_path / jsonl_filename
    if not jsonl_path.exists():
        if raise_on_read_error:
            raise FileNotFoundError(jsonl_path)
        return

    skipped = 0
    try:
        with open(jsonl_path, "rb") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = orjson.loads(line)
                except orjson.JSONDecodeError:
                    skipped += 1
                    continue

                if not isinstance(record, dict):
                    skipped += 1
                    continue

                metadata = record.get("metadata", {})
                if not isinstance(metadata, dict):
                    continue
                if metadata.get("benchmark_phase") != "profiling":
                    continue
                if record.get("error") is not None:
                    continue

                metrics = record.get("metrics", {})
                if not isinstance(metrics, dict):
                    continue

                yield metrics
    except OSError:
        if raise_on_read_error:
            raise
        logger.exception("I/O error reading %s", jsonl_path)
    finally:
        # One summary per file: callers such as the search planner re-read the
        # same JSONL every iteration, so a per-line warning floods the log.
        if skipped:
            logger.warning(
                "Skipped %d malformed or non-dict JSONL line(s) in %s",
                skipped,
                jsonl_path,
            )


def list_metric_samples(metric_name: str, values: list[object]) -> list[float]:
    """Return one finite sample per element of a registered list metric."""
    from aiperf.common.enums import MetricValueType
    from aiperf.common.finite import is_finite_value
    from aiperf.metrics import MetricRegistry

    metric_class = MetricRegistry.get_class_or_none(metric_name)
    if metric_class is None or metric_class.value_type not in (
        MetricValueType.INT_LIST,
        MetricValueType.FLOAT_LIST,
    ):
        return []
    return [
        float(sample)
        for sample in values
        if isinstance(sample, int | float) and is_finite_value(sample)
    ]


def load_single_metric(
    artifacts_path: Path,
    metric_name: str,
    jsonl_filename: str = DEFAULT_JSONL_FILENAME,
) -> list[float]:
    """Extract values for a single metric from a run's JSONL export.

    Args:
        artifacts_path: Path to the run's artifacts directory.
        metric_name: Name of the metric to extract (e.g. "time_to_first_token").
        jsonl_filename: JSONL filename within the artifacts directory.

    Returns:
        List of float metric values. Empty if file is missing or has no matches.
    """
    values: list[float] = []
    jsonl_path = artifacts_path / jsonl_filename
    for metrics in iter_profiling_records(artifacts_path, jsonl_filename):
        metric_entry = metrics.get(metric_name)
        if metric_entry is None or not isinstance(metric_entry, dict):
            continue
        value = metric_entry.get("value")
        if value is None:
            continue
        if isinstance(value, list):
            values.extend(list_metric_samples(metric_name, value))
            continue
        try:
            values.append(float(value))
        except (ValueError, TypeError):
            logger.warning(
                "Skipping non-numeric value for %s in %s",
                metric_name,
                jsonl_path,
            )
    return values


def load_all_metrics(
    artifacts_path: Path,
    jsonl_filename: str = DEFAULT_JSONL_FILENAME,
) -> dict[str, list[float]]:
    """Extract all metric values from a run's JSONL export.

    Args:
        artifacts_path: Path to the run's artifacts directory.
        jsonl_filename: JSONL filename within the artifacts directory.

    Returns:
        Dict mapping metric name to list of float values.
        Empty dict if the file is missing, empty, or unreadable.
    """
    result: dict[str, list[float]] = {}
    jsonl_path = artifacts_path / jsonl_filename
    for metrics in iter_profiling_records(artifacts_path, jsonl_filename):
        for metric_name, metric_entry in metrics.items():
            value = (
                metric_entry.get("value") if isinstance(metric_entry, dict) else None
            )
            if value is None:
                continue
            if isinstance(value, list):
                if samples := list_metric_samples(metric_name, value):
                    result.setdefault(metric_name, []).extend(samples)
                continue
            try:
                float_value = float(value)
            except (ValueError, TypeError):
                logger.warning(
                    "Skipping non-numeric metric value for %s in %s",
                    metric_name,
                    jsonl_path,
                )
                continue
            if metric_name not in result:
                result[metric_name] = []
            result[metric_name].append(float_value)
    return result
