# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic reconstruction of adaptive search planners."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import orjson

from aiperf.orchestrator.models import RunResult

if TYPE_CHECKING:
    from aiperf.orchestrator.search_planner.base import SearchPlanner

SEARCH_CHECKPOINT_FILENAME = "search_checkpoint.json"

SEARCH_CHECKPOINT_VERSION = 2
"""Version written by this release.

1: no ``version`` key; the Optuna planners drew their initial points at random.
2: the Optuna planners start from scrambled Sobol points.
"""


@dataclass(frozen=True)
class SearchCheckpoint:
    """The planner inputs read back from ``search_checkpoint.json``."""

    version: int
    history: list[tuple[dict[str, Any], list[RunResult]]]


def restore_planner_history(
    planner: SearchPlanner,
    history: list[tuple[dict[str, Any], list[RunResult]]],
    *,
    checkpoint_version: int = SEARCH_CHECKPOINT_VERSION,
) -> None:
    """Replay durable terminal results into a freshly constructed planner.

    Raises ``ValueError`` up front when the checkpoint is older than the
    planner's ``min_checkpoint_version``: its proposals would not replay.
    """
    # Plugin planners may implement the protocol without subclassing the base.
    min_version = getattr(planner, "min_checkpoint_version", 1)
    if history and checkpoint_version < min_version:
        raise ValueError(
            f"adaptive search checkpoint version {checkpoint_version} was written "
            f"by an earlier AIPerf release; {type(planner).__name__} needs version "
            f"{min_version} or later because its initial "
            "points changed from random draws to a scrambled Sobol design. Rerun "
            "the sweep from the start, or finish it on the earlier release."
        )
    for expected_values, results in history:
        proposal = planner.ask()
        if proposal is None:
            raise ValueError("adaptive planner converged before restoring its history")
        _, variation = proposal
        if variation.values != expected_values:
            raise ValueError(
                "adaptive planner proposed different values while restoring its history"
            )
        planner.tell(variation, results)


def write_search_checkpoint(
    base_dir: Path,
    history: list[tuple[dict[str, Any], list[RunResult]]],
) -> None:
    """Atomically persist the planner inputs needed after a pod restart."""
    payload = {
        "version": SEARCH_CHECKPOINT_VERSION,
        "iterations": [
            {
                "variation_values": values,
                "results": [result.model_dump(mode="json") for result in results],
            }
            for values, results in history
        ],
    }
    destination = base_dir / SEARCH_CHECKPOINT_FILENAME
    temporary = destination.with_suffix(".tmp")
    temporary.write_bytes(orjson.dumps(payload))
    temporary.replace(destination)


def read_search_checkpoint(base_dir: Path) -> SearchCheckpoint:
    """Read the last complete adaptive-search checkpoint, if one exists."""
    path = base_dir / SEARCH_CHECKPOINT_FILENAME
    if not path.is_file():
        return SearchCheckpoint(version=SEARCH_CHECKPOINT_VERSION, history=[])
    payload = orjson.loads(path.read_bytes())
    version = payload.get("version", 1)
    if not isinstance(version, int) or isinstance(version, bool):
        raise ValueError("adaptive search checkpoint has an invalid version")
    iterations = payload.get("iterations")
    if not isinstance(iterations, list):
        raise ValueError("adaptive search checkpoint has no iterations list")
    history: list[tuple[dict[str, Any], list[RunResult]]] = []
    for iteration in iterations:
        values = iteration.get("variation_values")
        results = iteration.get("results")
        if not isinstance(values, dict) or not isinstance(results, list):
            raise ValueError("adaptive search checkpoint has an invalid iteration")
        history.append(
            (values, [RunResult.model_validate(result) for result in results])
        )
    return SearchCheckpoint(version=version, history=history)
