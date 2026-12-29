# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Display names for sweep variations.

Shared by the sweep expanders (which build value-derived labels) and the
MLflow live-streaming and export paths (which name each variation's run), so
the label format and the run-name policy have one implementation.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from aiperf.common.endpoint_credentials import (
    redact_sweep_display_label,
    redact_sweep_public_data,
    replace_secret_values,
)

if TYPE_CHECKING:
    from aiperf.config.sweep.config import SweepVariation

MAX_RUN_NAME_LENGTH = 250
"""MLflow's SQL tracking store keeps run names in a VARCHAR(250) column and does
not truncate them, so a longer name fails run creation on MySQL/Postgres."""

# Swept dataset fields end in a statistic (`datasets.main.prompts.isl.mean`),
# which alone does not say which distribution varied.
_STATISTIC_LEAVES = frozenset({"mean", "stddev", "median", "min", "max"})


def format_values_label(values: dict[str, Any]) -> str:
    """The ``"path=value, ..."`` label the value-derived expanders assign."""
    return ", ".join(f"{key}={value}" for key, value in values.items())


def dimension_names(values: dict[str, Any]) -> dict[str, str]:
    """TitleCased display name per swept dotted key.

    Uses the last segment (``phases.profiling.concurrency`` -> ``Concurrency``),
    widening to the last two when that segment is a statistic or is shared by
    several keys (``datasets.main.prompts.isl.mean`` -> ``IslMean``).
    """

    def title(segments: list[str]) -> str:
        return "".join(
            word.capitalize() for segment in segments for word in segment.split("_")
        )

    last = {key: key.rsplit(".", 1)[-1] for key in values}
    uses = Counter(last.values())
    return {
        key: title(
            key.split(".")[-2:]
            if uses[last[key]] > 1 or last[key] in _STATISTIC_LEAVES
            else [last[key]]
        )
        or key
        for key in values
    }


def fit_run_name(name: str) -> str:
    """Clamp any run name to what MLflow's tracking store accepts."""
    return name[:MAX_RUN_NAME_LENGTH]


def variation_run_name(
    variation: SweepVariation | None,
    trial: int,
    *,
    configured: str | None = None,
    secrets: Iterable[str] = (),
) -> str | None:
    """MLflow run name for one sweep variation, or None for a run outside a sweep.

    Every variation of a sweep shares ``--mlflow-run-name``, so siblings would
    collide in the MLflow UI. Each is named by its swept values
    (``Concurrency=4``), with the label appended when the values alone do not
    identify the variation (search iterations, Sobol/Latin-hypercube samples)
    and the 1-based trial appended for repeated trials. Nested (scenario) or
    empty values fall back to the label. A configured run name is kept as a
    prefix (``nightly / Concurrency=4``).

    Values go through the sweep display redaction, and every part through
    ``replace_secret_values``, so neither a credential-named axis nor a known
    credential under another key reaches the tracking server. When the name is
    too long, the values are shortened and the prefix and suffix kept.
    """
    from aiperf.config.sweep.config import _is_nested_override

    if variation is None or variation.is_placeholder:
        return None

    secrets = list(secrets)

    def scrub(text: str) -> str:
        return replace_secret_values(text, secrets)

    values = variation.values
    label = scrub(redact_sweep_display_label(variation.label))
    suffix = ""
    if values and not _is_nested_override(values):
        shown = redact_sweep_public_data(values)
        base = scrub(
            ", ".join(
                f"{dimension}={shown[key]}"
                for key, dimension in dimension_names(values).items()
            )
        )
        if variation.label != format_values_label(values):
            suffix = f" [{label}]"
    else:
        base = label

    if not base:
        return None
    if trial:
        suffix += f" (trial {trial + 1})"
    prefix = f"{scrub(configured)} / " if configured else ""
    budget = MAX_RUN_NAME_LENGTH - len(prefix) - len(suffix)
    return fit_run_name(prefix + base[: max(budget, 0)] + suffix)
