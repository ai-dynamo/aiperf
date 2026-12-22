# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pydantic import Field

from aiperf.common.models.base_models import AIPerfBaseModel


class JsonMetricResult(AIPerfBaseModel):
    """The result values of a single metric for JSON export.

    NOTE:
    The shape of this model originates from GenAI-Perf JSON output for
    downstream-tool compatibility. New fields may be added when AIPerf
    surfaces information GenAI-Perf does not (e.g. `count`, `sum` added in
    schema 1.1). The native writer owns schema evolution through
    ``JSON_SCHEMA_VERSION`` in the results crate's ``export::genai_perf``. Coordinate
    field changes with that writer and ``docs/reference/json-export-schema.md``;
    do not remove or rename existing fields without a matching schema bump.
    """

    unit: str = Field(description="The unit of the metric, e.g. 'ms' or 'requests/sec'")
    avg: float | None = None
    p1: float | None = None
    p5: float | None = None
    p10: float | None = None
    p25: float | None = None
    p50: float | None = None
    p75: float | None = None
    p90: float | None = None
    p95: float | None = None
    p99: float | None = None
    min: int | float | None = None
    max: int | float | None = None
    std: float | None = None
    count: int | None = Field(
        default=None,
        description=(
            "Number of records contributing to this metric's distribution. "
            "Present only for record-type metrics; omitted for derived/aggregate "
            "scalar metrics where the count would trivially be 1 and risks being "
            "misread as the request count."
        ),
    )
    sum: int | float | None = Field(
        default=None,
        description=(
            "Sum of all metric values across records. Present for record-type "
            "metrics with at least one observation; absent for derived/aggregate "
            "metrics whose value is itself the computed total or rate."
        ),
    )
