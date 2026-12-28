# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pydantic import ConfigDict

from aiperf.config.base import BaseConfig

__all__ = ["MetricsConfig"]


class MetricsConfig(BaseConfig):
    """Configuration for benchmark metric aggregation behavior.

    At construction, ``ColumnStore`` selects the list-valued metric backend.
    The default is ``ragged``. Set ``AIPERF_METRICS_LIST_BACKEND=tdigest`` to
    use the sketch and ``AIPERF_METRICS_TDIGEST_COMPRESSION`` to tune it.

    Reserved as the home for any future user-facing metric-aggregation knobs.
    """

    model_config = ConfigDict(extra="forbid", validate_default=True)
