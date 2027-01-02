# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plot upload view of the native exporter's ``mlflow_export.json`` receipt."""

from __future__ import annotations

from typing import TypedDict


class MLflowExportMetadata(TypedDict, total=False):
    """Native MLflow receipt fields used to resolve plot upload targets."""

    tracking_uri: str
    experiment: str
    run_id: str
    run_name: str | None
    benchmark_id: str | None
    parent_run_id: str | None
    live_streaming: bool
    reused_live_run: bool
    metric_keys: list[str]
    param_keys: list[str]
    tag_keys: list[str]
    uploaded_artifacts: list[str]
    exported_at_ns: int
    stream_started_at_ns: int
