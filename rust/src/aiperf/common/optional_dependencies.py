# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Helpers for optional runtime dependency messaging."""

MLFLOW_EXTRA = "aiperf[mlflow]"


def install_optional_dependency_hint(extra: str) -> str:
    return f"Install with: pip install '{extra}' or uv add '{extra}'."


def mlflow_dependency_message(feature: str) -> str:
    return (
        f"{feature} but the optional MLflow dependency is not installed. "
        f"{install_optional_dependency_hint(MLFLOW_EXTRA)}"
    )
