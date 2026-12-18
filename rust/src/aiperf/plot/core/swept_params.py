# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Swept parameter detection for multi-run plots.

Automatically detects which configuration parameters vary across runs
for the multi-run plot controller.
"""

import pandas as pd

# Default parameters to ignore when detecting swept parameters
DEFAULT_IGNORE_PARAMS = {
    "profiling.start_time",
    "profiling.end_time",
    "loadgen.random_seed",
    "endpoint.url",
    "run_id",
    "run_path",
}


def detect_swept_parameters(
    df: pd.DataFrame, ignore_params: set[str] | None = None
) -> list[str]:
    """
    Detect which parameters vary across runs in the DataFrame.

    Args:
        df: DataFrame with configuration columns
        ignore_params: Set of parameter names to ignore (uses defaults if None)

    Returns:
        List of column names that have more than one unique value
    """
    if ignore_params is None:
        ignore_params = DEFAULT_IGNORE_PARAMS

    swept_params = []

    for col in df.columns:
        # Skip ignored parameters
        if col in ignore_params:
            continue

        # Check if this column has more than one unique value
        unique_values = df[col].dropna().unique()
        if len(unique_values) > 1:
            swept_params.append(col)

    return swept_params
