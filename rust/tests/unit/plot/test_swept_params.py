# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests for swept parameter detection.

This module tests the functionality for detecting which configuration parameters
vary across runs in multi-run plots.
"""

import pandas as pd
import pytest

from aiperf.plot.core.swept_params import (
    detect_swept_parameters,
)


@pytest.fixture
def multi_run_df():
    """
    Create sample multi-run DataFrame with varying parameters.

    Returns:
        DataFrame with model, concurrency, and other config params.
    """
    return pd.DataFrame(
        {
            "model": ["model-a"] * 3 + ["model-b"] * 3,
            "concurrency": [1, 4, 8] * 2,
            "batch_size": [32] * 6,  # Constant
            "temperature": [0.7] * 6,  # Constant
            "profiling.start_time": [1000 + i for i in range(6)],  # Should be ignored
            "endpoint.url": [f"http://host{i}" for i in range(6)],  # Should be ignored
            "metric_value": [100 + i * 10 for i in range(6)],
        }
    )


@pytest.fixture
def empty_df():
    """
    Create empty DataFrame for edge case testing.

    Returns:
        Empty DataFrame.
    """
    return pd.DataFrame()


@pytest.fixture
def constant_params_df():
    """
    Create DataFrame where all parameters are constant.

    Returns:
        DataFrame with no varying parameters.
    """
    return pd.DataFrame(
        {
            "model": ["model-a"] * 5,
            "concurrency": [4] * 5,
            "temperature": [0.7] * 5,
        }
    )


class TestDetectSweptParameters:
    """Tests for detect_swept_parameters function."""

    def test_detect_swept_basic(self, multi_run_df):
        """Test detection of swept parameters in typical multi-run scenario."""
        swept = detect_swept_parameters(multi_run_df)

        # Should detect model and concurrency as swept (varying)
        assert "model" in swept
        assert "concurrency" in swept

        # Should not detect constants
        assert "batch_size" not in swept
        assert "temperature" not in swept

        # Should ignore default ignore params
        assert "profiling.start_time" not in swept
        assert "endpoint.url" not in swept

    def test_detect_swept_empty_dataframe(self, empty_df):
        """Test detection with empty DataFrame returns empty list."""
        swept = detect_swept_parameters(empty_df)
        assert swept == []

    def test_detect_swept_no_varying_params(self, constant_params_df):
        """Test detection when all parameters are constant."""
        swept = detect_swept_parameters(constant_params_df)
        assert swept == []

    def test_detect_swept_custom_ignore_set(self):
        """Test detection with custom ignore parameter set."""
        df = pd.DataFrame(
            {
                "model": ["a", "b", "a"],
                "custom_param": [1, 2, 3],
                "ignore_me": [10, 20, 30],
            }
        )

        # Use custom ignore set
        swept = detect_swept_parameters(df, ignore_params={"ignore_me"})

        assert "model" in swept
        assert "custom_param" in swept
        assert "ignore_me" not in swept

    def test_detect_swept_with_nans(self):
        """Test detection handles NaN values correctly."""
        df = pd.DataFrame(
            {
                "model": ["a", "b", None, "a"],
                "concurrency": [1, 2, None, 1],
            }
        )

        swept = detect_swept_parameters(df)

        # Both should be detected as varying (NaN is dropped before uniqueness check)
        assert "model" in swept
        assert "concurrency" in swept
