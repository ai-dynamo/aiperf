# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A record excluded by the export mask must not change the sweep estimator.

Regression for #1905: ICL data from an excluded record (a warmup request, for
example) used to switch the whole export to the ICL-aware estimators, even when
no selected record had a usable ICL interval. Decode throughput then dropped to
zero for the selected records.
"""

from __future__ import annotations

import numpy as np
import pytest

from aiperf.metrics.accumulator_sweeps import compute_sweep_curves
from aiperf.metrics.column_store import ColumnStore
from aiperf.metrics.ragged_series import RaggedSeries

# Two content chunks 750 ns apart, so this record carries one ICL interval.
WITH_ICL = {
    "start_ns": 0.0,
    "generation_start_ns": 250.0,
    "end_ns": 1_000.0,
    "metrics": {
        "output_sequence_length": 3.0,
        "input_sequence_length": 10.0,
        "inter_chunk_latency": [750.0],
    },
}
# One content chunk, then a usage-only chunk: no ICL interval.
WITHOUT_ICL = {
    "start_ns": 11_000.0,
    "generation_start_ns": 11_250.0,
    "end_ns": 12_000.0,
    "metrics": {"output_sequence_length": 4.0, "input_sequence_length": 10.0},
}

CURVES = ("throughput", "throughput_per_user", "tokens_in_flight")


def _store(records: dict[int, dict]) -> ColumnStore:
    store = ColumnStore(initial_capacity=4, list_backend_cls=RaggedSeries)
    for idx in sorted(records):
        rec = records[idx]
        store.ingest(
            idx,
            record_metrics=rec["metrics"],
            start_ns=rec["start_ns"],
            end_ns=rec["end_ns"],
            generation_start_ns=rec["generation_start_ns"],
        )
    return store


def _assert_same_curves(actual, expected) -> None:
    for name in CURVES:
        np.testing.assert_array_equal(
            getattr(actual, f"{name}_ts"), getattr(expected, f"{name}_ts"), name
        )
        np.testing.assert_allclose(
            getattr(actual, name), getattr(expected, name), err_msg=name
        )


def test_excluded_icl_record_does_not_zero_selected_decode_throughput() -> None:
    both = _store({0: WITH_ICL, 1: WITHOUT_ICL})
    selected_only = _store({1: WITHOUT_ICL})

    masked = compute_sweep_curves(both, mask=np.array([False, True]))

    assert np.any(masked.throughput > 0)
    _assert_same_curves(masked, compute_sweep_curves(selected_only))


@pytest.mark.parametrize("mask", [None, np.array([True, False])])
def test_selected_icl_record_keeps_icl_estimator(mask) -> None:
    both = _store({0: WITH_ICL, 1: WITHOUT_ICL})

    curves = compute_sweep_curves(both, mask=mask)

    if mask is not None:
        _assert_same_curves(curves, compute_sweep_curves(_store({0: WITH_ICL})))
    # ICL-aware throughput has one +rate/-rate event pair per ICL interval.
    assert np.any(curves.throughput > 0)
    assert 250.0 in curves.throughput_ts and 1_000.0 in curves.throughput_ts
