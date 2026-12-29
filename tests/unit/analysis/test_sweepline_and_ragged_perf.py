# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for ICL sweep-line memory optimizations and GrowableArray/RaggedSeries bulk writes."""

import numpy as np
import pytest
from pytest import param

from aiperf.analysis.sweepline import (
    _sweep_line_cumsum,
    throughput_sweep_line_icl,
    tokens_in_flight_sweep_line_icl,
)
from aiperf.common.growable_array import GrowableArray
from aiperf.metrics.accumulator_sweeps import compute_sweep_curves
from aiperf.metrics.column_store import ColumnStore
from aiperf.metrics.ragged_series import RaggedSeries


def _reference_throughput_icl(
    gen_start: np.ndarray,
    out_tok: np.ndarray,
    icl_vals: np.ndarray,
    rec_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent per-record scalar oracle for throughput_sweep_line_icl."""
    ts_list: list[float] = []
    delta_list: list[float] = []
    by_rec: dict[int, list[float]] = {}
    for val, r in zip(icl_vals, rec_idx, strict=True):
        by_rec.setdefault(int(r), []).append(float(val))
    for r, gaps in by_rec.items():
        gs = float(gen_start[r])
        osl = float(out_tok[r])
        if np.isnan(gs) or np.isnan(osl) or osl < 1:
            continue
        pos_count = sum(1 for g in gaps if g > 0)
        if pos_count == 0:
            continue
        tpm = (osl - 1.0) / pos_count
        cum = 0.0
        for g in gaps:
            cum += g
            if g > 0:
                end = gs + cum
                start = end - g
                rate = tpm / g
                ts_list.extend([start, end])
                delta_list.extend([rate, -rate])
    if not ts_list:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    return _sweep_line_cumsum(
        np.array(ts_list, dtype=np.float64), np.array(delta_list, dtype=np.float64)
    )


def _reference_tokens_in_flight_icl(
    start_ns: np.ndarray,
    gen_start: np.ndarray,
    end_ns: np.ndarray,
    in_tok: np.ndarray,
    out_tok: np.ndarray,
    icl_vals: np.ndarray,
    rec_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent per-record scalar oracle for tokens_in_flight_sweep_line_icl."""
    ts_list: list[float] = []
    delta_list: list[float] = []
    by_rec: dict[int, list[float]] = {}
    for val, r in zip(icl_vals, rec_idx, strict=True):
        by_rec.setdefault(int(r), []).append(float(val))
    for r in range(len(out_tok)):
        s, gs, e = float(start_ns[r]), float(gen_start[r]), float(end_ns[r])
        isl, osl = float(in_tok[r]), float(out_tok[r])
        pf_valid = not np.isnan(s) and not np.isnan(isl) and not np.isnan(gs) and gs > s
        if pf_valid:
            ts_list.append(s)
            delta_list.append(isl)
        gaps = by_rec.get(r, [])
        has_icl = False
        if gaps and not np.isnan(gs) and not np.isnan(osl) and osl >= 1:
            tpc = (osl - 1.0) / len(gaps)
            cum = 0.0
            for g in gaps:
                cum += g
                if g >= 0:
                    has_icl = True
                    arr_t = gs + cum
                    if not np.isnan(e) and arr_t >= e:
                        arr_t = float(np.nextafter(e, -np.inf))
                    ts_list.append(arr_t)
                    delta_list.append(tpc)
        if has_icl:
            ts_list.append(gs)
            delta_list.append(1.0)
        if not np.isnan(e):
            if pf_valid and has_icl:
                ts_list.append(e)
                delta_list.append(-(isl + osl))
            elif pf_valid:
                ts_list.append(e)
                delta_list.append(-isl)
            elif has_icl:
                ts_list.append(e)
                delta_list.append(-osl)
    if not ts_list:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    return _sweep_line_cumsum(
        np.array(ts_list, dtype=np.float64), np.array(delta_list, dtype=np.float64)
    )


def test_growable_array_extend_sequence_and_extend_fill_dtype_and_callbacks() -> None:
    """extend(sequence) and extend_fill() match stored dtype sum, fire on_access, and validate count."""
    observed: list[list[float]] = []

    def _on_access(view: np.ndarray) -> None:
        observed.append(view.tolist())

    arr = GrowableArray(
        initial_capacity=16, dtype=np.float64, track_sum=True, on_access=_on_access
    )
    arr.extend([])
    arr.extend([1.5, 2.5, 3.0])
    assert observed[-1] == [1.5, 2.5, 3.0]
    arr.extend((4.0, 5.0))
    assert observed[-1] == [4.0, 5.0]
    arr.extend_fill(0, 99.0)
    arr.extend_fill(3, 2.0)
    assert observed[-1] == [2.0, 2.0, 2.0]
    assert np.array_equal(arr.data, np.array([1.5, 2.5, 3.0, 4.0, 5.0, 2.0, 2.0, 2.0]))
    assert arr.sum == pytest.approx(22.0)

    # Integer dtype coercion must track the stored truncated sum, not raw Python floats.
    int_arr = GrowableArray(initial_capacity=8, dtype=np.int32, track_sum=True)
    int_arr.extend([1.9, 2.9])
    assert int_arr.data.tolist() == [1, 2]
    assert int_arr.sum == 3.0
    int_arr.extend_fill(3, 1.9)
    assert int_arr.data.tolist() == [1, 2, 1, 1, 1]
    assert int_arr.sum == 6.0

    with pytest.raises(ValueError, match="non-negative"):
        int_arr.extend_fill(-1, 5)

    # float64 / arbitrary-precision integer accumulation avoids overflow and cancellation loss.
    f16_arr = GrowableArray(initial_capacity=8, dtype=np.float16, track_sum=True)
    f16_arr.append(np.float16(1000.0))
    f16_arr[0] = np.float16(2000.0)
    assert type(f16_arr.sum) is float
    f16_arr.extend(np.array([40000.0, 40000.0], dtype=np.float64))
    f16_arr.extend_fill(2, 10000.0)
    assert type(f16_arr.sum) is float
    assert f16_arr.sum == pytest.approx(102000.0)

    i64_arr = GrowableArray(initial_capacity=8, dtype=np.int64, track_sum=True)
    i64_arr.extend([1_700_000_000_000_000_000] * 6)
    assert i64_arr.sum == pytest.approx(6 * 1.7e18)

    cancel_arr = GrowableArray(initial_capacity=4, dtype=np.int64, track_sum=True)
    cancel_arr.extend([2**53 + 1, -(2**53)])
    assert cancel_arr.sum == 1.0

    # Scalar append/__setitem__ track stored coerced values and numpy integer counts do not overflow.
    f16_roundtrip = GrowableArray(initial_capacity=4, dtype=np.float16, track_sum=True)
    f16_roundtrip.append(0.0)
    f16_roundtrip[0] = 40001.0
    f16_roundtrip[0] = 0.0
    assert f16_roundtrip.sum == 0.0
    assert f16_roundtrip.mean == 0.0

    int_scalar = GrowableArray(initial_capacity=4, dtype=np.int32, track_sum=True)
    int_scalar.append(1.9)
    assert int_scalar.sum == 1.0
    int_scalar[0] = 2.9
    assert int_scalar.sum == 2.0
    int_scalar.extend_fill(np.int8(100), 100)  # type: ignore[arg-type]
    assert int_scalar.sum == 10002.0


def test_ragged_series_extend_populates_values_and_record_indices() -> None:
    """RaggedSeries.extend writes list values and repeated indices without temp arrays."""
    series = RaggedSeries()
    series.extend(0, [10.0, 20.0])
    series.extend(2, [30.0, 40.0, 50.0])

    assert np.array_equal(series.values, np.array([10.0, 20.0, 30.0, 40.0, 50.0]))
    assert np.array_equal(
        series.record_indices, np.array([0, 0, 2, 2, 2], dtype=np.int32)
    )
    assert series.offsets[0] == 0
    assert series.offsets[2] == 2


@pytest.mark.parametrize(
    "density",
    [
        param(0.0, id="all-zero-icl"),
        param(0.05, id="sparse-positive-icl"),
        param(0.5, id="half-positive-icl"),
        param(1.0, id="all-positive-icl"),
    ],
)  # fmt: skip
def test_icl_sweeps_match_independent_oracle_including_clamping(
    density: float,
) -> None:
    """Valid ICL sweeps match an independent scalar oracle and preserve non-negative zero-closing balance."""
    rng = np.random.default_rng(123)
    n, k = 32, 12
    start_ns = rng.integers(1_000_000, 5_000_000, n).astype(np.float64)
    gen_start = start_ns + rng.integers(1_000, 50_000, n).astype(np.float64)
    icl_vals = rng.integers(200, 50_000, n * k).astype(np.float64)
    icl_vals[rng.random(n * k) >= density] = 0.0
    rec_idx = np.repeat(np.arange(n, dtype=np.int32), k)
    offsets = np.arange(n, dtype=np.int64) * k
    # Trigger end_ns clamping on half the records while keeping end_ns > gen_start.
    sum_icl = icl_vals.reshape(n, k).sum(axis=1)
    end_ns = gen_start + sum_icl + 10_000.0
    end_ns[::2] = np.maximum(
        gen_start[::2] + 10.0, gen_start[::2] + sum_icl[::2] - 50.0
    )
    in_tok = np.full(n, 32.0)
    out_tok = np.full(n, float(k + 1))

    gen_start[1] = np.nan
    out_tok[3] = np.nan
    out_tok[5] = 0.0
    out_tok[7] = 1.0

    got_t = throughput_sweep_line_icl(gen_start, out_tok, icl_vals, rec_idx, offsets)
    ref_t = _reference_throughput_icl(gen_start, out_tok, icl_vals, rec_idx)
    assert np.array_equal(got_t[0], ref_t[0])
    assert np.allclose(got_t[1], ref_t[1], rtol=1e-12, atol=1e-12)

    got_kv = tokens_in_flight_sweep_line_icl(
        start_ns, gen_start, end_ns, in_tok, out_tok, icl_vals, rec_idx, offsets
    )
    ref_kv = _reference_tokens_in_flight_icl(
        start_ns, gen_start, end_ns, in_tok, out_tok, icl_vals, rec_idx
    )
    assert np.array_equal(got_kv[0], ref_kv[0])
    assert np.allclose(got_kv[1], ref_kv[1], rtol=1e-12, atol=1e-12)
    assert np.min(got_kv[1]) >= -1e-9
    assert got_kv[1][-1] == pytest.approx(0.0, abs=1e-9)


def test_icl_sweeps_drop_negative_icl_compatibly() -> None:
    """Malformed negative ICL gaps are dropped identically to the legacy reference."""
    start_ns = np.array([1000.0, 2000.0])
    gen_start = np.array([1100.0, 2100.0])
    end_ns = np.array([1500.0, 2500.0])
    in_tok = np.array([10.0, 10.0])
    out_tok = np.array([4.0, 4.0])
    icl_vals = np.array([-5.0, 100.0, 200.0, 50.0, 50.0, 50.0])
    rec_idx = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
    offsets = np.array([0, 3], dtype=np.int64)

    got_t = throughput_sweep_line_icl(gen_start, out_tok, icl_vals, rec_idx, offsets)
    ref_t = _reference_throughput_icl(gen_start, out_tok, icl_vals, rec_idx)
    assert np.array_equal(got_t[0], ref_t[0])
    assert np.allclose(got_t[1], ref_t[1], rtol=1e-12, atol=1e-12)

    got_kv = tokens_in_flight_sweep_line_icl(
        start_ns, gen_start, end_ns, in_tok, out_tok, icl_vals, rec_idx, offsets
    )
    ref_kv = _reference_tokens_in_flight_icl(
        start_ns, gen_start, end_ns, in_tok, out_tok, icl_vals, rec_idx
    )
    assert np.array_equal(got_kv[0], ref_kv[0])
    assert np.allclose(got_kv[1], ref_kv[1], rtol=1e-12, atol=1e-12)


def test_throughput_sweep_line_icl_handles_differing_column_shapes_and_all_invalid() -> (
    None
):
    """Unsliced backing arrays of differing lengths and positive-but-invalid rows work."""
    # Differing backing array lengths (like raw ColumnStore capacity vs sliced column).
    gen_start_wide = np.full(1024, np.nan, dtype=np.float64)
    gen_start_wide[0] = 1000.0
    gen_start_wide[1] = 2000.0
    out_tok_narrow = np.array([5.0, 5.0], dtype=np.float64)
    icl_vals = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    rec_idx = np.array([0, 0, 1, 1], dtype=np.int32)
    offsets = np.array([0, 2], dtype=np.int64)

    ts, vals = throughput_sweep_line_icl(
        gen_start_wide, out_tok_narrow, icl_vals, rec_idx, offsets
    )
    assert len(ts) == 8
    assert np.all(np.isfinite(vals))

    # Positive ICL entries whose records are all invalid return empty arrays.
    ts_empty, vals_empty = throughput_sweep_line_icl(
        np.array([np.nan, np.nan]),
        np.array([5.0, 5.0]),
        icl_vals,
        rec_idx,
        offsets,
    )
    assert len(ts_empty) == 0
    assert len(vals_empty) == 0


def test_compute_sweep_curves_end_to_end_out_of_order_and_masked() -> None:
    """End-to-end compute_sweep_curves handles out-of-order session_nums and record masks."""
    store = ColumnStore(list_backend_cls=RaggedSeries)
    # Ingest session 2 before session 0.
    store.ingest(
        2,
        start_ns=2000.0,
        end_ns=2600.0,
        generation_start_ns=2100.0,
        record_metrics={
            "input_sequence_length": 16.0,
            "output_sequence_length": 4.0,
            "inter_chunk_latency": [100.0, 200.0, 150.0],
        },
    )
    store.ingest(
        0,
        start_ns=1000.0,
        end_ns=1500.0,
        generation_start_ns=1100.0,
        record_metrics={
            "input_sequence_length": 32.0,
            "output_sequence_length": 3.0,
            "inter_chunk_latency": [0.0, 200.0],
        },
    )
    # Mask out populated session 0 so only session 2 contributes chunk events.
    curves = compute_sweep_curves(store, mask=np.array([False, False, True]))
    # Session 2: gen_start=2100, ICL=[100, 200, 150] -> chunks at 2200, 2400, 2550; end=2600.
    assert np.array_equal(
        curves.throughput_ts,
        np.array([2100.0, 2200.0, 2200.0, 2400.0, 2400.0, 2550.0]),
    )
    assert np.array_equal(
        curves.tokens_in_flight_ts,
        np.array([2000.0, 2100.0, 2200.0, 2400.0, 2550.0, 2600.0]),
    )
    assert np.allclose(
        curves.tokens_in_flight,
        np.array([16.0, 17.0, 18.0, 19.0, 20.0, 0.0]),
    )
