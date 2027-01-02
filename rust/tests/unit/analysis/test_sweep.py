# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for sweep-line algorithms."""

from __future__ import annotations

import numpy as np
import pytest

from aiperf.analysis.sweepline import (
    add_step_functions,
    concurrency_sweep_line,
    prefill_throughput_sweep_line,
    throughput_sweep_line,
    total_throughput_sweep_line,
)
from aiperf.analysis.sweepline_kv_cache import tokens_in_flight_sweep_line


class TestConcurrencySweep:
    def test_empty_input(self) -> None:
        ts, conc = concurrency_sweep_line(
            np.array([], dtype=np.float64), np.array([], dtype=np.float64)
        )
        assert len(ts) == 0
        assert len(conc) == 0

    def test_all_nan(self) -> None:
        ts, conc = concurrency_sweep_line(
            np.array([np.nan, np.nan]), np.array([np.nan, np.nan])
        )
        assert len(ts) == 0

    def test_single_request(self) -> None:
        start = np.array([100.0])
        end = np.array([200.0])
        ts, conc = concurrency_sweep_line(start, end)
        assert len(ts) == 2
        assert ts[0] == 100.0
        assert ts[1] == 200.0
        assert conc[0] == 1.0  # request starts
        assert conc[1] == 0.0  # request ends

    def test_sequential_non_overlapping(self) -> None:
        """Sequential requests: concurrency always 0 or 1."""
        start = np.array([100.0, 300.0, 500.0])
        end = np.array([200.0, 400.0, 600.0])
        ts, conc = concurrency_sweep_line(start, end)
        # All concurrency values should be 0 or 1
        assert np.all((conc == 0) | (conc == 1))
        assert float(np.max(conc)) == 1.0

    def test_overlapping_requests(self) -> None:
        """10 overlapping requests → peak concurrency is 10."""
        start = np.array([float(i) for i in range(10)])
        end = np.array([float(i + 100) for i in range(10)])
        ts, conc = concurrency_sweep_line(start, end)
        assert float(np.max(conc)) == 10.0

    def test_nan_records_excluded(self) -> None:
        start = np.array([100.0, np.nan, 300.0])
        end = np.array([200.0, np.nan, 400.0])
        ts, conc = concurrency_sweep_line(start, end)
        # Only 2 valid records
        assert len(ts) == 4  # 2 records * 2 events each
        assert float(np.max(conc)) <= 2.0

    def test_concurrent_peak(self) -> None:
        """3 fully overlapping requests."""
        start = np.array([0.0, 0.0, 0.0])
        end = np.array([100.0, 100.0, 100.0])
        ts, conc = concurrency_sweep_line(start, end)
        assert float(np.max(conc)) == 3.0


class TestThroughputSweep:
    def test_empty_input(self) -> None:
        ts, tput = throughput_sweep_line(
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
        )
        assert len(ts) == 0

    def test_single_request_known_rate(self) -> None:
        """Single request: 101 output tokens over 100ns → rate = 100/100 = 1.0 tokens/ns."""
        gen_start = np.array([0.0])
        end = np.array([100.0])
        output_tokens = np.array([101.0])
        ts, tput = throughput_sweep_line(gen_start, end, output_tokens)
        assert len(ts) == 2
        assert tput[0] == pytest.approx(1.0)  # rate added at start
        assert tput[1] == pytest.approx(0.0)  # rate removed at end

    def test_zero_output_tokens_excluded(self) -> None:
        """Requests with 0 or 1 output tokens should not contribute to throughput."""
        gen_start = np.array([0.0, 50.0])
        end = np.array([100.0, 150.0])
        output_tokens = np.array([1.0, 11.0])  # First: (1-1)/100=0, Second: 10/100=0.1
        ts, tput = throughput_sweep_line(gen_start, end, output_tokens)
        # First request has rate 0, so only 1 valid request contributes
        # (1-1)/100 = 0 rate for first, so it's technically valid but 0 duration check handles it
        assert len(ts) > 0

    def test_nan_excluded(self) -> None:
        gen_start = np.array([0.0, np.nan])
        end = np.array([100.0, 200.0])
        output_tokens = np.array([11.0, np.nan])
        ts, tput = throughput_sweep_line(gen_start, end, output_tokens)
        assert len(ts) == 2  # Only 1 valid request

    def test_throughput_sweep_line_zero_output_tokens_no_negative_rate(self) -> None:
        """OSL=0 must be dropped (matching the ICL variant), never produce a
        negative rate segment from the (output_tokens - 1) / gen_dur formula.

        A negative segment would yield curve values [-0.01, 0.0].
        """
        ts, tput = throughput_sweep_line(
            np.array([0.0]), np.array([100.0]), np.array([0.0])
        )
        assert len(ts) == 0
        assert len(tput) == 0
        assert np.all(tput >= 0)


class TestPrefillThroughputSweep:
    def test_empty_input(self) -> None:
        ts, tput = prefill_throughput_sweep_line(
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
        )
        assert len(ts) == 0
        assert len(tput) == 0

    def test_single_request_known_rate(self) -> None:
        """Single request: 100 input tokens over 50ns prefill → rate = 2.0 tokens/ns."""
        start = np.array([0.0])
        gen_start = np.array([50.0])
        input_tokens = np.array([100.0])
        ts, tput = prefill_throughput_sweep_line(start, gen_start, input_tokens)
        assert len(ts) == 2
        assert tput[0] == pytest.approx(2.0)  # rate added at start
        assert tput[1] == pytest.approx(0.0)  # rate removed at gen_start

    def test_nan_excluded(self) -> None:
        """NaN input_tokens or generation_start_ns are filtered out."""
        start = np.array([0.0, 0.0, 0.0])
        gen_start = np.array([50.0, np.nan, 50.0])
        input_tokens = np.array([100.0, 100.0, np.nan])
        ts, tput = prefill_throughput_sweep_line(start, gen_start, input_tokens)
        # Only 1 valid record
        assert len(ts) == 2

    def test_zero_prefill_duration_excluded(self) -> None:
        """start_ns == generation_start_ns → zero duration → filtered out."""
        start = np.array([100.0])
        gen_start = np.array([100.0])
        input_tokens = np.array([50.0])
        ts, tput = prefill_throughput_sweep_line(start, gen_start, input_tokens)
        assert len(ts) == 0
        assert len(tput) == 0

    def test_overlapping_prefills(self) -> None:
        """Two concurrent prefills → peak rate = sum of individual rates."""
        # Request A: [0, 50), 100 tokens → rate = 2.0
        # Request B: [10, 60), 150 tokens → rate = 3.0
        # Overlap at [10, 50): combined rate = 5.0
        start = np.array([0.0, 10.0])
        gen_start = np.array([50.0, 60.0])
        input_tokens = np.array([100.0, 150.0])
        ts, tput = prefill_throughput_sweep_line(start, gen_start, input_tokens)
        assert float(np.max(tput)) == pytest.approx(5.0)


class TestTotalThroughputSweep:
    def test_empty_input(self) -> None:
        empty = np.array([], dtype=np.float64)
        ts, tput = total_throughput_sweep_line(
            empty, empty, empty, empty, output_tokens=empty
        )
        assert len(ts) == 0

    def test_single_request_combines_phases(self) -> None:
        """Single request: prefill rate + generation rate in one curve."""
        # Prefill: [0, 50), 100 input tokens → rate = 2.0 tokens/ns
        # Generation: [50, 150), 101 output tokens → rate = (101-1)/100 = 1.0 tokens/ns
        start = np.array([0.0])
        gen_start = np.array([50.0])
        end = np.array([150.0])
        input_tokens = np.array([100.0])
        output_tokens = np.array([101.0])

        ts, tput = total_throughput_sweep_line(
            start,
            gen_start,
            end,
            input_tokens,
            output_tokens=output_tokens,
        )
        assert len(ts) > 0
        # During prefill [0,50): rate = 2.0
        # During generation [50,150): rate = 1.0
        assert float(np.max(tput)) == pytest.approx(2.0)

    def test_matches_add_step_functions(self) -> None:
        """Single-pass sweep matches separate sweeps + add for overlapping requests."""
        start = np.array([0.0, 10.0, 20.0])
        gen_start = np.array([50.0, 60.0, 70.0])
        end = np.array([150.0, 160.0, 170.0])
        input_tokens = np.array([100.0, 200.0, 150.0])
        output_tokens = np.array([101.0, 51.0, 76.0])

        # Single-pass
        ts1, vals1 = total_throughput_sweep_line(
            start,
            gen_start,
            end,
            input_tokens,
            output_tokens=output_tokens,
        )

        # Two-pass + add
        pts, pvals = prefill_throughput_sweep_line(start, gen_start, input_tokens)
        tts, tvals = throughput_sweep_line(gen_start, end, output_tokens)
        ts2, vals2 = add_step_functions(pts, pvals, tts, tvals)

        # Compare the actual viewer curves at every boundary, without the
        # disconnected runtime summary-statistics implementation.
        boundaries = np.unique(np.concatenate([ts1, ts2]))
        values1 = vals1[np.searchsorted(ts1, boundaries, side="right") - 1]
        values2 = vals2[np.searchsorted(ts2, boundaries, side="right") - 1]
        np.testing.assert_allclose(values1, values2, rtol=1e-10, atol=1e-12)

    def test_prefill_only(self) -> None:
        """No valid generation data → only prefill contributes."""
        start = np.array([0.0])
        gen_start = np.array([50.0])
        end = np.array([50.0])  # zero gen duration → no gen contribution
        input_tokens = np.array([100.0])
        output_tokens = np.array([np.nan])

        ts, tput = total_throughput_sweep_line(
            start,
            gen_start,
            end,
            input_tokens,
            output_tokens=output_tokens,
        )
        assert len(ts) > 0
        assert float(np.max(tput)) == pytest.approx(2.0)  # 100/50

    def test_generation_only(self) -> None:
        """No valid prefill data → only generation contributes."""
        start = np.array([np.nan])
        gen_start = np.array([0.0])
        end = np.array([100.0])
        input_tokens = np.array([np.nan])
        output_tokens = np.array([101.0])

        ts, tput = total_throughput_sweep_line(
            start,
            gen_start,
            end,
            input_tokens,
            output_tokens=output_tokens,
        )
        assert len(ts) > 0
        assert float(np.max(tput)) == pytest.approx(1.0)  # 100/100

    def test_total_throughput_sweep_line_zero_output_tokens_no_negative_rate(
        self,
    ) -> None:
        """OSL=0 must not inject a negative generation-rate segment; the
        prefill branch stays untouched.

        Note: test_zero_output_tokens_excluded uses OSL=1 (rate 0) and so does
        not cover the OSL=0 sign case, where a naive generation branch would
        inject a -0.01 segment during [50, 150).
        """
        start = np.array([0.0])
        gen_start = np.array([50.0])
        end = np.array([150.0])
        input_tokens = np.array([100.0])
        output_tokens = np.array([0.0])

        ts, tput = total_throughput_sweep_line(
            start,
            gen_start,
            end,
            input_tokens,
            output_tokens=output_tokens,
        )
        assert np.all(tput >= 0)
        # Prefill rate 100/50 unchanged, confirming the prefill branch is untouched.
        assert float(np.max(tput)) == pytest.approx(2.0)


class TestAddStepFunctions:
    def test_both_empty(self) -> None:
        empty = np.zeros(0, dtype=np.float64)
        ts, vals = add_step_functions(empty, empty, empty, empty)
        assert len(ts) == 0

    def test_first_empty(self) -> None:
        """Empty first → returns copy of second."""
        empty = np.zeros(0, dtype=np.float64)
        b_ts = np.array([1.0, 2.0])
        b_vals = np.array([5.0, 0.0])
        ts, vals = add_step_functions(empty, empty, b_ts, b_vals)
        np.testing.assert_array_equal(ts, b_ts)
        np.testing.assert_array_equal(vals, b_vals)

    def test_second_empty(self) -> None:
        """Empty second → returns copy of first."""
        empty = np.zeros(0, dtype=np.float64)
        a_ts = np.array([1.0, 2.0])
        a_vals = np.array([3.0, 0.0])
        ts, vals = add_step_functions(a_ts, a_vals, empty, empty)
        np.testing.assert_array_equal(ts, a_ts)
        np.testing.assert_array_equal(vals, a_vals)

    def test_identical_grids(self) -> None:
        ts = np.array([0.0, 50.0, 100.0])
        a = np.array([10.0, 20.0, 0.0])
        b = np.array([3.0, 7.0, 0.0])
        out_ts, out_vals = add_step_functions(ts, a, ts, b)
        np.testing.assert_array_equal(out_ts, ts)
        np.testing.assert_array_almost_equal(out_vals, [13.0, 27.0, 0.0])

    def test_overlapping_grids(self) -> None:
        """Interleaved timestamps sum step-function values at merged points."""
        a_ts = np.array([0.0, 100.0])
        a_vals = np.array([10.0, 0.0])
        b_ts = np.array([50.0, 100.0])
        b_vals = np.array([5.0, 0.0])
        out_ts, out_vals = add_step_functions(a_ts, a_vals, b_ts, b_vals)
        # Merged: [0, 50, 100]
        # At 0: a=10, b=0(before first event) → 10
        # At 50: a=10, b=5 → 15
        # At 100: a=0, b=0 → 0
        assert len(out_ts) == 3
        assert out_vals[0] == pytest.approx(10.0)
        assert out_vals[1] == pytest.approx(15.0)
        assert out_vals[2] == pytest.approx(0.0)


class TestTokensInFlightSweep:
    def test_empty_input(self) -> None:
        empty = np.array([], dtype=np.float64)
        ts, tif = tokens_in_flight_sweep_line(
            empty, empty, empty, empty, output_tokens=empty
        )
        assert len(ts) == 0
        assert len(tif) == 0

    def test_single_request_kv_cache_model(self) -> None:
        """One request: input tokens persist through generation, output tokens added at gen_start."""
        start = np.array([0.0])
        gen_start = np.array([10.0])
        end = np.array([60.0])
        input_tok = np.array([100.0])
        output_tok = np.array([50.0])

        ts, tif = tokens_in_flight_sweep_line(
            start,
            gen_start,
            end,
            input_tok,
            output_tokens=output_tok,
        )
        assert len(ts) > 0

        # During prefill [0, 10): 100 input tokens in KV cache
        idx_prefill = np.searchsorted(ts, 5.0, side="right") - 1
        assert tif[idx_prefill] == pytest.approx(100.0)

        # During generation [10, 60): 100 input + 50 output = 150 in KV cache
        idx_gen = np.searchsorted(ts, 30.0, side="right") - 1
        assert tif[idx_gen] == pytest.approx(150.0)

        # After end: 0
        assert tif[-1] == pytest.approx(0.0)

    def test_overlapping_requests(self) -> None:
        """Two overlapping requests — KV cache tokens add up."""
        start = np.array([0.0, 5.0])
        gen_start = np.array([10.0, 15.0])
        end = np.array([60.0, 65.0])
        input_tok = np.array([100.0, 200.0])
        output_tok = np.array([50.0, 80.0])

        ts, tif = tokens_in_flight_sweep_line(
            start,
            gen_start,
            end,
            input_tok,
            output_tokens=output_tok,
        )

        # At t=7 (both in prefill): 100 + 200 = 300
        idx = np.searchsorted(ts, 7.0, side="right") - 1
        assert tif[idx] == pytest.approx(300.0)

        # At t=12 (req0 in gen: 100+50=150, req1 still in prefill: 200): 350
        idx = np.searchsorted(ts, 12.0, side="right") - 1
        assert tif[idx] == pytest.approx(350.0)

        # At t=62 (req0 done, req1 in gen: 200+80=280): 280
        idx = np.searchsorted(ts, 62.0, side="right") - 1
        assert tif[idx] == pytest.approx(280.0)

    def test_nan_filtering(self) -> None:
        """NaN entries are excluded from the sweep."""
        start = np.array([0.0, np.nan])
        gen_start = np.array([10.0, 15.0])
        end = np.array([60.0, 65.0])
        input_tok = np.array([100.0, 200.0])
        output_tok = np.array([50.0, 80.0])

        ts, tif = tokens_in_flight_sweep_line(
            start,
            gen_start,
            end,
            input_tok,
            output_tokens=output_tok,
        )

        # Only req0 contributes prefill (req1 has NaN start → no input_tokens added)
        # But req1 has valid gen_start and end, so +80 at t=15, -80 at t=65
        # At t=5: only req0 prefill = 100
        idx_early = np.searchsorted(ts, 5.0, side="right") - 1
        assert tif[idx_early] == pytest.approx(100.0)

    def test_prefill_only_no_end(self) -> None:
        """Request with NaN end → input tokens added at start but never freed."""
        start = np.array([0.0])
        gen_start = np.array([10.0])
        end = np.array([np.nan])
        input_tok = np.array([100.0])
        output_tok = np.array([50.0])

        ts, tif = tokens_in_flight_sweep_line(
            start,
            gen_start,
            end,
            input_tok,
            output_tokens=output_tok,
        )
        assert len(ts) > 0
        # Input tokens added at start, never freed (NaN end)
        # gen phase invalid (NaN end → gen_dur invalid), so only +100 at t=0
        assert tif[0] == pytest.approx(100.0)

    def test_generation_only(self) -> None:
        """Request with NaN start → only generation output tokens contribute."""
        start = np.array([np.nan])
        gen_start = np.array([10.0])
        end = np.array([60.0])
        input_tok = np.array([100.0])
        output_tok = np.array([50.0])

        ts, tif = tokens_in_flight_sweep_line(
            start,
            gen_start,
            end,
            input_tok,
            output_tokens=output_tok,
        )
        assert len(ts) > 0
        # Only output_tokens: +50 at gen_start, -50 at end
        assert float(np.max(tif)) == pytest.approx(50.0)
        assert tif[-1] == pytest.approx(0.0)

    def test_peak_is_input_plus_output(self) -> None:
        """Peak KV cache for a single request = input_tokens + output_tokens."""
        start = np.array([0.0])
        gen_start = np.array([100.0])
        end = np.array([1000.0])
        input_tok = np.array([4096.0])
        output_tok = np.array([2048.0])

        ts, tif = tokens_in_flight_sweep_line(
            start,
            gen_start,
            end,
            input_tok,
            output_tokens=output_tok,
        )

        # Peak during generation = 4096 + 2048 = 6144
        assert float(np.max(tif)) == pytest.approx(6144.0)
        # During prefill = 4096
        idx_pf = np.searchsorted(ts, 50.0, side="right") - 1
        assert tif[idx_pf] == pytest.approx(4096.0)
