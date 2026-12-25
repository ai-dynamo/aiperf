# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KV cache (tokens-in-flight) sweep-line algorithms, including ICL-aware variants."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from aiperf.analysis.sweepline import (
    FloatArray,
    Int32Array,
    Int64Array,
    _sweep_line_cumsum,
)


def _kv_cache_events(
    start_ns: FloatArray,
    generation_start_ns: FloatArray,
    end_ns: FloatArray,
    input_tokens: FloatArray,
    *,
    output_tokens: FloatArray,
) -> tuple[list[FloatArray], list[FloatArray]]:
    """Collect (timestamp, token-delta) events for input + output tokens in KV cache."""
    has_start = ~np.isnan(start_ns) & ~np.isnan(input_tokens)
    gen_dur = end_ns - generation_start_ns
    has_gen = ~np.isnan(generation_start_ns) & ~np.isnan(output_tokens) & (gen_dur > 0)
    has_end = ~np.isnan(end_ns)

    parts_ts: list[FloatArray] = []
    parts_delta: list[FloatArray] = []

    # Event 1: +input_tokens at start_ns (prefill begins)
    pf_valid = (
        has_start & ~np.isnan(generation_start_ns) & (generation_start_ns > start_ns)
    )
    if pf_valid.any():
        parts_ts.append(start_ns[pf_valid])
        parts_delta.append(input_tokens[pf_valid])

    # Event 2: +output_tokens at generation_start_ns
    if has_gen.any():
        parts_ts.append(generation_start_ns[has_gen])
        parts_delta.append(output_tokens[has_gen])

    # Event 3: free tokens at end_ns
    end_with_input = pf_valid & has_end
    end_with_gen = has_gen & has_end
    both = end_with_input & end_with_gen
    input_only = end_with_input & ~end_with_gen
    gen_only = end_with_gen & ~end_with_input

    if both.any():
        parts_ts.append(end_ns[both])
        parts_delta.append(-(input_tokens[both] + output_tokens[both]))
    if input_only.any():
        parts_ts.append(end_ns[input_only])
        parts_delta.append(-input_tokens[input_only])
    if gen_only.any():
        parts_ts.append(end_ns[gen_only])
        parts_delta.append(-output_tokens[gen_only])

    return parts_ts, parts_delta


def tokens_in_flight_sweep_line(
    start_ns: FloatArray,
    generation_start_ns: FloatArray,
    end_ns: FloatArray,
    input_tokens: FloatArray,
    *,
    output_tokens: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Compute instantaneous KV cache token load at every event boundary.

    Models the total tokens held in server memory (KV cache) per request:
    - During prefill [start_ns, generation_start_ns): input_tokens
    - During generation [generation_start_ns, end_ns): input_tokens + output_tokens

    Input tokens stay in the KV cache throughout the request lifetime, and
    output tokens accumulate on top during generation. This reveals GPU
    memory pressure — two concurrent 4K-token requests look identical to two
    128-token requests in concurrency but wildly different here.
    """
    parts_ts, parts_delta = _kv_cache_events(
        start_ns,
        generation_start_ns,
        end_ns,
        input_tokens,
        output_tokens=output_tokens,
    )
    if len(parts_ts) == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    return _sweep_line_cumsum(np.concatenate(parts_ts), np.concatenate(parts_delta))


def tokens_in_flight_sweep_line_icl(
    start_ns: FloatArray,
    generation_start_ns: FloatArray,
    end_ns: FloatArray,
    input_tokens: FloatArray,
    output_tokens: FloatArray,
    icl_values: FloatArray,
    icl_record_indices: Int32Array,
    icl_offsets: Int64Array,
) -> tuple[FloatArray, FloatArray]:
    """ICL-aware tokens in flight: output tokens ramp up at chunk boundaries.

    Instead of adding all output_tokens at generation_start_ns, this function
    adds tokens_per_chunk at each SSE chunk boundary during generation,
    modeling the gradual KV cache growth as tokens are generated.
    """
    if len(icl_values) == 0:
        return tokens_in_flight_sweep_line(
            start_ns,
            generation_start_ns,
            end_ns,
            input_tokens,
            output_tokens=output_tokens,
        )

    chunk_ts, chunk_delta, has_icl = _icl_chunk_events(
        generation_start_ns=generation_start_ns,
        end_ns=end_ns,
        output_tokens=output_tokens,
        icl_values=icl_values,
        icl_record_indices=icl_record_indices,
        icl_offsets=icl_offsets,
    )

    parts_ts: list[FloatArray] = []
    parts_delta: list[FloatArray] = []

    # TTFT chunk events: +1 token at gen_start_ns for each record with ICL data
    # and at least 1 output token. The first chunk arrives at the TTFT instant
    # and is not represented in the ICL series (ICL[0] is the gap between
    # chunks 1 and 2, not between gen_start and chunk 1).
    ttft_valid = (
        ~np.isnan(generation_start_ns)
        & has_icl
        & ~np.isnan(output_tokens)
        & (output_tokens >= 1)
    )
    if ttft_valid.any():
        parts_ts.append(generation_start_ns[ttft_valid])
        parts_delta.append(np.ones(int(ttft_valid.sum()), dtype=np.float64))

    if chunk_ts is not None:
        parts_ts.append(chunk_ts)
        parts_delta.append(chunk_delta)

    has_start = ~np.isnan(start_ns) & ~np.isnan(input_tokens)
    pf_valid = (
        has_start & ~np.isnan(generation_start_ns) & (generation_start_ns > start_ns)
    )
    if pf_valid.any():
        parts_ts.append(start_ns[pf_valid])
        parts_delta.append(input_tokens[pf_valid])

    has_end = ~np.isnan(end_ns)
    end_with_input_and_icl = pf_valid & has_end & has_icl
    end_with_input_only = pf_valid & has_end & ~has_icl
    end_with_icl_only = ~pf_valid & has_end & has_icl

    if end_with_input_and_icl.any():
        parts_ts.append(end_ns[end_with_input_and_icl])
        parts_delta.append(
            -(
                input_tokens[end_with_input_and_icl]
                + output_tokens[end_with_input_and_icl]
            )
        )
    if end_with_input_only.any():
        parts_ts.append(end_ns[end_with_input_only])
        parts_delta.append(-input_tokens[end_with_input_only])
    if end_with_icl_only.any():
        parts_ts.append(end_ns[end_with_icl_only])
        parts_delta.append(-output_tokens[end_with_icl_only])

    if len(parts_ts) == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    ts = np.concatenate(parts_ts)
    delta = np.concatenate(parts_delta)
    del parts_ts, parts_delta, chunk_ts, chunk_delta
    return _sweep_line_cumsum(ts, delta)


def _icl_chunk_events(
    *,
    generation_start_ns: FloatArray,
    end_ns: FloatArray,
    output_tokens: FloatArray,
    icl_values: FloatArray,
    icl_record_indices: Int32Array,
    icl_offsets: Int64Array,
) -> tuple[FloatArray | None, FloatArray, NDArray[np.bool_]]:
    """Build per-chunk +tokens delta events; also return a per-record mask of
    records that emitted at least one valid chunk event.

    ICL gives K = icl_count timestamps for K+1 actual chunks (the first chunk
    arrives at gen_start_ns; ICL[k] is the gap between chunk k+1 and k+2).
    The TTFT chunk delivers exactly 1 token at gen_start_ns and is emitted
    by the caller; this function distributes the remaining (osl - 1) tokens
    across the K ICL events. Total per record = osl.
    """
    rec_idx = icl_record_indices

    # Valid chunks: non-NaN gen_start, non-NaN non-negative ICL, non-NaN osl >= 1.
    # Zero ICL is allowed (back-to-back chunks in one packet); negative ICL is dropped.
    gen_start = generation_start_ns[rec_idx]
    per_req_tokens = output_tokens[rec_idx]
    chunk_valid = (
        ~np.isnan(gen_start)
        & (icl_values >= 0)
        & ~np.isnan(per_req_tokens)
        & (per_req_tokens >= 1)
    )
    del gen_start, per_req_tokens

    # has_icl must mirror chunk_valid at record level so end-of-request
    # subtractions never fire for records whose chunks were all filtered out.
    valid_rec = rec_idx[chunk_valid]
    has_icl = np.bincount(valid_rec, minlength=len(output_tokens)) > 0

    if not chunk_valid.any():
        return None, np.zeros(0, dtype=np.float64), has_icl

    # Compute grouped cumsum and per-record chunk token share using O(N) base/rate
    # tables and materializing interval_end only for valid chunks.
    icl_counts = np.bincount(rec_idx, minlength=len(output_tokens)).astype(np.float64)
    active = np.flatnonzero(icl_counts)
    global_cs = np.cumsum(icl_values)
    base = np.zeros(len(output_tokens), dtype=np.float64)
    active_offsets = icl_offsets[active]
    base[active] = np.where(active_offsets > 0, global_cs[active_offsets - 1], 0.0)
    valid_end = generation_start_ns[valid_rec] + (
        global_cs[chunk_valid] - base[valid_rec]
    )
    del global_cs, base, active_offsets, chunk_valid

    per_rec_tpc = np.zeros(len(output_tokens), dtype=np.float64)
    per_rec_tpc[active] = (output_tokens[active] - 1.0) / icl_counts[active]
    valid_tpc = per_rec_tpc[valid_rec]
    del icl_counts, active, per_rec_tpc

    # Clamp chunk arrival to strictly before the record's end_ns (only on valid
    # chunks). Recorder jitter can place some chunks past end_ns; lexsort (ends
    # before starts) would then subtract (isl+osl) before adding the chunk.
    # Use np.nextafter rather than subtracting a constant: at ns-epoch timestamps
    # (~1.7e18), float64 precision is ~256 ns so subtracting 1 rounds back.
    valid_rec_end = end_ns[valid_rec]
    del valid_rec
    needs_clamp = ~np.isnan(valid_rec_end) & (valid_end >= valid_rec_end)
    if needs_clamp.any():
        valid_end = np.where(
            needs_clamp,
            np.nextafter(valid_rec_end, -np.inf),
            valid_end,
        )
    del valid_rec_end, needs_clamp
    return valid_end, valid_tpc, has_icl


def throughput_sweep_line_icl(
    generation_start_ns: FloatArray,
    output_tokens: FloatArray,
    icl_values: FloatArray,
    icl_record_indices: Int32Array,
    icl_offsets: Int64Array,
) -> tuple[FloatArray, FloatArray]:
    """Compute ICL-aware instantaneous throughput at every chunk boundary.

    Uses per-request rescaled rates: each ICL interval carries
    ``(output_tokens - 1) / n_nonzero_icl_intervals`` tokens instead of 1.
    Filters zero-duration and invalid intervals before allocating interval
    start/rate arrays to minimize peak memory on large streaming runs.

    Args:
        generation_start_ns: Per-record first-token wall-clock (indexed by session_num).
        output_tokens: Per-record output token count (indexed by session_num).
        icl_values: Flat array of all ICL durations (M values).
        icl_record_indices: Session_num per ICL value (M values).
        icl_offsets: Per-session_num start offset into icl_values.

    Returns:
        Tuple of (sorted_timestamps, throughput_values) in tokens/ns.
    """
    if len(icl_values) == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    # Filter positive ICL entries and valid records before allocating full-M
    # start/rate arrays. Zero-ICL entries (back-to-back chunks at the same
    # instant) cannot carry a finite rate and are excluded from both events and
    # the per-request divisor.
    nz = icl_values > 0
    if not np.any(nz):
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    row = icl_record_indices[nz]
    # Index each column independently by row so unsliced backing arrays of
    # differing lengths (e.g. raw ColumnStore arrays) continue to work.
    gen_row = generation_start_ns[row]
    tok_row = output_tokens[row]
    valid_nz = ~np.isnan(gen_row) & ~np.isnan(tok_row) & (tok_row >= 1)
    del tok_row
    if not np.any(valid_nz):
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    if not np.all(valid_nz):
        nz[nz] = valid_nz
        row = row[valid_nz]
        gen_row = gen_row[valid_nz]
    del valid_nz

    counts = np.bincount(row, minlength=len(output_tokens)).astype(np.float64)
    active = np.flatnonzero(counts)

    cs = np.cumsum(icl_values)
    base = np.zeros(len(output_tokens), dtype=np.float64)
    active_offsets = icl_offsets[active]
    base[active] = np.where(active_offsets > 0, cs[active_offsets - 1], 0.0)
    end = gen_row + (cs[nz] - base[row])
    del cs, base, active_offsets, gen_row

    # Subtract 1 from osl: the TTFT chunk delivers 1 token instantaneously at
    # gen_start_ns; remaining (osl - 1) tokens integrate across the K nonzero gaps.
    tokens_per_msg = np.zeros(len(output_tokens), dtype=np.float64)
    tokens_per_msg[active] = (output_tokens[active] - 1.0) / counts[active]
    del counts, active

    duration = icl_values[nz]
    del nz
    rates = tokens_per_msg[row] / duration
    del tokens_per_msg, row

    timestamps = np.concatenate((end - duration, end))
    del duration, end
    deltas = np.concatenate((rates, -rates))
    del rates

    return _sweep_line_cumsum(timestamps, deltas)
