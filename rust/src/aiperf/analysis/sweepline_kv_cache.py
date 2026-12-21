# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KV cache (tokens-in-flight) sweep-line algorithms for the swim-lane viewer."""

from __future__ import annotations

import numpy as np

from aiperf.analysis.sweepline import (
    FloatArray,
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
