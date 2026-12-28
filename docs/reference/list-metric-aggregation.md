---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: List-Metric Aggregation
---

# List-Metric Aggregation

Each streaming request with at least two content responses contributes a list of `inter_chunk_latency` (ICL) values. Each value is the gap between consecutive content responses, including zero when two timestamps coincide. The run summary pools the gaps across requests, so a request with more gaps contributes more samples.

By default, `AIPERF_METRICS_LIST_BACKEND=ragged` stores every gap and its record index. This allows exact percentiles, ICL statistics for individual timeslices, and throughput and tokens-in-flight curves that use chunk timing. At one million requests with 5,000 gaps each, the `float64` values alone take about 37 GiB, before record indices and offsets.

To bound the memory used for ICL aggregation, install `aiperf[tdigest]` and set `AIPERF_METRICS_LIST_BACKEND=tdigest`. The sketch estimates percentiles for unfiltered summaries only. It cannot replay individual requests, so throughput and tokens-in-flight curves use request-level timestamps.

## What stays exact, what becomes approximate

With `tdigest`, only the percentiles come from the sketch. AIPerf computes the other statistics directly from the samples.

| Stat | Source | Accuracy |
|---|---|---|
| `count` | running `int` | bit-exact |
| `sum` | running `float64` | subject to floating-point rounding |
| `min`, `max` | running scalars | bit-exact |
| `avg` | `sum / count` | subject to floating-point rounding |
| `std` | `sqrt(max(0, M2 / count))` | population standard deviation, subject to floating-point rounding |
| `p1` … `p99` | t-digest sketch | approximate |

`M2` is the sum of squared deviations from the mean. AIPerf combines these sums across batches using Welford's algorithm. This avoids subtracting two nearly equal numbers when the gaps have a large mean and small variance.

## Empirical accuracy

Backed by [`crick.TDigest`](https://github.com/dask/crick) (Cython/C). Measured against a numpy reference across five trials at three workload sizes, fresh RNG seed per trial, lognormal `mean=ln(5), sigma=0.4` clipped to [0.5, 50] ms (representative ICL distribution at moderate ITL):

| Sample count | Largest relative error across percentiles | Throughput |
|---:|---:|---:|
| 200 K | 0.068 % | ~9.6 M updates/s |
| 5 M | 0.021 % | ~12.0 M updates/s |
| 50 M | **0.012 %** | ~12.0 M updates/s |

At the default compression, the largest relative error across all three sample sizes was **0.068%** (200 K samples). The **0.012%** figure applies to the 50 M sample trials.

The compression parameter is exposed as `AIPERF_METRICS_TDIGEST_COMPRESSION` (default 500) for benchmarks that want even tighter percentiles at the cost of a slightly larger sketch.

## Per-record values are unchanged

With either backend, the per-record export (`profile_export.jsonl`) keeps each request's ICL list in display units. Tools such as `aiperf plot` can use those values to compute per-request statistics.

## What this means for benchmark output

The final profiling summaries (`profile_export_aiperf.json` and `profile_export_aiperf.csv`) use a phase filter. With `ragged`, AIPerf computes ICL statistics from the selected gaps. With `tdigest`, it omits ICL from these files and all other phase or time-window summaries, including timeslices. This applies even when the filter selects every record.

In unfiltered summaries, `sum`, `avg`, and `std` can differ slightly between backends because the order of floating-point operations differs.

The list backend setting does not change how AIPerf aggregates scalar metrics.

## Where it lives

- Default storage: [`RaggedSeries`](https://github.com/ai-dynamo/aiperf/blob/main/src/aiperf/metrics/ragged_series.py).
- Optional sketch: [`TDigestListMetricAggregator`](https://github.com/ai-dynamo/aiperf/blob/main/src/aiperf/metrics/list_metric_aggregation.py).
- Backend selection: [`_resolve_list_backend_class()`](https://github.com/ai-dynamo/aiperf/blob/main/src/aiperf/metrics/column_store.py) when `ColumnStore` is constructed.
- Compression knob: `Environment.METRICS.TDIGEST_COMPRESSION` (env: `AIPERF_METRICS_TDIGEST_COMPRESSION`, default 500).
- Dependency: [`crick~=0.0.8`](https://pypi.org/project/crick/) (Cython/C-backed t-digest, BSD-3, dask-org maintained). Optional, not installed by default: `pip install "aiperf[tdigest]"`. See the [README](https://github.com/ai-dynamo/aiperf/blob/main/README.md) for the aarch64 toolchain note.
