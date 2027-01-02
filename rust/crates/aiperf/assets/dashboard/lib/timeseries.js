// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Display helpers over the projection's bounded event-time series.
 *
 * The server owns the series: it buckets by event time, keeps the latest
 * observation in each bucket, marks truncation, and never interpolates or
 * averages percentiles. The browser adds no samples of its own — sampling on
 * receipt would make the chart a function of page-load time rather than of
 * when the benchmark actually observed the value — so this module only turns
 * projected buckets into chart coordinates.
 *
 * Bucket timestamps arrive as decimal-string nanoseconds. Differences are
 * taken in `BigInt` so the offset is exact, and only the resulting bounded
 * offset (seconds since the first bucket) becomes a JavaScript number.
 */

import { isDecimalString } from './api.js';

/** Parse a decimal-string nanosecond timestamp, or null when it is not one. */
export function parseNs(value) {
  if (!isDecimalString(value)) return null;
  try {
    return BigInt(value);
  } catch {
    return null;
  }
}

/** Seconds from `fromNs` to `toNs`, or null when either is unusable. */
export function secondsBetween(fromNs, toNs) {
  const from = parseNs(fromNs);
  const to = parseNs(toNs);
  if (from === null || to === null) return null;
  return Number(to - from) / 1e9;
}

/** The earliest bucket timestamp across `tags`, as a decimal string, or null. */
export function seriesT0Ns(seriesMap, tags) {
  let earliest = null;
  for (const tag of tags) {
    for (const point of seriesMap?.[tag]?.points ?? []) {
      const value = parseNs(point?.t_ns);
      if (value === null) continue;
      if (earliest === null || value < earliest) earliest = value;
    }
  }
  return earliest === null ? null : earliest.toString();
}

/**
 * Project one metric's series into `[{ t, v }]` chart points, `t` in seconds
 * since `t0Ns`. Returns the points for the first stat key that yields any, so
 * a metric that reports only `avg` still charts.
 *
 * A bucket's value is the latest observation in that bucket; a stat the
 * producer did not observe is absent and contributes no point.
 */
export function seriesPoints(series, statKeys, t0Ns) {
  const t0 = parseNs(t0Ns);
  if (t0 === null) return [];
  const points = series?.points ?? [];
  for (const statKey of statKeys) {
    const out = [];
    for (const point of points) {
      const t = parseNs(point?.t_ns);
      const v = point?.values?.[statKey];
      if (t === null || typeof v !== 'number' || !isFinite(v)) continue;
      out.push({ t: Number(t - t0) / 1e9, v });
    }
    if (out.length > 0) return out;
  }
  return [];
}
