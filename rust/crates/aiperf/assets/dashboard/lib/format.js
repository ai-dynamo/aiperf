// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Shared number / time / bytes formatters.
 * Mirrors crates/kube/operator/ui/assets/operator-ui/lib/format.js so both dashboards format
 * identical values the same way.
 */

export function fmtNumber(value, decimals = 1, fallback = '---') {
  if (value == null || typeof value !== 'number' || !isFinite(value)) return fallback;
  return value.toLocaleString('en-US', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

export function fmtInt(value, fallback = '---') {
  if (value == null || typeof value !== 'number' || !isFinite(value)) return fallback;
  return Math.round(value).toLocaleString('en-US');
}

export function fmtPercent(value, decimals = 1) {
  if (value == null || typeof value !== 'number' || !isFinite(value)) return '---';
  return fmtNumber(value, decimals) + '%';
}

export function fmtBytes(bytes) {
  if (bytes == null || typeof bytes !== 'number' || !isFinite(bytes)) return '---';
  if (bytes < 1024) return fmtInt(bytes) + ' B';
  if (bytes < 1024 * 1024) return fmtNumber(bytes / 1024, 1) + ' KiB';
  if (bytes < 1024 * 1024 * 1024) return fmtNumber(bytes / (1024 * 1024), 1) + ' MiB';
  return fmtNumber(bytes / (1024 * 1024 * 1024), 2) + ' GiB';
}

/** Format an elapsed duration in seconds as "1d 2h 3m" / "4h 5m 6s" / "7m 8s" / "9s". */
export function fmtDuration(seconds) {
  if (seconds == null || !isFinite(seconds)) return '---';
  const s = Math.max(0, Math.floor(seconds));
  const d = Math.floor(s / 86400);
  const h = Math.floor((s % 86400) / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  if (d > 0) return `${d}d ${h}h ${m}m`;
  if (h > 0) return `${h}h ${m}m ${sec}s`;
  if (m > 0) return `${m}m ${sec}s`;
  return `${sec}s`;
}

/** HH:MM:SS in local time for log lines. */
export function fmtClock(date = new Date()) {
  return date.toLocaleTimeString();
}

/**
 * Format a value at a uniform two decimals, widening only where two decimals
 * would misreport the magnitude.
 *
 * Ported from the operator's `lib/format.js`. A rate this small rendered at two
 * decimals reads as "none" rather than "small", and a benchmark completing one
 * request every five minutes (0.0033 req/s) is not a benchmark producing
 * nothing.
 */
function fmtTwoDecimals(value, fallback = '---') {
  if (value == null || typeof value !== 'number' || !isFinite(value)) return fallback;
  if (value !== 0 && Math.abs(value) < 0.005) return fmtNumber(value, 5, fallback);
  return fmtNumber(value, 2, fallback);
}

/**
 * Format a request-throughput readout: comma-grouped, two decimals.
 *
 * Named for the operator's formatter of the same name so the ported KPI code
 * reads identically on both pages.
 */
export function fmtReqPerSecond(value, fallback = '---') {
  return fmtTwoDecimals(value, fallback);
}

/** Format a latency in milliseconds: comma-grouped, two decimals. */
export function fmtMilliseconds(value, fallback = '---') {
  return fmtTwoDecimals(value, fallback);
}
