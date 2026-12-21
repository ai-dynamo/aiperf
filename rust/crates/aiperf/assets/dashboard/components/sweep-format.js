// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Number formatters for the sweep page, ported verbatim from
 * `crates/kube/operator/ui/assets/operator-ui/lib/format.js`.
 *
 * The dashboard's own `lib/format.js` is a deliberately smaller mirror (fixed
 * decimals, explicit locale). The ported sweep components follow the operator's
 * formatting contract — magnitude-aware decimals, trimmed padding zeros, and
 * the two-decimal readout that never reports a non-zero measurement as zero —
 * so they import this module instead. Kept import-free so tests can evaluate
 * it in bare node, matching the operator module's contract.
 */

/**
 * Pick a decimal count for a finite numeric magnitude, expanding precision
 * for tiny non-zero values so they don't collapse to a string of zeros.
 *
 * Bands (open intervals on |value|):
 *   (0, 0.01)  -> max(decimals, 5)
 *   [0.01, 1)  -> max(decimals, 4)
 *   otherwise  -> decimals
 *
 * Exact 0 (and Infinity / NaN, which the caller filters) honor the requested
 * decimals so "0.00" stays "0.00".
 * @param {number} value
 * @param {number} decimals
 * @returns {number}
 */
function magnitudeAwareDecimals(value, decimals) {
  const abs = Math.abs(value);
  if (abs === 0 || !isFinite(abs)) return decimals;
  if (abs < 0.01) return Math.max(decimals, 5);
  if (abs < 1) return Math.max(decimals, 4);
  return decimals;
}

/**
 * Format a number with locale-aware grouping and decimal places.
 *
 * For tiny non-zero values, the maximum decimal count is expanded so a
 * per-GPU normalized throughput like 0.04 req/s/GPU doesn't render as
 * "0.00" at decimals=2. The minimum stays at the caller's requested count,
 * allowing Intl to omit only the added trailing zeros without interpreting
 * locale-specific grouping or decimal separators as text. See
 * {@link magnitudeAwareDecimals} for the bands.
 * @param {number|null|undefined} value
 * @param {number} decimals - Number of decimal places (default: 1)
 * @param {string} fallback - Fallback text for null/undefined (default: '---')
 * @returns {string}
 */
export function fmtNumber(value, decimals = 1, fallback = '---') {
  if (value == null) return fallback;
  if (typeof value !== 'number' || !isFinite(value)) return fallback;
  const effective = magnitudeAwareDecimals(value, decimals);
  return value.toLocaleString(undefined, {
    minimumFractionDigits: decimals,
    maximumFractionDigits: effective,
  });
}

/**
 * Format at EXACTLY `decimals` places -- no magnitude expansion, no trimming.
 *
 * Pair with a column-wide decimal count to render a column. `fmtNumber` cannot
 * be reused there: it re-derives precision per value, so a single tiny cell
 * would widen past the column's count and re-introduce the ragged decimal
 * point this exists to remove.
 * @param {number|null|undefined} value
 * @param {number} decimals
 * @param {string} fallback
 * @returns {string}
 */
export function fmtFixed(value, decimals = 1, fallback = '---') {
  if (value == null) return fallback;
  if (typeof value !== 'number' || !isFinite(value)) return fallback;
  const places = Math.max(0, decimals);
  return value.toLocaleString(undefined, {
    minimumFractionDigits: places,
    maximumFractionDigits: places,
  });
}

/**
 * Two-decimal readout that never reports a non-zero measurement as zero.
 *
 * The console pins rates and latencies to two decimals so one value keeps one
 * shape everywhere. At that width anything under 0.005 renders as "0.00", which
 * does not read as "small" -- it reads as "none", and a benchmark completing one
 * request every five minutes (0.0033 req/s) is not a benchmark producing
 * nothing. Widen only in that case, so the uniform width holds for every value
 * a reader would otherwise be comparing.
 * @param {number|null|undefined} value
 * @param {string} fallback
 * @returns {string}
 */
function fmtTwoDecimals(value, fallback = '---') {
  if (value == null) return fallback;
  if (typeof value !== 'number' || !isFinite(value)) return fallback;
  if (value !== 0 && Math.abs(value) < 0.005) return fmtNumber(value, 2, fallback);
  return fmtFixed(value, 2);
}

/**
 * Format a request rate as a comma-grouped, two-decimal readout.
 *
 * This explicit alias lets unit-aware callers state their intent instead of
 * relying on the older generic throughput name.
 * @param {number|null|undefined} value
 * @returns {string}
 */
export function fmtReqPerSecond(value) {
  return fmtTwoDecimals(value);
}

/**
 * Format a latency number without its unit.
 * @param {number|null|undefined} ms
 * @param {string} fallback
 * @returns {string}
 */
export function fmtMilliseconds(ms, fallback = '---') {
  return fmtTwoDecimals(ms, fallback);
}
