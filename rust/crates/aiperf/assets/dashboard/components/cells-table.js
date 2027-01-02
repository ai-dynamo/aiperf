// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Port of `crates/kube/operator/ui/assets/operator-ui/components/cells-table.js`.
 *
 * Projection adaptation: a cell row's `metrics` is the reducer's per-tag
 * `CellStat` map (`{tag: {value, cv?, std?, n?}}`) — one headline value per
 * tag, computed producer-side over confirmed-terminal succeeded trials. The
 * table reads `.value` and its heading names the metric and unit without a
 * stat claim, because the wire does not say which statistic the headline is.
 * Cancelled trials get their own column the moment any cell has one: a
 * cancellation is an operator action, not a failure, and folding it into the
 * failure column would misreport it.
 */

import { html } from 'htm/preact';
import { palette } from './theme.js';

/**
 * Display name and unit for the metric keys a cell entry can carry.
 *
 * The throughput and latency tags are listed because their units are
 * unambiguous wherever they come from. Anything else falls through to a
 * humanized key with no unit claim, because inventing a unit is worse than
 * omitting one.
 */
const METRIC_DISPLAY = {
  request_throughput: { label: 'Request throughput', unit: 'req/s' },
  request_latency_p99: { label: 'Request latency p99', unit: 'ms' },
  request_latency: { label: 'Request latency', unit: 'ms' },
  output_token_throughput: { label: 'Output token throughput', unit: 'tok/s' },
  total_token_throughput: { label: 'Total token throughput', unit: 'tok/s' },
  time_to_first_token: { label: 'Time to first token', unit: 'ms' },
  inter_token_latency: { label: 'Inter-token latency', unit: 'ms' },
};

/**
 * Column / axis heading naming the quantity and its unit.
 *
 * The raw key (`request_throughput`) is an internal metric tag, and a bare
 * number with no unit cannot be compared against anything else on the page.
 */
function metricHeading(metric) {
  const known = METRIC_DISPLAY[metric];
  const label = known?.label ?? String(metric ?? '').replace(/_/g, ' ');
  return known?.unit ? `${label} · ${known.unit}` : label;
}

/**
 * Per-cell metric table.
 *
 * Props:
 *   dimensions: [{ name, values }]
 *   cells:      [CellEntry]
 *   metric:     string
 */
export function CellsTable({ dimensions, cells, metric, onCellClick }) {
  if (!cells || cells.length === 0) {
    return html`<div data-testid="sweep-cells-table" class="text-dim" style="padding:var(--space-3) 0">
      No cells completed yet.
    </div>`;
  }

  const dimNames = (dimensions || []).map(d => d.name);
  const anyCancelled = cells.some(c => (c.trials_cancelled ?? 0) > 0);

  return html`
    <div data-testid="sweep-cells-table" class="job-table-wrapper" style="max-height:520px;overflow:auto">
      <table class="job-table">
        <thead style="position:sticky;top:0;z-index:1;background:var(--ctp-base)">
          <tr>
            <th class="job-table-th" style="text-align:right">idx</th>
            <th class="job-table-th">label</th>
            ${dimNames.map(n => html`<th key=${n} class="job-table-th" style="text-align:right">${n}</th>`)}
            <th class="job-table-th" style="text-align:right" title="Trials that completed successfully for this cell">trials ✓</th>
            <th class="job-table-th" style="text-align:right" title="Trials that failed for this cell">trials ✗</th>
            ${anyCancelled && html`<th class="job-table-th" style="text-align:right" title="Trials cancelled for this cell. Cancellation is an operator action, not a failure.">trials ⊘</th>`}
            <th class="job-table-th" style="text-align:right" title=${`Producer-published headline ${metric} value across this cell's completed trials`}>${metricHeading(metric)}</th>
          </tr>
        </thead>
        <tbody>
          ${cells.map(c => {
            const variationIndex = c.variation_index ?? c.variationIndex;
            const variationLabel = c.variation_label ?? c.variationLabel;
            const trialsCompleted = c.trials_completed ?? c.trialsCompleted ?? 0;
            const trialsFailed = c.trials_failed ?? c.trialsFailed ?? 0;
            const trialsCancelled = c.trials_cancelled ?? c.trialsCancelled ?? 0;
            return html`
              <tr key=${variationIndex}
                  class="job-table-row"
                  role="row"
                  tabindex=${onCellClick ? '0' : undefined}
                  onKeyDown=${(e) => { if (onCellClick && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); onCellClick(c); } }}
                  onclick=${() => onCellClick && onCellClick(c)}
                  style=${onCellClick ? 'cursor: pointer' : ''}
                  data-testid=${'sweep-cell-row-' + variationIndex}>
                <td class="job-table-td text-dim" style="text-align:right;font-variant-numeric:tabular-nums">${variationIndex}</td>
                <td class="job-table-td job-table-name">
                  ${variationLabel || '—'}
                  ${c.converged === true && html`<span
                    class="text-dim"
                    title="The controller stopped this cell before its trial ceiling."
                    style="font-size:var(--font-size-xs)"
                  > · converged</span>`}
                </td>
                ${dimNames.map(n => html`<td key=${n} class="job-table-td" style="text-align:right;font-variant-numeric:tabular-nums">${c.values?.[n] ?? '—'}</td>`)}
                <td class="job-table-td" style="text-align:right;font-variant-numeric:tabular-nums">${trialsCompleted}</td>
                <td class="job-table-td"
                    style=${`text-align:right;font-variant-numeric:tabular-nums;color:${trialsFailed > 0 ? palette.red : 'inherit'}`}>
                  ${trialsFailed}
                </td>
                ${anyCancelled && html`<td class="job-table-td" style="text-align:right;font-variant-numeric:tabular-nums">${trialsCancelled}</td>`}
                <td class="job-table-td" style="text-align:right;font-variant-numeric:tabular-nums">
                  ${formatStat(c.metrics?.[metric]?.value, METRIC_DISPLAY[metric]?.unit)}
                </td>
              </tr>
            `;
          })}
        </tbody>
      </table>
    </div>
  `;
}

function finiteNumber(value) {
  if (typeof value === 'number') return Number.isFinite(value) ? value : null;
  if (typeof value !== 'string' || value.trim() === '') return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

/**
 * Decimal count that keeps ~4 significant figures for a magnitude.
 *
 * Identical band to `readoutDecimals` in sweep-live-trial-board.js and
 * `tooltipDecimals` in variations-pareto.js -- duplicated rather than shared
 * for the reason those files already state: the unit-test harnesses load each
 * component with its imports stripped and a fixed stub prelude, so a
 * component may only import symbols those preludes provide.
 *
 * Four significant figures still resolves ~1 part in 1000-10000, one to two
 * orders finer than the run-to-run variance of any throughput benchmark, so
 * genuinely different cells never collapse to the same string.
 */
function readoutDecimals(value) {
  const abs = Math.abs(value);
  if (!isFinite(abs) || abs >= 1000) return 0;
  if (abs >= 100) return 1;
  if (abs >= 10) return 2;
  return 3;
}

function formatStat(v, unit) {
  const value = finiteNumber(v);
  if (value == null) return html`<span class="text-dim">—</span>`;
  if (unit === 'ms' || unit === 'req/s') {
    return value.toLocaleString(undefined, {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    });
  }
  return value.toFixed(readoutDecimals(value));
}
