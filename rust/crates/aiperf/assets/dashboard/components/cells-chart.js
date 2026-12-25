// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Port of `crates/kube/operator/ui/assets/operator-ui/components/cells-chart.js`.
 *
 * Projection adaptation mirrors cells-table.js: a cell's `metrics` is the
 * reducer's per-tag `CellStat` map and the chart reads `.value`, with the
 * axis and tooltip naming the metric and unit but no statistic the wire did
 * not carry.
 */

import { html } from 'htm/preact';
import { useMemo } from 'preact/hooks';
import { palette } from './theme.js';
import { ChartWrapper } from './chart-wrapper.js';
import { CHART_TYPOGRAPHY } from './typography.js';

/**
 * Per-cell metric chart for a sweep.
 *
 * Props:
 *   dimensions: [{ name, values }]
 *   cells:      [CellEntry]
 *   metric:     string   e.g. 'request_throughput'
 *
 * 1D dimension: line chart, x = dim values, y = chosen metric's cell value.
 * 2D dimension: small-multiples — one chart series per second-dim value.
 * 3+ D:        renders a single chart over the FIRST dimension and a
 *              note instructing to use the table view.
 */
const SERIES_COLORS = [
  palette.blue,
  palette.peach,
  palette.green,
  palette.mauve,
  palette.teal,
  palette.lavender,
  palette.red,
  palette.sapphire,
];

/**
 * Display name and unit for the metric keys a cell entry can carry.
 *
 * Kept in step with the identical table in cells-table.js rather than shared,
 * because the unit test harnesses load each component with its imports
 * stripped, so a component may only import symbols those harnesses stub.
 * Unknown keys get no unit claim.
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

function metricUnit(metric) {
  return METRIC_DISPLAY[metric]?.unit ?? null;
}

/**
 * Decimal count that keeps ~4 significant figures for a magnitude.
 *
 * Same band, and same duplication rationale, as `readoutDecimals` in
 * cells-table.js -- the tooltip and the table cell show the identical number,
 * so they must round it identically or the two views of one cell disagree.
 */
function readoutDecimals(value) {
  const abs = Math.abs(value);
  if (!isFinite(abs) || abs >= 1000) return 0;
  if (abs >= 100) return 1;
  if (abs >= 10) return 2;
  return 3;
}

function formatMetricValue(value, unit) {
  if (unit === 'ms' || unit === 'req/s') {
    return value.toLocaleString(undefined, {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    });
  }
  return value.toFixed(readoutDecimals(value));
}

/** Axis / series heading naming the quantity and its unit. */
function metricHeading(metric) {
  const known = METRIC_DISPLAY[metric];
  const label = known?.label ?? String(metric ?? '').replace(/_/g, ' ');
  return known?.unit ? `${label} · ${known.unit}` : label;
}

function cellVariationIndex(cell, fallback) {
  return cell?.variation_index ?? cell?.variationIndex ?? fallback;
}

function cellVariationLabel(cell, fallback) {
  return cell?.variation_label ?? cell?.variationLabel ?? `v${cellVariationIndex(cell, fallback)}`;
}

/** The cell's producer-published headline value for `metric`, or null. */
function cellMetricValue(cell, metric) {
  const stat = cell?.metrics?.[metric];
  const value = stat && typeof stat === 'object' ? stat.value : stat;
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

export function CellsChart({ dimensions, cells, metric }) {
  const { data, options, hasData, dimensionCount } = useMemo(() => {
    if (!cells || cells.length === 0) {
      return { data: null, options: null, hasData: false, dimensionCount: 0 };
    }

    const sourceDimensions = Array.isArray(dimensions) ? dimensions : [];
    const isDimensionless = sourceDimensions.length === 0;
    const effectiveDimensions = isDimensionless
      ? [{ name: 'variation', values: cells.map((cell, idx) => cellVariationLabel(cell, idx)) }]
      : sourceDimensions;
    const primaryDim = effectiveDimensions[0];
    const xValues = Array.isArray(primaryDim?.values) ? primaryDim.values : [];
    const datasets = [];

    if (effectiveDimensions.length <= 1) {
      const ys = isDimensionless
        ? cells.map(cell => cellMetricValue(cell, metric))
        : xValues.map(v => {
            const cell = cells.find(c => (c.values?.[primaryDim.name] === v));
            return cellMetricValue(cell, metric);
          });
      const c = SERIES_COLORS[0];
      datasets.push({
        label: metricHeading(metric),
        data: ys,
        borderColor: c,
        backgroundColor: c + '22',
        pointBackgroundColor: c,
        pointBorderColor: c,
        pointRadius: 4,
        tension: 0.1,
        spanGaps: true,
      });
    } else {
      const secondDim = effectiveDimensions[1];
      const secondValues = Array.isArray(secondDim?.values) ? secondDim.values : [];
      secondValues.forEach((sv, idx) => {
        const ys = xValues.map(xv => {
          const cell = cells.find(cc =>
            cc.values?.[primaryDim.name] === xv &&
            cc.values?.[secondDim.name] === sv
          );
          return cellMetricValue(cell, metric);
        });
        const c = SERIES_COLORS[idx % SERIES_COLORS.length];
        datasets.push({
          label: `${secondDim.name}=${sv}`,
          data: ys,
          borderColor: c,
          backgroundColor: c + '22',
          pointBackgroundColor: c,
          pointBorderColor: c,
          pointRadius: 3,
          tension: 0.1,
          spanGaps: true,
        });
      });
    }

    const chartData = {
      labels: xValues.map(String),
      datasets,
    };
    // Long dim values (e.g. model paths, prompt-template names) overlap on
    // the x-axis at default rotation. Compute a worst-case label length so
    // we only rotate / truncate when needed and keep short numeric sweeps
    // (concurrency=1,2,4,...) horizontal.
    const maxLabelLen = chartData.labels.reduce((m, l) => Math.max(m, l.length), 0);
    const xTickRotation = maxLabelLen > 8 ? 35 : 0;
    const xTickCallback = maxLabelLen > 24
      ? function (value) {
          const lbl = this.getLabelForValue(value);
          return lbl != null && lbl.length > 24 ? lbl.slice(0, 22) + '…' : lbl;
        }
      : undefined;
    const chartOptions = {
      // Chart.js formats numeric axis ticks through
      // `Ticks.formatters.numeric`, which reads `chart.options.locale` and
      // passes it straight to `new Intl.NumberFormat(locale, ...)`.
      // Chart.js needs the browser locale explicitly so its ticks agree with
      // the table.
      locale: typeof navigator === 'undefined' ? undefined : navigator.language,
      plugins: {
        legend: {
          display: datasets.length > 1,
          labels: { color: palette.text, font: { size: CHART_TYPOGRAPHY.AXIS_LABEL } },
        },
        tooltip: {
          backgroundColor: palette.mantle,
          titleColor: palette.text,
          bodyColor: palette.text,
          borderColor: palette.surface0,
          borderWidth: 1,
          callbacks: {
            title: (items) => {
              if (!items || items.length === 0) return '';
              return `${primaryDim.name} = ${items[0].label}`;
            },
            label: (ctx) => {
              const v = ctx.parsed?.y;
              if (v == null) return `${ctx.dataset.label}: (no data)`;
              const n = formatMetricValue(v, metricUnit(metric));
              // With a known metric the unit is the useful suffix. For an
              // unknown metric there is no unit to state, so the bare number
              // stands alone rather than gaining an invented one.
              const suffix = metricUnit(metric) ?? '';
              return suffix ? `${ctx.dataset.label}: ${n} ${suffix}` : `${ctx.dataset.label}: ${n}`;
            },
          },
        },
      },
      scales: {
        x: {
          title: { display: true, text: primaryDim.name, color: palette.overlay1, font: { size: CHART_TYPOGRAPHY.AXIS_LABEL } },
          grid: { color: palette.surface0 },
          ticks: {
            color: palette.overlay1,
            font: { size: CHART_TYPOGRAPHY.AXIS_TICK },
            autoSkip: true,
            maxRotation: xTickRotation,
            minRotation: xTickRotation,
            ...(xTickCallback ? { callback: xTickCallback } : {}),
          },
        },
        y: {
          title: { display: true, text: metricHeading(metric), color: palette.overlay1, font: { size: CHART_TYPOGRAPHY.AXIS_LABEL } },
          grid: { color: palette.surface0 },
          ticks: { color: palette.overlay1, font: { size: CHART_TYPOGRAPHY.AXIS_TICK } },
        },
      },
    };
    return { data: chartData, options: chartOptions, hasData: true, dimensionCount: effectiveDimensions.length };
  }, [dimensions, cells, metric]);

  if (!cells || cells.length === 0 || !hasData) {
    return html`<div data-testid="sweep-cells-chart" class="text-dim" style="padding:var(--space-3) 0">
      No cells completed yet.
    </div>`;
  }

  return html`
    <div data-testid="sweep-cells-chart">
      <${ChartWrapper} type="line" data=${data} options=${options} height=${360} />
      ${dimensionCount >= 3 && html`
        <p class="text-dim" style="margin-top:var(--space-2);font-size:var(--font-size-sm)">
          ${dimensionCount}-D sweep — chart shows the first dimension only.
          Use the table view to inspect higher-dim cells.
        </p>
      `}
    </div>
  `;
}
