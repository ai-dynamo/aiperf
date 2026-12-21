// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Live throughput-vs-latency chart.
 *
 * Two stacked line charts sharing an X axis (seconds since the earliest
 * projected bucket). Top panel: request_throughput avg. Bottom panel: p99
 * latencies (request_latency, time_to_first_token, inter_token_latency).
 *
 * This is AIPerf's Pareto-lite view during a live run: customers can see
 * whether latency is climbing as throughput rises (a sign they're past
 * the GPU-efficiency sweet spot) without waiting for the benchmark to
 * finish.
 *
 * The series come from the projection, which buckets by *event* time and keeps
 * the latest observation per bucket. The browser adds no samples of its own,
 * so the chart never becomes a function of when the page was opened.
 */

import { html } from 'htm/preact';
import { useCallback, useRef } from 'preact/hooks';
import { series } from '../lib/state.js';
import { seriesPoints, seriesT0Ns } from '../lib/timeseries.js';

/** The metric tags this chart draws, in legend order. */
const CHART_TAGS = [
  'request_throughput', 'output_token_throughput',
  'request_latency', 'time_to_first_token', 'inter_token_latency',
];

function axisLabel(unit) {
  return unit ? `(${unit})` : '';
}

const palette = {
  throughput: '#76b900',      // NVIDIA green
  tokenTput:  '#26c6da',      // cyan
  reqLatency: '#3b82f6',      // blue
  ttft:       '#ab47bc',      // purple
  itl:        '#ffc107',      // amber
  grid:       'rgba(49, 49, 49, 0.45)',
  tick:       '#757575',
  axisLabel:  '#a7a7a7',
};

function buildChartConfig() {
  return {
    type: 'line',
    data: { datasets: [] },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,  // realtime — animated tweens just distract
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: {
          display: true,
          position: 'top',
          align: 'end',
          labels: {
            color: palette.axisLabel,
            boxWidth: 10,
            boxHeight: 2,
            font: { size: 10, family: "'JetBrains Mono', monospace" },
          },
        },
        tooltip: {
          backgroundColor: 'rgba(12, 12, 12, 0.95)',
          borderColor: palette.grid,
          borderWidth: 1,
          titleColor: '#eeeeee',
          bodyColor: '#a7a7a7',
          titleFont: { family: "'JetBrains Mono', monospace", size: 11 },
          bodyFont:  { family: "'JetBrains Mono', monospace", size: 11 },
          padding: 8,
          callbacks: {
            title: (items) => `t=${items[0].parsed.x.toFixed(1)}s`,
          },
        },
      },
      scales: {
        x: {
          type: 'linear',
          grid:  { color: palette.grid, drawTicks: false },
          ticks: {
            color: palette.tick,
            font: { size: 10 },
            callback: (v) => `${v}s`,
          },
          title: {
            display: true,
            text: 'elapsed',
            color: palette.axisLabel,
            font: { size: 10 },
          },
        },
        yThroughput: {
          type: 'linear',
          position: 'left',
          beginAtZero: true,
          grid:  { color: palette.grid, drawTicks: false },
          ticks: { color: palette.tick, font: { size: 10 } },
          title: {
            display: true,
            text: 'throughput',
            color: palette.axisLabel,
            font: { size: 10 },
          },
        },
        yLatency: {
          type: 'linear',
          position: 'right',
          beginAtZero: true,
          grid:  { display: false },
          ticks: { color: palette.tick, font: { size: 10 } },
          title: {
            display: true,
            text: 'latency (ms)',
            color: palette.axisLabel,
            font: { size: 10 },
          },
        },
      },
    },
  };
}

/** Try multiple stat keys in order; return points for the first one that
 *  yields data. Throughput metrics report ``avg``; latencies report ``p99``,
 *  with ``avg`` often landing earlier in a run. */
function pluckFirst(seriesRow, stats, t0Ns) {
  if (!seriesRow) return [];
  for (const stat of stats) {
    const pts = seriesPoints(seriesRow, [stat], t0Ns);
    if (pts.length > 0) return pts.map(p => ({ x: p.t, y: p.v }));
  }
  return [];
}

/** Build the four datasets from the current projected series. */
function buildDatasets(seriesMap) {
  if (!seriesMap || typeof seriesMap !== 'object') return { datasets: [], hasData: false };
  const t0Ns = seriesT0Ns(seriesMap, CHART_TAGS);
  if (t0Ns === null) return { datasets: [], hasData: false };
  let hasData = false;

  const reqTputPts = pluckFirst(seriesMap.request_throughput, ['avg'], t0Ns);
  const tokTputPts = pluckFirst(seriesMap.output_token_throughput, ['avg'], t0Ns);
  const reqLatPts  = pluckFirst(seriesMap.request_latency, ['p99', 'avg'], t0Ns);
  const ttftPts    = pluckFirst(seriesMap.time_to_first_token, ['p99', 'avg'], t0Ns);
  const itlPts     = pluckFirst(seriesMap.inter_token_latency, ['p99', 'avg'], t0Ns);

  if (reqTputPts.length || tokTputPts.length || reqLatPts.length
      || ttftPts.length || itlPts.length) hasData = true;

  const common = {
    tension: 0.25,
    borderWidth: 1.8,
    pointRadius: 0,
    pointHitRadius: 8,
    fill: false,
  };

  const datasets = [];
  if (reqTputPts.length) datasets.push({
    label: 'req/s',                   data: reqTputPts,
    borderColor: palette.throughput,  yAxisID: 'yThroughput', ...common,
  });
  if (tokTputPts.length) datasets.push({
    label: 'tok/s',                   data: tokTputPts,
    borderColor: palette.tokenTput,   yAxisID: 'yThroughput', ...common,
    borderDash: [3, 3],
  });
  if (reqLatPts.length) datasets.push({
    label: 'req latency p99 (ms)',    data: reqLatPts,
    borderColor: palette.reqLatency,  yAxisID: 'yLatency',    ...common,
  });
  if (ttftPts.length) datasets.push({
    label: 'TTFT p99 (ms)',           data: ttftPts,
    borderColor: palette.ttft,        yAxisID: 'yLatency',    ...common,
  });
  if (itlPts.length) datasets.push({
    label: 'ITL p99 (ms)',            data: itlPts,
    borderColor: palette.itl,         yAxisID: 'yLatency',    ...common,
  });
  return { datasets, hasData };
}

export function ThroughputLatencyChart() {
  const seriesMap = series.value;
  const chartRef = useRef(null);
  const datasetsRef = useRef([]);

  const { datasets, hasData } = buildDatasets(seriesMap);
  // Keep the latest datasets reachable from the canvas ref-callback, which
  // runs at DOM-commit time (before the render body's closure for this pass
  // is otherwise observable to it).
  datasetsRef.current = datasets;

  // Create / destroy the Chart.js instance via a ref callback rather than a
  // useEffect. Preact flushes ``useEffect`` through ``afterNextFrame``
  // (requestAnimationFrame with a setTimeout fallback); under headless
  // Chromium / Playwright rAF can be starved long enough that the
  // creation effect never runs within a test's wait window, leaving a
  // mounted <canvas> with no registered Chart. A ref callback runs
  // synchronously during the commit, so the chart registers the instant
  // the canvas mounts — no deferred-frame dependency.
  const canvasRef = useCallback((node) => {
    if (node) {
      if (!globalThis.Chart) {
        console.warn('ThroughputLatencyChart: Chart.js not loaded');
        return;
      }
      if (chartRef.current) return;  // already created
      const chart = new globalThis.Chart(node, buildChartConfig());
      chart.data.datasets = datasetsRef.current;
      chart.update('none');
      chartRef.current = chart;
    } else if (chartRef.current) {
      chartRef.current.destroy();
      chartRef.current = null;
    }
  }, []);

  // Push the latest datasets into an already-created chart synchronously
  // during render. We deliberately do NOT use a useEffect here: Preact
  // defers effects through requestAnimationFrame, which is unreliable under
  // headless browsers, so a rAF-deferred update can lag behind the data by
  // seconds. ``chart.update('none')`` is cheap (animations are disabled) and
  // idempotent, so running it on render is safe.
  if (chartRef.current) {
    chartRef.current.data.datasets = datasets;
    chartRef.current.update('none');
  }

  if (!hasData) return null;

  return html`
    <div class="card">
      <div class="card-title">Throughput vs Latency</div>
      <div class="chart-box">
        <canvas ref=${canvasRef} aria-label="throughput and latency over time"></canvas>
      </div>
    </div>
  `;
}
