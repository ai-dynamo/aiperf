// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Shared full-stat metrics table for benchmark and GPU metrics.
 *
 * Rows come straight from the projection: a metric row's own statistics, with
 * an unobserved statistic left absent rather than zero-filled.
 */

import { html } from 'htm/preact';
import { fmtInt, fmtNumber } from '../lib/format.js';

const STAT_COLUMNS = ['avg', 'min', 'max', 'p99', 'p90', 'p50'];

function isRecord(value) {
  return value != null && typeof value === 'object' && !Array.isArray(value);
}

function finiteStat(value) {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function formatStat(value) {
  const finiteValue = finiteStat(value);
  if (finiteValue == null) return '---';
  return Math.abs(finiteValue) >= 1000 ? fmtInt(finiteValue) : fmtNumber(finiteValue, 2);
}

function rowStats(source) {
  return Object.fromEntries(
    STAT_COLUMNS.map((key) => [key, finiteStat(source?.[key])]),
  );
}

/** Benchmark metric rows, keyed by catalog tag. */
export function rowsFromMetrics(metricsMap) {
  if (!isRecord(metricsMap)) return [];
  return Object.values(metricsMap).flatMap((metric) => {
    if (!isRecord(metric) || !metric.tag) return [];
    return [{
      key: metric.tag,
      metric: metric.header || metric.tag,
      unit: metric.unit ?? '',
      ...rowStats(metric),
    }];
  });
}

/** GPU telemetry rows, keyed by `endpoint#index::tag`. */
export function rowsFromGpus(gpusMap) {
  if (!isRecord(gpusMap)) return [];
  return Object.values(gpusMap).flatMap((gpu) => {
    if (!isRecord(gpu) || !Array.isArray(gpu.metrics)) return [];
    const prefix = `${gpu.endpoint ?? '?'}#${gpu.gpu_index ?? 0}`;
    return gpu.metrics.flatMap((metric) => {
      if (!isRecord(metric) || !metric.tag) return [];
      return [{
        key: `${prefix}::${metric.tag}`,
        metric: `${prefix} · ${metric.name || metric.tag}`,
        unit: metric.unit ?? '',
        ...rowStats(metric),
      }];
    });
  });
}

export function FullMetricsTable({ title, rows, emptyText = 'No metrics reported yet.' }) {
  const safeRows = Array.isArray(rows) ? rows.filter(isRecord) : [];
  if (safeRows.length === 0) return null;

  return html`
    <div class="card full-metrics-card">
      <div class="card-title">
        <span>${title}</span>
        <span class="card-count">${safeRows.length}</span>
      </div>
      <div class="full-metrics-scroll">
        <table class="full-metrics-table" aria-label=${title ?? emptyText}>
          <thead>
            <tr>
              <th>Metric</th>
              ${STAT_COLUMNS.map((column) => html`<th style="text-align: right">${column}</th>`)}
            </tr>
          </thead>
          <tbody>
            ${safeRows.map((row, index) => html`
              <tr key=${row.key ?? index}>
                <td>
                  <span class="full-metric-name">${row.metric ?? row.key ?? '---'}</span>
                  ${row.unit ? html`<span class="full-metric-unit">${row.unit}</span>` : ''}
                </td>
                ${STAT_COLUMNS.map((column) => html`
                  <td style="text-align: right">${formatStat(row[column])}</td>
                `)}
              </tr>
            `)}
          </tbody>
        </table>
      </div>
    </div>
  `;
}
