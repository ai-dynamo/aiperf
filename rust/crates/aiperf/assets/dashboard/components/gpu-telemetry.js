// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * GPU Telemetry grid.
 *
 * Consumes the projection's `gpus` section: one structured row per
 * `(endpoint, gpu_index)` with the GPU's own UUID and model. Identity is read
 * from the row, never parsed out of a metric header.
 *
 * Each card shows four canonical hero tiles, plus a compact table of any
 * other telemetry values reported for that GPU. GPUs the producer reported but
 * could not fit in its frame are counted, not silently dropped.
 */

import { html } from 'htm/preact';
import { gpus, omittedGpus } from '../lib/state.js';
import { fmtNumber, fmtInt } from '../lib/format.js';

/**
 * Hero tiles, keyed by the catalog tag the projection reports.
 *
 * NVIDIA and AMD name the same physical signal differently
 * (``nvidia_power_usage`` vs ``amd_power``), so each tile lists its per-vendor
 * field names rather than one hardcoded prefix.
 */
export const PRIMARY_TAGS = [
  { label: 'Power',       aliases: ['nvidia_power_usage', 'amd_power'] },
  { label: 'Utilization', aliases: ['nvidia_gpu_utilization', 'amd_gfx_activity'] },
  { label: 'Temp',        aliases: ['nvidia_temperature', 'amd_temperature'] },
  { label: 'Memory',      aliases: ['nvidia_memory_used', 'amd_memory_used'] },
];

/** The canonical short metric name — strip any vendor/URL/GPU suffix off the
 *  catalog tag. */
export function baseName(tag) {
  if (!tag) return '';
  const cut = tag.indexOf('_dcgm_');
  return cut > 0 ? tag.slice(0, cut) : tag;
}

/** Drop the leading vendor segment so a re-prefixed field still lands on its
 *  tile (``nvidia_temperature`` / ``amd_temperature`` / a future
 *  ``intel_temperature`` all reduce to ``temperature``). */
function vendorlessName(name) {
  const cut = name.indexOf('_');
  return cut > 0 ? name.slice(cut + 1) : name;
}

/** Single source of truth for "does this metric belong to this tile?".
 *  Both the tile lookup and the "other metrics" table go through
 *  ``partitionGpuMetrics`` so the two can never drift apart. */
export function metricMatchesTile(metric, tile, exactOnly = false) {
  const base = metric?.baseName ?? baseName(metric?.tag);
  if (!base) return false;
  if (tile.aliases.includes(base)) return true;
  if (exactOnly) return false;
  const suffix = vendorlessName(base);
  return tile.aliases.some(alias => vendorlessName(alias) === suffix);
}

/** Split a GPU's metrics into hero tiles and the leftover "other" rows.
 *  A metric claimed by a tile is removed from ``others``, so nothing can
 *  render twice; duplicates beyond the first claim stay in the table. */
export function partitionGpuMetrics(metrics) {
  const claimed = new Set();
  const tiles = PRIMARY_TAGS.map((tile) => {
    const metric =
      metrics.find(m => !claimed.has(m) && metricMatchesTile(m, tile, true)) ??
      metrics.find(m => !claimed.has(m) && metricMatchesTile(m, tile));
    if (metric) claimed.add(metric);
    return { label: tile.label, metric: metric ?? null };
  });
  return { tiles, others: metrics.filter(m => !claimed.has(m)) };
}

/** The projection's GPU rows, ordered by endpoint then GPU index. */
function gpuRows(gpuMap) {
  return Object.values(gpuMap ?? {})
    .filter(row => row && typeof row === 'object')
    .sort((a, b) => String(a.endpoint ?? '').localeCompare(String(b.endpoint ?? ''))
      || (a.gpu_index ?? 0) - (b.gpu_index ?? 0));
}

function formatValueUnit(metric) {
  const v = metric?.current ?? metric?.avg ?? null;
  if (v == null || typeof v !== 'number' || !isFinite(v)) return ['---', ''];
  const body = Math.abs(v) >= 1000 ? fmtInt(Math.round(v)) : fmtNumber(v, 1);
  return [body, metric.unit ?? ''];
}

export function GpuTelemetryCard() {
  const rows = gpuRows(gpus.value);
  const omitted = omittedGpus.value ?? 0;
  if (rows.length === 0 && omitted === 0) return null;

  return html`
    <div>
      <div class="card-title" style="padding-left: 4px; margin-bottom: 8px">
        GPU Telemetry <span class="text-dim" style="margin-left: 6px; font-weight: 400">(${rows.length} GPU${rows.length === 1 ? '' : 's'})</span>
      </div>
      ${omitted > 0 && html`
        <div class="empty" style="padding: 0 4px var(--space-2)">
          ${fmtInt(omitted)} further GPU${omitted === 1 ? '' : 's'} reported but not carried in the producer's frame.
        </div>
      `}
      <div class="gpu-grid">
        ${rows.map((gpu) => {
          const metrics = (gpu.metrics ?? []).map(m => ({
            ...m,
            baseName: baseName(m.tag),
            shortHeader: m.name ?? baseName(m.tag),
          }));
          const headerText = `${gpu.endpoint} | GPU ${gpu.gpu_index}`
            + (gpu.model ? ' | ' + gpu.model : '')
            + (gpu.gpu_uuid ? ' | ' + gpu.gpu_uuid : '');
          const { tiles, others } = partitionGpuMetrics(metrics);
          return html`
            <div class="gpu-card" key=${gpu.endpoint + '#' + gpu.gpu_index}>
              <div class="gpu-header">${headerText}</div>
              <div class="gpu-primary">
                ${tiles.map((tile) => {
                  const [body, unit] = formatValueUnit(tile.metric);
                  return html`
                    <div class="gpu-tile" key=${tile.label}>
                      <div class="gpu-tile-label">${tile.label}</div>
                      <div class="gpu-tile-val">${body}${unit && html`<span class="gpu-tile-unit"> ${unit}</span>`}</div>
                    </div>
                  `;
                })}
              </div>
              ${others.length > 0 && html`
                <table class="gpu-extra">
                  <tbody>
                    ${others.map((m) => {
                      const [body, unit] = formatValueUnit(m);
                      return html`
                        <tr key=${m.tag}>
                          <td>${m.shortHeader ?? m.baseName}</td>
                          <td style="text-align: right">${body}${unit ? ' ' + unit : ''}</td>
                        </tr>
                      `;
                    })}
                  </tbody>
                </table>
              `}
            </div>
          `;
        })}
      </div>
    </div>
  `;
}
