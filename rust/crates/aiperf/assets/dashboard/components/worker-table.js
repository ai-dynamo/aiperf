// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Execution-unit roster table: one row per worker the projection reports.
 *
 * The projection emits a flat table keyed by worker id — the native execution
 * units, not a fabricated Python worker-group hierarchy. `in_flight` is the
 * producer's own saturating count, so a producer inconsistency cannot
 * underflow here.
 */

import { html } from 'htm/preact';
import { workers } from '../lib/state.js';
import { fmtInt, fmtBytes, fmtPercent } from '../lib/format.js';

const KNOWN_STATUSES = ['healthy', 'high_load', 'error', 'idle', 'stale'];

function shortId(id) {
  if (!id) return '';
  const parts = String(id).split('-');
  return parts.length <= 2 ? id : parts.slice(-2).join('-');
}

function safeRecord(value) {
  return value && typeof value === 'object' ? value : {};
}

function safeStatusClass(status) {
  const normalized = String(status ?? 'idle');
  return KNOWN_STATUSES.includes(normalized) ? normalized : 'idle';
}

function displayStatus(row) {
  return String(row?.status ?? 'idle').replace(/_/g, ' ');
}

export function WorkerTable() {
  const rows = Object.values(safeRecord(workers.value))
    .filter(row => row && typeof row === 'object')
    .sort((a, b) => String(a.id ?? '').localeCompare(String(b.id ?? '')));

  return html`
    <div class="card">
      <div class="card-title">Workers <span class="text-dim" style="margin-left: 6px; font-weight: 400">(${rows.length})</span></div>
      ${rows.length === 0
        ? html`<div class="empty">No worker reports yet.</div>`
        : html`
          <div style="overflow-x: auto">
            <table class="worker-table">
              <thead>
                <tr>
                  <th>Worker</th>
                  <th>Status</th>
                  <th style="text-align: right">In-flight</th>
                  <th style="text-align: right">Completed</th>
                  <th style="text-align: right">Failed</th>
                  <th style="text-align: right">CPU</th>
                  <th style="text-align: right">Memory</th>
                </tr>
              </thead>
              <tbody>
                ${rows.map((w) => html`
                  <tr key=${'worker-' + w.id} class="worker-group-row">
                    <td><span class="worker-id">${shortId(w.id)}</span></td>
                    <td><span class=${'worker-status ' + safeStatusClass(w.status)}>${displayStatus(w)}</span></td>
                    <td style="text-align: right">${fmtInt(w.in_flight ?? 0)}</td>
                    <td style="text-align: right">${fmtInt(w.tasks_completed ?? 0)}</td>
                    <td style="text-align: right">${fmtInt(w.tasks_failed ?? 0)}</td>
                    <td style="text-align: right">${w.cpu_percent != null ? fmtPercent(w.cpu_percent) : '---'}</td>
                    <td style="text-align: right">${fmtBytes(w.rss_bytes)}</td>
                  </tr>
                `)}
              </tbody>
            </table>
          </div>
        `
      }
    </div>
  `;
}
