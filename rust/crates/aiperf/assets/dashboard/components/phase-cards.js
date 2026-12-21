// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * One card per phase, keyed by the phase index the projection reports.
 * Shows: progress bar, badge (pending/running/grace/complete/failed), and
 * quick stats (sent / completed / errors / rate / elapsed / ETA).
 *
 * Every measurement here is the producer's own: `requests_per_second` and
 * `requests_eta_sec` are observed values passed through unchanged, and elapsed
 * is the difference between the phase's observed start and the reducer's most
 * recent host clock sample. The browser computes no rate from receipt time and
 * invents no ETA. Only the progress fraction — a ratio of two observed
 * counters — is arithmetic the browser performs.
 */

import { html } from 'htm/preact';
import { phases, run } from '../lib/state.js';
import { fmtInt, fmtPercent, fmtDuration, fmtNumber } from '../lib/format.js';
import { secondsBetween } from '../lib/timeseries.js';

/** The phase's completion reason, when the projection reported one. */
function reason(row) {
  return row?.completion_reason ?? null;
}

function isFailed(row) {
  return reason(row) === 'failed';
}

function isGrace(row) {
  return reason(row) === 'grace_timeout';
}

function isRunning(row) {
  return row?.state === 'started' || row?.state === 'sending_complete';
}

/** Observed completed-request count for a phase. */
function completedCount(stats) {
  return stats?.final_requests_completed ?? stats?.requests_completed ?? 0;
}

function computeProgress(row) {
  const stats = row?.stats ?? {};
  const total = stats.total_expected_requests ?? null;
  const completed = completedCount(stats);
  if (total && total > 0) {
    return { pct: Math.min(100, (completed / total) * 100), completed, total };
  }
  // Duration-controlled phase: no request total, so express progress as
  // elapsed / expected_duration so the bar and the Progress stat still move.
  const expectedDur = stats.expected_duration_sec ?? null;
  const elapsedSec = phaseElapsedSec(row);
  if (expectedDur && expectedDur > 0 && elapsedSec != null) {
    return { pct: Math.min(100, (elapsedSec / expectedDur) * 100), completed, total: null };
  }
  return { pct: null, completed, total: null };
}

/** Elapsed seconds for this phase, measured against the reducer's host clock
 *  sample rather than the browser's wall clock. */
function phaseElapsedSec(row) {
  return secondsBetween(row?.stats?.start_ns, run.value?.host_clock_ns);
}

function badgeClass(row) {
  if (isFailed(row)) return 'phase-badge--failed';
  if (row?.state === 'complete') return 'phase-badge--complete';
  if (isGrace(row)) return 'phase-badge--grace';
  if (isRunning(row)) return 'phase-badge--running';
  return 'phase-badge--pending';
}

function badgeText(row) {
  if (isFailed(row)) return 'Failed';
  if (row?.state === 'complete') return isGrace(row) ? 'Grace' : 'Complete';
  if (isRunning(row)) return 'Running';
  return 'Pending';
}

function cardClass(row) {
  const classes = ['phase-card'];
  if (isFailed(row)) classes.push('failed');
  else if (row?.state === 'complete') classes.push('complete');
  else if (isGrace(row)) classes.push('grace');
  return classes.join(' ');
}

export function PhaseCards() {
  const rows = Object.values(phases.value).sort((a, b) => (a?.index ?? 0) - (b?.index ?? 0));

  if (rows.length === 0) {
    return html`
      <div class="card">
        <div class="card-title">Phases</div>
        <div class="empty">Waiting for benchmark to start...</div>
      </div>
    `;
  }

  return html`
    <div>
      <div class="card-title" style="padding-left: 4px; margin-bottom: 8px">Phases</div>
      <div class="phases-grid">
        ${rows.map((row) => {
          const stats = row.stats ?? {};
          const { pct, completed, total } = computeProgress(row);
          const elapsedSec = phaseElapsedSec(row);
          // Producer-observed values, passed through unchanged.
          const rate = stats.requests_per_second ?? null;
          const etaSec = stats.requests_eta_sec ?? null;
          const name = row.name ?? `phase ${row.index}`;
          return html`
            <div class=${cardClass(row)} key=${String(row.index)}>
              <div class="phase-header">
                <span class="phase-name">${name}</span>
                <span class=${'phase-badge ' + badgeClass(row)}>${badgeText(row)}</span>
              </div>
              <div class="phase-track">
                <div class="phase-fill" style=${'width: ' + (pct != null ? pct + '%' : '0%')}></div>
              </div>
              <div class="phase-stats">
                <div class="phase-stat">
                  <span class="phase-stat-label">Progress</span>
                  <span class="phase-stat-val">${pct != null ? fmtPercent(pct) : '---'}</span>
                </div>
                <div class="phase-stat">
                  <span class="phase-stat-label">Completed</span>
                  <span class="phase-stat-val">${fmtInt(completed)}${total ? ` / ${fmtInt(total)}` : ''}</span>
                </div>
                <div class="phase-stat">
                  <span class="phase-stat-label">Errors</span>
                  <span class="phase-stat-val">${fmtInt(stats.request_errors ?? 0)}</span>
                </div>
                <div class="phase-stat">
                  <span class="phase-stat-label">Rate</span>
                  <span class="phase-stat-val">${rate != null ? fmtNumber(rate, 1) + ' req/s' : '---'}</span>
                </div>
                <div class="phase-stat">
                  <span class="phase-stat-label">Elapsed</span>
                  <span class="phase-stat-val">${elapsedSec != null ? fmtDuration(elapsedSec) : '---'}</span>
                </div>
                <div class="phase-stat">
                  <span class="phase-stat-label">ETA</span>
                  <span class="phase-stat-val">${row.state === 'complete' ? '—' : (etaSec != null ? fmtDuration(etaSec) : '---')}</span>
                </div>
              </div>
            </div>
          `;
        })}
      </div>
    </div>
  `;
}
