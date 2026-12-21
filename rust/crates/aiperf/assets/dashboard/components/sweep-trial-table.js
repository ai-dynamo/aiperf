// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Children/trial table for the sweep page — a port of the operator's
 * `components/job-table.js` adapted to the projection's `TrialRow` shape.
 *
 * Row facts come straight from the wire: state and outcome use the
 * projection's own vocabulary, workers and progress are the child run's
 * reported counts (absent stays absent — a trial whose progress was never
 * observed has no progress bar, not a zero one), throughput/latency are the
 * trial's published headline values keyed by bare metric tag (the wire has no
 * stat dimension, so the columns claim none), and "started" is the
 * producer-observed start. A terminal trial whose summary has not arrived yet
 * (`summary_pending`) says so instead of rendering empty metric cells as
 * zeros.
 *
 * Unlike the operator table there is no row navigation: the served dashboard
 * covers exactly one sweep subject and has no per-child route.
 */

import { html } from 'htm/preact';
import { useState, useMemo, useEffect, useRef } from 'preact/hooks';
import { phaseColor, palette } from './theme.js';
import { fmtMilliseconds, fmtReqPerSecond } from './sweep-format.js';
import { RelativeTime } from './time.js';
import { trialStateLabel } from '../pages/sweep-projection.js';

const COLUMNS = [
  { key: 'name', label: 'Name', alwaysVisible: true },
  { key: 'variation', label: 'Variation' },
  { key: 'trial', label: 'Trial', numeric: true },
  { key: 'state', label: 'State' },
  { key: 'workers', label: 'Workers', numeric: true },
  { key: 'progress', label: 'Progress' },
  { key: 'throughput', label: 'Throughput', numeric: true },
  { key: 'latency', label: 'Latency', numeric: true },
  { key: 'started', label: 'Started' },
  { key: 'model', label: 'Model' },
];

// localStorage key for hidden-column user preference. Separate from the
// operator's job-table key: the two tables hold different row shapes.
const HIDDEN_COLS_STORAGE_KEY = 'aiperf-dashboard.sweep-trial-table.hidden-cols';
const NUMERIC_SORT_KEYS = new Set(['trial', 'workers', 'progress', 'throughput', 'latency', 'started']);

// In-flight states (not yet terminal-confirmed) drive the progress bar.
const IN_FLIGHT_STATES = new Set(['admitted', 'profiling', 'processing', 'executing', 'cancel_requested']);

function finiteNumber(value) {
  if (typeof value === 'number') return Number.isFinite(value) ? value : null;
  if (typeof value !== 'string' || value.trim() === '') return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function isTerminalSuccess(trial) {
  return trial?.state === 'terminal' && trial?.outcome === 'succeeded';
}

function trialValue(trial, key) {
  switch (key) {
    case 'name': return trial.id ?? '';
    case 'variation': return trial.variationLabel ?? trial.cell_label ?? '';
    case 'trial': return trial.trial ?? null;
    case 'state': return trialStateLabel(trial);
    case 'workers': return trial.workers_total ?? null;
    case 'progress': return trial.progress_percent ?? null;
    case 'throughput': return finiteNumber(trial.headline?.request_throughput);
    case 'latency': return finiteNumber(trial.headline?.request_latency);
    case 'started': return trial.started_ms ?? null;
    case 'model': return trial.model ?? '';
    default: return '';
  }
}

function loadHiddenCols() {
  if (typeof localStorage === 'undefined') return new Set();
  try {
    const raw = localStorage.getItem(HIDDEN_COLS_STORAGE_KEY);
    if (!raw) return new Set();
    const parsed = JSON.parse(raw);
    return new Set(Array.isArray(parsed) ? parsed : []);
  } catch {
    return new Set();
  }
}

function saveHiddenCols(set) {
  if (typeof localStorage === 'undefined') return;
  try {
    localStorage.setItem(HIDDEN_COLS_STORAGE_KEY, JSON.stringify([...set]));
  } catch { /* quota / private mode — silent */ }
}

export function SweepRunTable({ trials, model }) {
  const [sort, setSort] = useState({ key: 'started', dir: -1 });
  const [hoverCol, setHoverCol] = useState(null);
  const [hiddenCols, setHiddenCols] = useState(loadHiddenCols);
  const [pickerOpen, setPickerOpen] = useState(false);
  const pickerRef = useRef(null);
  const sortKey = sort.key;
  const sortDir = Number(sort.dir) || 1;

  // Persist column-visibility selection across reloads.
  useEffect(() => {
    saveHiddenCols(hiddenCols);
  }, [hiddenCols]);

  // Click-outside / Escape closes the picker. Only attached when open
  // so we're not running global listeners while the picker is shut.
  useEffect(() => {
    if (!pickerOpen) return undefined;
    function onDocMouseDown(e) {
      if (pickerRef.current && !pickerRef.current.contains(e.target)) {
        setPickerOpen(false);
      }
    }
    function onKey(e) {
      if (e.key === 'Escape') setPickerOpen(false);
    }
    document.addEventListener('mousedown', onDocMouseDown);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDocMouseDown);
      document.removeEventListener('keydown', onKey);
    };
  }, [pickerOpen]);

  function toggleColumn(key) {
    setHiddenCols((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  }

  function showAllColumns() {
    setHiddenCols(new Set());
  }

  const visibleColumns = COLUMNS.filter((c) => c.alwaysVisible || !hiddenCols.has(c.key));
  const hiddenCount = COLUMNS.filter((c) => !c.alwaysVisible && hiddenCols.has(c.key)).length;

  function toggleSort(key) {
    setSort((prev) => (prev.key === key ? { key, dir: -prev.dir } : { key, dir: 1 }));
  }

  const sorted = [...(trials ?? [])].sort((a, b) => {
    let av = trialValue(a, sortKey);
    let bv = trialValue(b, sortKey);
    if (NUMERIC_SORT_KEYS.has(sortKey)) {
      av = finiteNumber(av);
      bv = finiteNumber(bv);
    }
    if (av == null && bv == null) return 0;
    if (av == null) return 1;
    if (bv == null) return -1;
    if (av < bv) return -sortDir;
    if (av > bv) return sortDir;
    return 0;
  });

  // Per-model scale for the relative throughput bar.
  //
  // A bar is a ratio, and a ratio between two trials only means something when
  // the trials are comparable. Every trial here shares its sweep, but the
  // model can still differ per child, so the grouping follows the operator's
  // rule. Only terminal-succeeded trials with a finite throughput are
  // counted, matching the only rows that draw a bar.
  const throughputScales = useMemo(() => {
    const scales = new Map();
    for (const t of (trials ?? [])) {
      if (!isTerminalSuccess(t)) continue;
      const val = finiteNumber(t.headline?.request_throughput);
      if (val == null) continue;
      const key = t.model ?? model ?? '';
      const entry = scales.get(key);
      if (entry) {
        entry.count += 1;
        if (val > entry.max) entry.max = val;
      } else {
        scales.set(key, { max: val, count: 1 });
      }
    }
    return scales;
  }, [trials, model]);

  function renderSortIcon(key) {
    if (sortKey !== key) return html`<span class="sort-icon sort-icon--none">↕</span>`;
    return sortDir === 1
      ? html`<span class="sort-icon sort-icon--asc">↑</span>`
      : html`<span class="sort-icon sort-icon--desc">↓</span>`;
  }

  function renderState(trial) {
    const label = trialStateLabel(trial);
    const color = trial.state === 'terminal'
      ? phaseColor(trial.outcome === 'succeeded' ? 'succeeded' : trial.outcome === 'cancelled' ? 'cancelled' : 'failed')
      : IN_FLIGHT_STATES.has(String(trial.state ?? '').toLowerCase())
        ? (String(trial.state).toLowerCase() === 'cancel_requested' ? palette.amber : phaseColor('running'))
        : palette.muted;
    return html`
      <span
        class="phase-badge"
        style=${'background: ' + color + '22; color: ' + color + '; border-color: ' + color + '44'}
        title=${trial.summary_pending === true
          ? 'Terminal confirmed, but the trial’s summary has not arrived yet.'
          : String(trial.state ?? 'unknown') + (trial.outcome ? ' · ' + trial.outcome : '')}
      >
        ${label}
      </span>
      ${trial.summary_pending === true && html`
        <span class="text-dim" style="font-size:var(--font-size-xs);display:block;margin-top:2px">summary pending</span>
      `}
    `;
  }

  function renderProgress(trial) {
    const pct = finiteNumber(trial.progress_percent);
    if (pct == null) return html`<span class="text-dim">---</span>`;
    // 100% is reserved for a reported progress that already reached it; the
    // bar's CSS width is the same number, clamped into [0, 100].
    const rounded = pct >= 100 ? 100 : Math.max(0, Math.min(99, Math.round(pct)));
    if (!IN_FLIGHT_STATES.has(String(trial.state ?? '').toLowerCase())) {
      return html`<span class="progress-label">${rounded}%</span>`;
    }
    return html`
      <div class="progress-cell">
        <div class="progress-track">
          <div class="progress-fill" style=${'width: ' + rounded + '%'} />
        </div>
        <span class="progress-label">${rounded}%</span>
      </div>
    `;
  }

  // Throughput with inline relative bar. Everything downstream uses the
  // *parsed* number, never the raw field, so a present value never renders
  // as absent.
  function renderThroughput(trial) {
    const numericVal = finiteNumber(trial.headline?.request_throughput);
    if (numericVal == null) {
      return html`<span class="text-dim" title=${trial.summary_pending === true
        ? 'Terminal confirmed; the summary carrying this value has not arrived yet.'
        : undefined}>---</span>`;
    }

    const scale = throughputScales.get(trial.model ?? model ?? '');
    const comparable = isTerminalSuccess(trial) && scale != null
      && scale.count > 1 && scale.max > 0;
    const pct = comparable ? Math.min(100, (numericVal / scale.max) * 100) : 0;
    const barTitle = comparable
      ? `${pct.toFixed(0)}% of the fastest of ${scale.count} completed ${(trial.model ?? model) || 'model'} trials in this sweep`
      : '';

    return html`
      <div style="display: flex; align-items: center; justify-content: flex-end; gap: var(--space-2); min-width: 120px">
        ${comparable && html`
          <div
            title=${barTitle}
            style=${'flex: 1; height: 4px; background: ' + palette.surface0 + '; border-radius: 2px; overflow: hidden; min-width: 40px'}
          >
            <div
              style=${'height: 100%; width: ' + pct.toFixed(1) + '%; background: ' + palette.blue + '; border-radius: 2px; transition: width 0.3s'}
            />
          </div>
        `}
        <span style="white-space: nowrap; min-width: 60px; text-align: right">${fmtReqPerSecond(numericVal)} req/s</span>
      </div>
    `;
  }

  function renderLatency(trial) {
    const val = finiteNumber(trial.headline?.request_latency);
    if (val == null) {
      return html`<span class="text-dim" title=${trial.summary_pending === true
        ? 'Terminal confirmed; the summary carrying this value has not arrived yet.'
        : undefined}>---</span>`;
    }
    return html`<span title="Producer-published headline request-latency value; the projection does not break out percentiles.">${fmtMilliseconds(val)} ms</span>`;
  }

  function renderWorkers(trial) {
    const ready = trial.workers_ready ?? null;
    const total = trial.workers_total ?? null;
    if (total == null) return html`<span class="text-dim">---</span>`;
    return html`<span>${ready ?? 0}/${total}</span>`;
  }

  // Data-driven cell renderer. Keeping each branch in one place lets the
  // header (visibleColumns.map) and body share identical column ordering
  // and lets the column-picker hide arbitrary subsets without dropping
  // any <td> count vs <th> count.
  function renderCell(trial, key) {
    switch (key) {
      case 'name':
        return html`
          <td key=${key} class="job-table-td job-table-name" style="overflow-wrap:anywhere">
            ${trial.id}
          </td>
        `;
      case 'variation':
        return html`<td key=${key} class="job-table-td">${trial.variationLabel ?? `v${trial.cell_index}`}</td>`;
      case 'trial':
        return html`<td key=${key} class="job-table-td" style="text-align: right">${trial.trial ?? '---'}</td>`;
      case 'state':
        return html`<td key=${key} class="job-table-td">${renderState(trial)}</td>`;
      case 'workers':
        return html`<td key=${key} class="job-table-td" style="text-align: right">${renderWorkers(trial)}</td>`;
      case 'progress':
        return html`<td key=${key} class="job-table-td">${renderProgress(trial)}</td>`;
      case 'throughput':
        return html`<td key=${key} class="job-table-td" style="text-align: right">${renderThroughput(trial)}</td>`;
      case 'latency':
        return html`<td key=${key} class="job-table-td" style="text-align: right">${renderLatency(trial)}</td>`;
      case 'started':
        return html`<td key=${key} class="job-table-td text-dim">${trial.started_ms != null
          ? html`<${RelativeTime} ts=${trial.started_ms} />`
          : '---'}</td>`;
      case 'model':
        return html`<td key=${key} class="job-table-td">${trial.model ?? model ?? '---'}</td>`;
      default:
        return html`<td key=${key} class="job-table-td"></td>`;
    }
  }

  // Picker is rendered even when the table itself is empty so users can
  // still adjust visibility before any data lands.
  function renderColumnPicker() {
    const togglable = COLUMNS.filter((c) => !c.alwaysVisible);
    return html`
      <div ref=${pickerRef} style="position: relative">
        <button
          type="button"
          onclick=${() => setPickerOpen((v) => !v)}
          data-testid="sweep-trial-table-columns-btn"
          aria-haspopup="true"
          aria-expanded=${pickerOpen}
          title="Show or hide columns"
          style=${'display: inline-flex; align-items: center; gap: var(--space-2);'
            + ' padding: var(--space-2) var(--space-3);'
            + ' background: var(--bg-card); border: 1px solid '
            + (hiddenCount > 0 ? 'var(--accent)' : 'var(--border)') + ';'
            + ' border-radius: var(--radius-sm);'
            + ' color: ' + (hiddenCount > 0 ? 'var(--accent)' : 'var(--sub)') + ';'
            + ' font-size: var(--font-size-xs); cursor: pointer'}
        >
          Columns${hiddenCount > 0 ? ` (${hiddenCount} hidden)` : ''}
          <span style="font-size: var(--font-size-xs); opacity: 0.7">${pickerOpen ? '▲' : '▼'}</span>
        </button>
        ${pickerOpen && html`
          <div
            data-testid="sweep-trial-table-columns-picker"
            style=${'position: absolute; top: calc(100% + 4px); right: 0;'
              + ' z-index: 50; min-width: 180px;'
              + ' background: var(--bg-card); border: 1px solid var(--border);'
              + ' border-radius: var(--radius); padding: var(--space-2);'
              + ' box-shadow: 0 8px 24px rgba(0,0,0,0.4);'
              + ' display: flex; flex-direction: column; gap: 2px'}
          >
            ${COLUMNS.map((col) => {
              const checked = col.alwaysVisible || !hiddenCols.has(col.key);
              const disabled = !!col.alwaysVisible;
              return html`
                <label
                  key=${col.key}
                  style=${'display: flex; align-items: center; gap: var(--space-2);'
                    + ' padding: var(--space-1) var(--space-2);'
                    + ' border-radius: var(--radius-sm);'
                    + ' cursor: ' + (disabled ? 'default' : 'pointer') + ';'
                    + ' color: var(--text); font-size: var(--font-size-sm);'
                    + ' opacity: ' + (disabled ? '0.6' : '1')}
                >
                  <input
                    type="checkbox"
                    checked=${checked}
                    disabled=${disabled}
                    onchange=${() => !disabled && toggleColumn(col.key)}
                    style="accent-color: var(--accent)"
                  />
                  <span>${col.label}</span>
                  ${disabled && html`<span class="text-dim" style="font-size: var(--font-size-xs); margin-left: auto">required</span>`}
                </label>
              `;
            })}
            ${hiddenCount > 0 && html`
              <button
                type="button"
                onclick=${showAllColumns}
                data-testid="sweep-trial-table-columns-reset"
                style=${'margin-top: var(--space-2); padding: var(--space-1) var(--space-2);'
                  + ' background: transparent; border: 1px solid var(--border);'
                  + ' border-radius: var(--radius-sm); color: var(--sub);'
                  + ' font-size: var(--font-size-xs); cursor: pointer'}
              >
                Show all columns
              </button>
            `}
          </div>
        `}
      </div>
    `;
  }

  if (sorted.length === 0) {
    return html`
      <div>
        <div style="display: flex; justify-content: flex-end; margin-bottom: var(--space-2)">
          ${renderColumnPicker()}
        </div>
        <div class="job-table-empty"><p>No trials observed yet</p></div>
      </div>
    `;
  }

  return html`
    <div>
      <div style="display: flex; justify-content: flex-end; margin-bottom: var(--space-2)">
        ${renderColumnPicker()}
      </div>
      <div class="job-table-wrapper">
        <table class="job-table">
          <thead>
            <tr>
              ${visibleColumns.map(
                (col) => {
                  const isHover = hoverCol === col.key;
                  const thStyle = [
                    'cursor: pointer',
                    'user-select: none',
                    col.numeric ? 'text-align: right' : '',
                    isHover ? 'background: rgba(255,255,255,0.06)' : '',
                  ].filter(Boolean).join('; ');
                  return html`
                  <th
                    key=${col.key}
                    class="job-table-th"
                    role="columnheader"
                    tabindex="0"
                    onkeydown=${(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggleSort(col.key); } }}
                    onclick=${() => toggleSort(col.key)}
                    onmouseenter=${() => setHoverCol(col.key)}
                    onmouseleave=${() => setHoverCol(null)}
                    style=${thStyle}
                    data-testid=${'col-header-' + col.key}
                  >
                    ${col.label} ${renderSortIcon(col.key)}
                  </th>
                `;
                },
              )}
            </tr>
          </thead>
          <tbody data-testid="sweep-trial-table">
            ${sorted.map((trial) => html`
              <tr
                key=${trial.id}
                class="job-table-row"
                role="row"
                data-testid=${'trial-row-' + (trial.id ?? '')}
              >
                ${visibleColumns.map((col) => renderCell(trial, col.key))}
              </tr>
            `)}
          </tbody>
        </table>
      </div>
    </div>
  `;
}
