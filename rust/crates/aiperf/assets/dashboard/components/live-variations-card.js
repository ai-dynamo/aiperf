// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Port of `crates/kube/operator/ui/assets/operator-ui/components/live-variations-card.js`.
 *
 * Live Variations card for the sweep page: one row per swept variation while
 * the sweep is mid-run, so the user can see at a glance which variations are
 * pending / running / done and the headline values across already-completed
 * trials.
 *
 * Projection adaptation: the child `summary` the page hands over is the
 * trial's published headline map (`{tag: value}`), one value per metric tag
 * with no stat dimension. `summaryMetric` therefore reads the bare tag, and
 * the column headings name the metric and unit without a percentile claim —
 * the projection does not break one out, and printing "p99" would fabricate a
 * statistic nobody measured.
 */

import { html } from 'htm/preact';
import { palette } from './theme.js';
import { fmtFixed } from './sweep-format.js';
import { parseVariationValues, titleCase, trialContributesMetrics } from './live-variations-helpers.js';
const PHASE_FAIL = new Set(['Failed', 'PartiallyFailed']);
const PHASE_RUN = new Set(['Running', 'Profiling', 'Processing']);

// Status keys used for variation-tracking. Keep both casings since the
// operator-side path uses snake_case while its disk-read fallback returns
// camelCase.
const KEY_VARIATION_LABEL = ['variation_label', 'variationLabel'];
const KEY_VARIATION_INDEX = ['variation_index', 'variationIndex'];
const KEY_TRIAL_INDEX = ['trial_index', 'trialIndex'];
const KEY_VARIATION_VALUES = ['variation_values', 'variationValues'];

function pick(obj, keys) {
  for (const k of keys) {
    if (obj != null && obj[k] != null) return obj[k];
  }
  return null;
}

/**
 * Parse a SweepVariation label into [(name, value), ...] chips.
 *
 * Two formats arrive at the UI:
 *   - Structured: "benchmark.phases.profiling.concurrency=10, ..."
 *   - Sanitized:  "benchmark.phases.profiling.concurrency-10" (cannot reliably
 *                 split multi-field, so we fall back to a single chip).
 */
export function parseVariationLabel(label) {
  if (typeof label !== 'string' || !label) return [];
  if (label.includes('=')) {
    return label.split(/,\s*/).map(seg => {
      const eq = seg.indexOf('=');
      if (eq < 0) return { name: seg, value: '' };
      const path = seg.slice(0, eq);
      const value = seg.slice(eq + 1);
      const leaf = path.split('.').filter(Boolean).pop() || path;
      return { name: titleCase(leaf), value };
    });
  }
  // Sanitized form: best-effort single-chip render. Strip the
  // ``benchmark.phases.<phase>.`` prefix when present, then assume the
  // last dash-segment is the value.
  let stripped = label.replace(/^benchmark\.phases\.[^.]+\./, '');
  stripped = stripped.replace(/^benchmark\./, '');
  const lastDash = stripped.lastIndexOf('-');
  if (lastDash > 0) {
    return [{
      name: titleCase(stripped.slice(0, lastDash)),
      value: stripped.slice(lastDash + 1),
    }];
  }
  return [{ name: titleCase(stripped), value: '' }];
}

/**
 * Index swept values by variation index, manifest first.
 *
 * `statusRuns` has no projection equivalent and is always null on this page:
 * the projection's cells carry swept values for every variation from the
 * start, so there is no terminal-only gap to fill.
 */
function indexValues(manifest, statusRuns) {
  const byIndex = new Map();
  for (const entry of manifest ?? []) {
    const idx = Number(pick(entry, KEY_VARIATION_INDEX) ?? 0);
    if (byIndex.has(idx)) continue;
    const chips = parseVariationValues(pick(entry, KEY_VARIATION_VALUES));
    if (chips.length > 0) byIndex.set(idx, chips);
  }
  for (const run of statusRuns ?? []) {
    const idx = Number(run?.index);
    if (!Number.isFinite(idx) || byIndex.has(idx)) continue;
    const chips = parseVariationValues(run?.values);
    if (chips.length > 0) byIndex.set(idx, chips);
  }
  return byIndex;
}

/** Mean of an array, ignoring null/NaN entries. Returns null if no valid entries. */
function mean(values) {
  const valid = values.filter(v => typeof v === 'number' && Number.isFinite(v));
  if (valid.length === 0) return null;
  return valid.reduce((a, b) => a + b, 0) / valid.length;
}

/**
 * Pull a metric scalar from a trial's published values.
 *
 * The projection headline form is a flat `{<metric>.<stat>: number}`, which is
 * the tag each constant below names; the operator's nested
 * `{<metric>: {<stat>: number}}` is still accepted so the two stay
 * interchangeable in tests. A missing tag yields null, never zero.
 */
function summaryMetric(summary, tag) {
  if (!summary || typeof summary !== 'object') return null;
  const flat = summary[tag];
  if (typeof flat === 'number' && Number.isFinite(flat)) return flat;
  const cut = String(tag).lastIndexOf('.');
  if (cut > 0) {
    const nested = summary[String(tag).slice(0, cut)];
    const stat = String(tag).slice(cut + 1);
    if (nested && typeof nested === 'object') {
      const value = nested[stat];
      if (typeof value === 'number' && Number.isFinite(value)) return value;
    }
  }
  return null;
}

// The projection's flat `<metric>.<stat>` tags, matching the operator's own
// `{tag, stat}` pairs: throughput avg, latency p99, TTFT avg.
const METRIC_THROUGHPUT_TAG = 'output_token_throughput.avg';
const METRIC_LATENCY_TAG = 'request_latency.p99';
const METRIC_TTFT_TAG = 'time_to_first_token.avg';

// Each metric cell is a mean over that variation's completed trials only --
// pending, running, failed and cancelled trials contribute nothing (see
// `trialContributesMetrics`). The column heading names the metric and its
// unit; this tooltip states what the number is an average of, so a reader
// does not mistake a one-trial cell for a settled result.
const METRIC_COLUMN_TITLE =
  'Mean of the producer-published headline values across this variation’s completed trials only. '
  + 'Trials still running, pending, failed or cancelled are excluded.';

// The cell identity (`search_iter_0008` for adaptive planners, a dimension
// string for grid sweeps) is also the artifact directory name, so it has to
// stay reachable -- but it is an identifier, not a description, and leading
// with it forces the reader to hold a mental id-to-parameters table. Direct
// labelling (Tufte; Cleveland & McGill) says put the descriptor on the data:
// the chips carry the parameters, and the id drops to a secondary line with
// this tooltip explaining what it is good for. That is progressive
// disclosure, not removal.
const CELL_ID_TITLE =
  'Cell identity assigned by the sweep planner. Also the artifact directory name for this variation.';

/** Group manifest entries by variation_label. */
function groupVariations(manifest, childData, statusRuns) {
  const valuesByIndex = indexValues(manifest, statusRuns);
  const groups = new Map();
  for (const entry of manifest) {
    const label = pick(entry, KEY_VARIATION_LABEL) ?? '';
    const trial = pick(entry, KEY_TRIAL_INDEX);
    const idx = pick(entry, KEY_VARIATION_INDEX);
    const childName = entry.name;
    const child = childData[childName] ?? {};
    if (!groups.has(label)) {
      const variationIndex = typeof idx === 'number' ? idx : Number(idx) || 0;
      // Chips come from the structured values when we have them and from the
      // label only as a fallback. `fromValues` records which source won so the
      // row can decide whether the planner id still needs showing: repeating
      // it under chips that were derived from it is pure noise.
      const valueChips = valuesByIndex.get(variationIndex) ?? [];
      groups.set(label, {
        label,
        variation_index: variationIndex,
        chips: valueChips.length > 0 ? valueChips : parseVariationLabel(label),
        fromValues: valueChips.length > 0,
        trials: [],
      });
    }
    groups.get(label).trials.push({
      trial_index: typeof trial === 'number' ? trial : Number(trial) || 0,
      child_name: childName,
      phase: child.phase ?? entry.status ?? 'Unknown',
      progressPercent: typeof child.progressPercent === 'number' ? child.progressPercent : null,
      summary: child.summary ?? null,
    });
  }
  for (const g of groups.values()) {
    g.trials.sort((a, b) => a.trial_index - b.trial_index);
  }
  return Array.from(groups.values()).sort((a, b) => a.variation_index - b.variation_index);
}

function chipStyle() {
  return (
    `display:inline-flex;align-items:baseline;gap:4px;` +
    `padding:0 0 2px;` +
    `border-bottom:1px solid ${palette.border};` +
    `font-size:var(--font-size-xs);` +
    `white-space:nowrap;`
  );
}

function trialPill(trial) {
  const { phase, progressPercent } = trial;
  if (trialContributesMetrics(phase)) {
    return html`<span style=${
      `display:inline-block;padding:0 0 2px;border-bottom:1px solid ${palette.green};` +
      `color:${palette.green};` +
      `font-size:var(--font-size-xs);white-space:nowrap`
    }>t${trial.trial_index} complete</span>`;
  }
  if (phase === 'Cancelled') {
    return html`<span style=${
      `display:inline-block;padding:0 0 2px;border-bottom:1px solid ${palette.overlay1};` +
      `color:${palette.overlay1};` +
      `font-size:var(--font-size-xs);white-space:nowrap`
    }>t${trial.trial_index} cancelled</span>`;
  }
  if (PHASE_FAIL.has(phase)) {
    return html`<span style=${
      `display:inline-block;padding:0 0 2px;border-bottom:1px solid ${palette.red};` +
      `color:${palette.red};` +
      `font-size:var(--font-size-xs);white-space:nowrap`
    }>t${trial.trial_index} failed</span>`;
  }
  if (PHASE_RUN.has(phase)) {
    const pct = progressPercent != null ? `  ${Math.round(progressPercent)}%` : '';
    return html`<span style=${
      `display:inline-block;padding:0 0 2px;border-bottom:1px solid ${palette.blue};` +
      `color:${palette.blue};` +
      `font-size:var(--font-size-xs);white-space:nowrap`
    }>t${trial.trial_index} running${pct}</span>`;
  }
  return html`<span style=${
    `display:inline-block;padding:0 0 2px;border-bottom:1px solid ${palette.border};` +
    `color:${palette.muted};` +
    `font-size:var(--font-size-xs);white-space:nowrap`
  }>t${trial.trial_index} pending</span>`;
}

function metricCell(values, fmt = v => fmtFixed(v, 2), color = palette.text) {
  const m = mean(values);
  if (m == null) {
    return html`<td style=${`padding:var(--space-2) var(--space-3);text-align:right;color:${palette.dim}`}>—</td>`;
  }
  return html`<td style=${`padding:var(--space-2) var(--space-3);text-align:right;color:${color};font-variant-numeric:tabular-nums`}>${fmt(m)}</td>`;
}

export function LiveVariationsCard({ manifest, childData, statusRuns }) {
  if (!manifest || manifest.length === 0) return null;
  const groups = groupVariations(manifest, childData, statusRuns);

  return html`
    <div class="card" data-testid="sweep-detail-live-variations">
      <div class="card-title">Variations (${groups.length})</div>
      <div style="overflow-x:auto">
        <table style=${
          `width:100%;border-collapse:collapse;font-size:var(--font-size-sm);` +
          `table-layout:auto`
        }>
          <thead>
            <tr style=${`border-bottom:1px solid ${palette.border}`}>
              <th style=${
                `text-align:left;padding:var(--space-2) var(--space-3);` +
                `font-weight:600;color:${palette.muted};` +
                `font-size:var(--font-size-xs);text-transform:uppercase;letter-spacing:0.06em`
              }>Variation</th>
              <th style=${
                `text-align:left;padding:var(--space-2) var(--space-3);` +
                `font-weight:600;color:${palette.muted};` +
                `font-size:var(--font-size-xs);text-transform:uppercase;letter-spacing:0.06em;` +
                `white-space:nowrap`
              }>Trials</th>
              <th title=${METRIC_COLUMN_TITLE} style=${
                `text-align:right;padding:var(--space-2) var(--space-3);` +
                `font-weight:600;color:${palette.muted};` +
                `font-size:var(--font-size-xs);text-transform:uppercase;letter-spacing:0.06em;` +
                `white-space:nowrap`
              }>output tok/s</th>
              <th title=${METRIC_COLUMN_TITLE} style=${
                `text-align:right;padding:var(--space-2) var(--space-3);` +
                `font-weight:600;color:${palette.muted};` +
                `font-size:var(--font-size-xs);text-transform:uppercase;letter-spacing:0.06em;` +
                `white-space:nowrap`
              }>request latency · ms</th>
              <th title=${METRIC_COLUMN_TITLE} style=${
                `text-align:right;padding:var(--space-2) var(--space-3);` +
                `font-weight:600;color:${palette.muted};` +
                `font-size:var(--font-size-xs);text-transform:uppercase;letter-spacing:0.06em;` +
                `white-space:nowrap`
              }>TTFT · ms</th>
            </tr>
          </thead>
          <tbody>
            ${groups.map(g => {
              const completed = g.trials.filter(t => trialContributesMetrics(t.phase));
              const tpsValues = completed.map(t => summaryMetric(t.summary, METRIC_THROUGHPUT_TAG));
              const p99Values = completed.map(t => summaryMetric(t.summary, METRIC_LATENCY_TAG));
              const ttftValues = completed.map(t => summaryMetric(t.summary, METRIC_TTFT_TAG));
              return html`
                <tr key=${g.label} style=${`border-bottom:1px solid ${palette.borderSubtle}`}>
                  <td style=${
                    `padding:var(--space-2) var(--space-3);` +
                    `min-width:160px;max-width:340px`
                  }>
                    <div style="display:flex;flex-wrap:wrap;gap:4px">
                      ${g.chips.map(c => html`
                        <span style=${chipStyle()}>
                          <span style=${`color:${palette.sub}`}>${c.name}</span>
                          ${c.value !== '' && html`<span style=${`color:${palette.text}`}>${c.value}</span>`}
                        </span>
                      `)}
                    </div>
                    ${g.fromValues && g.label && html`
                      <div
                        title=${CELL_ID_TITLE}
                        style=${
                          `margin-top:4px;color:${palette.dim};` +
                          `font-size:var(--font-size-xs);` +
                          `font-family:var(--font-mono, monospace);` +
                          `overflow-wrap:anywhere`
                        }
                      >${g.label}</div>
                    `}
                  </td>
                  <td style=${
                    `padding:var(--space-2) var(--space-3);` +
                    `white-space:nowrap`
                  }>
                    <div style="display:inline-flex;gap:6px">
                      ${g.trials.map(t => trialPill(t))}
                    </div>
                  </td>
                  ${metricCell(tpsValues, v => fmtFixed(v, 2))}
                  ${metricCell(p99Values, v => fmtFixed(v, 2))}
                  ${metricCell(ttftValues, v => fmtFixed(v, 2))}
                </tr>
              `;
            })}
          </tbody>
        </table>
      </div>
    </div>
  `;
}
