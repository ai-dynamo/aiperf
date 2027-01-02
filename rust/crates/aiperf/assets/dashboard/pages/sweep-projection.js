// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Projection → sweep-page translation layer.
 *
 * The sweep page is a mirror of the operator's `pages/sweep-detail.js`, but its
 * facts arrive as the `aiperf.live.view.v1` sweep projection
 * (`crates/metrics/live-view/src/sweep.rs`) instead of the operator's REST responses.
 * The wire shape differs from the REST shape in ways that matter:
 *
 *   - Field names are snake_case; the operator page's are camelCase.
 *   - Phases are snake_case (`partially_failed` vs the page's
 *     `PartiallyFailed`).
 *   - Per-cell statistics are the reducer's `CellStat` (`{value, cv?, std?,
 *     n?}`) keyed by bare metric tag. The wire carries ONE headline value per
 *     tag with no stat dimension: the renderer cannot know whether a tag's
 *     headline is its avg or a percentile, so nothing here may invent one.
 *     `std`/`cv`/`n` are carried by the contract precisely so this layer never
 *     computes a spread of its own.
 *   - The planner verdict carries per-trial objectives as a map keyed by
 *     metric tag; the operator's `search_summary` carries them positionally.
 *     The translation aligns them against the spec's declared objectives and
 *     preserves explicit nulls, matching the API's contract.
 *
 * Every function here is pure and import-light (only
 * `./sweep-detail-helpers.js`) so the tests can exercise them in bare node.
 */

import { formatVariationValues } from './sweep-detail-helpers.js';

function isRecord(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function finiteNumber(value) {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

/**
 * Milliseconds since the epoch for a full-width nanosecond decimal string, or
 * null. The wire carries nanosecond timestamps as decimal strings precisely
 * because `Number` would round them; the only conversion allowed here is the
 * bounded BigInt division into a displayable millisecond offset.
 */
export function nsToMillis(ns) {
  if (typeof ns !== 'string' || !/^-?\d+$/.test(ns)) return null;
  try {
    return Number(BigInt(ns) / 1000000n);
  } catch {
    return null;
  }
}

/**
 * The projection's snake_case sweep phase in the page's display vocabulary.
 *
 * The operator's `sweepPhaseMode` lowercases before classifying, so
 * `PartiallyFailed` lands in its terminal set; passing the wire's
 * `partially_failed` through unchanged would classify as `unknown`.
 */
export function sweepPhaseLabel(phase) {
  switch (String(phase ?? '').toLowerCase()) {
    case 'pending': return 'Pending';
    case 'running': return 'Running';
    case 'aggregating': return 'Aggregating';
    case 'succeeded': return 'Succeeded';
    case 'completed': return 'Completed';
    case 'failed': return 'Failed';
    case 'partially_failed':
    case 'partiallyfailed': return 'PartiallyFailed';
    case 'cancelled': return 'Cancelled';
    case 'archived': return 'Archived';
    default: return 'Unknown';
  }
}

/**
 * A trial row's `(state, outcome)` in the operator page's child-phase
 * vocabulary, so the ported `childSweepState` buckets it identically.
 *
 * `cancel_requested` is NOT a terminal: the controller has been asked, but no
 * terminal is confirmed (`crates/metrics/live-view/src/sweep.rs` keeps the trial
 * `CancelRequested` until then). It maps to `Running` — the trial is still
 * executing — and the trial table shows the raw wire state alongside, so the
 * request itself is never hidden.
 */
export function trialPhaseLabel(trial) {
  const state = String(trial?.state ?? '').toLowerCase();
  if (state === 'terminal') {
    switch (String(trial?.outcome ?? '').toLowerCase()) {
      case 'succeeded': return 'Succeeded';
      case 'failed': return 'Failed';
      case 'cancelled': return 'Cancelled';
      default: return 'Unknown';
    }
  }
  switch (state) {
    case 'planned':
    case 'admitted':
      // Admitted by the scheduler but not observed executing; no start is
      // invented for it.
      return 'Pending';
    case 'profiling': return 'Profiling';
    case 'processing': return 'Processing';
    case 'executing':
    case 'cancel_requested':
      return 'Running';
    default: return 'Unknown';
  }
}

/**
 * The raw wire state as a badge label for the trial table. Unlike the board's
 * coarse buckets, the table names `cancel_requested` and `admitted` exactly:
 * the projection's own vocabulary is the honest one there.
 */
export function trialStateLabel(trial) {
  switch (String(trial?.state ?? '').toLowerCase()) {
    case 'planned': return 'Planned';
    case 'admitted': return 'Admitted';
    case 'profiling': return 'Profiling';
    case 'processing': return 'Processing';
    case 'executing': return 'Running';
    case 'cancel_requested': return 'Cancel requested';
    case 'terminal': return trialPhaseLabel(trial);
    default: return 'Unknown';
  }
}

/**
 * `spec_summary` for the page from the projection's `sweep_spec`, or null.
 *
 * The wire's objectives are `{tag, stat, direction: 'higher'|'lower'}` and its
 * filters are `{tag, stat, op, threshold}`; the page's helpers read
 * `{metric, stat, direction: 'maximize'|'minimize'}` and `{metric_tag | metricTag,
 * stat, op, threshold}`. This is the one place that translation happens.
 */
export function translateSpec(spec) {
  if (!isRecord(spec)) return null;
  return {
    sweep_type: typeof spec.sweep_type === 'string' ? spec.sweep_type : null,
    objectives: (Array.isArray(spec.objectives) ? spec.objectives : []).map(o => ({
      metric: typeof o?.tag === 'string' ? o.tag : '',
      stat: typeof o?.stat === 'string' ? o.stat : 'avg',
      direction: o?.direction === 'lower' ? 'minimize' : 'maximize',
    })),
    sla_filters: (Array.isArray(spec.sla_filters) ? spec.sla_filters : []).map(f => ({
      metric_tag: typeof f?.tag === 'string' ? f.tag : null,
      stat: typeof f?.stat === 'string' ? f.stat : 'p95',
      op: typeof f?.op === 'string' ? f.op : null,
      threshold: finiteNumber(f?.threshold),
    })),
  };
}

/**
 * The boundary in the shape the ported `slaBoundaryNote` reads.
 *
 * The wire carries plain numbers; the operator's shape wraps each edge as
 * `{value}` and attaches a `first_breach` the projection does not carry, so
 * the breach line is simply absent here rather than invented.
 */
function translateBoundary(boundary) {
  if (!isRecord(boundary)) return null;
  const pass = finiteNumber(boundary.feasible_max);
  const fail = finiteNumber(boundary.infeasible_min);
  return {
    swept_dim_path: boundary.swept_dim_path ?? null,
    feasible_max: pass != null ? { value: pass } : null,
    infeasible_min: fail != null ? { value: fail, first_breach: null } : null,
    boundary_type: boundary.boundary_type ?? null,
    binding_constraint: boundary.binding_constraint ?? null,
  };
}

/**
 * `search_summary` for the winner card from the projection's `sweep_verdict`,
 * or null when the producer published no verdict. A renderer must never
 * synthesize a winner from trial rows and present it as the planner's
 * recommendation; absent stays absent here.
 *
 * Per-trial objective values are aligned POSITIONALLY against the spec's
 * declared objectives, with explicit nulls where the trial's objectives map
 * has no finite value for that tag — the same null-preserving contract the
 * operator's API holds, so objective N always reads objective N's number.
 */
export function translateVerdict(verdict, spec) {
  if (!isRecord(verdict)) return null;
  const objectives = (translateSpec(spec)?.objectives ?? []);
  const trials = (Array.isArray(verdict.best_trials) ? verdict.best_trials : []).map(t => ({
    iteration_idx: Number.isFinite(Number(t?.iteration)) ? Number(t.iteration) : null,
    variation_values: isRecord(t?.values) ? t.values : null,
    objective_values: objectives.map(o => finiteNumber(t?.objectives?.[o.metric])),
    feasible: typeof t?.feasible === 'boolean' ? t.feasible : null,
    feasible_count: Number.isFinite(Number(t?.feasible_count)) ? Number(t.feasible_count) : 0,
  }));
  return {
    best_trials: trials,
    best_trials_truncated: verdict.best_trials_truncated === true,
    sla_filter_count: Number.isFinite(Number(verdict.sla_filter_count))
      ? Number(verdict.sla_filter_count)
      : null,
    stop_kind: verdict.stop_kind ?? null,
    convergence_reason: verdict.convergence_reason ?? null,
    iteration_count: Number.isFinite(Number(verdict.iteration_count))
      ? Number(verdict.iteration_count)
      : null,
    objectives,
    boundary_summary: translateBoundary(verdict.boundary),
  };
}

/**
 * The metric descriptors the sweep page can actually offer, in display order.
 *
 * The projection carries one headline value per metric tag, so the selector is
 * built from the tags the projection actually published — the union of every
 * cell's authoritative and provisional statistics and every trial's headline —
 * rather than a fixed list that would offer series the projection never
 * measured. Well-known tags keep the operator's labels and units; an unknown
 * tag is humanized and claims no unit, because inventing one is worse.
 */
const KNOWN_TAGS = [
  { tag: 'request_throughput.avg', label: 'Req throughput', unit: 'req/s' },
  { tag: 'output_token_throughput.avg', label: 'Output tok/s', unit: 'tok/s' },
  { tag: 'total_token_throughput.avg', label: 'Total tok/s', unit: 'tok/s' },
  { tag: 'request_latency.p50', label: 'Req latency p50', unit: 'ms' },
  { tag: 'request_latency.p99', label: 'Req latency p99', unit: 'ms' },
  { tag: 'time_to_first_token.p50', label: 'TTFT p50', unit: 'ms' },
  { tag: 'time_to_first_token.p99', label: 'TTFT p99', unit: 'ms' },
  { tag: 'inter_token_latency.avg', label: 'ITL avg', unit: 'ms' },
];

const UNIT_BY_TAG = {
  request_latency: 'ms',
  time_to_first_token: 'ms',
  time_to_second_token: 'ms',
  inter_token_latency: 'ms',
  inter_chunk_latency: 'ms',
  request_throughput: 'req/s',
  output_token_throughput: 'tok/s',
  output_token_throughput_per_user: 'tok/s',
  total_token_throughput: 'tok/s',
  e2e_output_token_throughput: 'tok/s',
  prefill_throughput_per_user: 'tok/s',
};

/**
 * A descriptor for one published tag.
 *
 * A projection tag is flat (`<metric>.<stat>`), so the unit comes from the
 * metric part and the label keeps the statistic: a tag the well-known list
 * does not carry still reports its real unit rather than none.
 */
function describeTag(tag) {
  const known = KNOWN_TAGS.find(m => m.tag === tag);
  if (known) return { key: known.tag, label: known.label, unit: known.unit };
  const text = String(tag);
  const cut = text.lastIndexOf('.');
  const metric = cut > 0 ? text.slice(0, cut) : text;
  const stat = cut > 0 ? text.slice(cut + 1) : '';
  const base = metric.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
  return {
    key: text,
    label: stat ? `${base} ${stat}` : base,
    unit: UNIT_BY_TAG[metric] ?? '',
  };
}

/**
 * The ordered metric descriptors for tags the projection has published.
 * Well-known tags lead in the operator's order; the rest follow sorted, so
 * the selector's order is data-independent.
 */
export function projectionHeadlineMetrics({ cells, trials }) {
  const seen = new Set();
  const collect = stats => {
    if (!isRecord(stats)) return;
    for (const tag of Object.keys(stats)) seen.add(tag);
  };
  for (const cell of Object.values(cells ?? {})) {
    collect(cell?.authoritative);
    collect(cell?.provisional);
  }
  for (const trial of Object.values(trials ?? {})) collect(trial?.headline);
  const known = KNOWN_TAGS.filter(m => seen.has(m.tag)).map(m => ({
    key: m.tag,
    label: m.label,
    unit: m.unit,
  }));
  const rest = [...seen].filter(tag => !KNOWN_TAGS.some(m => m.tag === tag)).sort().map(describeTag);
  return [...known, ...rest];
}

/**
 * One variation per cell, with the reducer's AUTHORITATIVE statistics.
 *
 * `authoritative` is computed producer-side over confirmed-terminal succeeded
 * trials only; `provisional` (in-flight trials) is deliberately not pooled in
 * — a half-finished cell must never read as a measured result. `std`/`cv`/`n`
 * pass through untouched: absent stays absent, and a single-trial cell keeps
 * the reducer's explicit nulls rather than a renderer-computed zero spread.
 *
 * `perMetric` is keyed by the projection's flat `<metric>.<stat>` tag, which is
 * exactly the key the pinned page helpers build (`objectiveMetricKey`,
 * `slaFilterMetricKey`), so the SLA claim and the objective winner resolve
 * against real published statistics. A statistic the projection never
 * published gets the pinned helpers' own empty shape — a null `mean`, not a
 * zero — so a helper that looks it up degrades to its designed honest state
 * instead of reading a fabricated measurement.
 */
export function buildProjectionVariations({ cells, headlineMetrics }) {
  const tags = (headlineMetrics ?? []).map(m => m.key);
  return Object.values(cells ?? {})
    .filter(isRecord)
    .sort((a, b) => (a.index ?? 0) - (b.index ?? 0))
    .map(cell => {
      // A peer-supplied tag can name a prototype property, so the row map
      // must not inherit anything.
      const perMetric = Object.create(null);
      for (const tag of tags) {
        const stat = cell?.authoritative?.[tag];
        perMetric[tag] = isRecord(stat) && finiteNumber(stat.value) != null
          ? {
              mean: stat.value,
              std: finiteNumber(stat.std),
              cv: finiteNumber(stat.cv),
              n: Number.isInteger(stat.n) ? stat.n : null,
            }
          : { mean: null, std: null, cv: null, n: 0 };
      }
      return {
        variation_index: cell.index,
        label: typeof cell.label === 'string' ? cell.label : '',
        valuesLabel: formatVariationValues(cell.values ?? null),
        values: isRecord(cell.values) ? cell.values : null,
        n_trials: Number.isInteger(cell.trials_completed) ? cell.trials_completed : 0,
        n_total: Number.isInteger(cell.trials_planned) ? cell.trials_planned : 0,
        converged: cell.converged === true,
        perMetric,
      };
    });
}

/**
 * The live trial board's inputs, in the exact shapes the pinned
 * `buildTrialBoardRows` consumes: a `manifest` of per-trial children and a
 * `childSummaries` map keyed by child id. `statusRuns` has no projection
 * equivalent — the cells carry swept values for every variation from the
 * start, so there is no terminal-only gap to fill.
 */
export function projectionManifest({ cells, trials }) {
  const cellList = Object.values(cells ?? {}).filter(isRecord);
  const trialList = Object.values(trials ?? {}).filter(isRecord);
  const byIndex = new Map(cellList.map(c => [Number(c.index), c]));
  const manifest = trialList
    .map(t => {
      const cell = byIndex.get(Number(t.cell_index));
      return {
        name: t.id,
        variation_index: t.cell_index,
        variation_label: cell?.label ?? '',
        variation_values: cell?.values ?? null,
        trial_index: t.trial,
        phase: trialPhaseLabel(t),
      };
    })
    .sort((a, b) => (a.variation_index - b.variation_index) || (a.trial_index - b.trial_index));
  const childSummaries = Object.fromEntries(trialList.map(t => [t.id, {
    phase: trialPhaseLabel(t),
    progressPercent: finiteNumber(t.progress_percent),
    // The trial's own published headline values, keyed by bare tag. Absent
    // when the trial published none — never an empty map posing as a summary.
    summary: isRecord(t.headline) && Object.keys(t.headline).length > 0 ? t.headline : null,
    summaryPending: t.summary_pending === true,
    state: String(t.state ?? 'unknown'),
    outcome: t.outcome ?? null,
  }]));
  return { manifest, childSummaries };
}

/**
 * The cells panel's inputs: dimensions in plan order, one row per cell.
 *
 * `metrics` keeps the reducer's `CellStat` shape per tag; the ported cells
 * table/chart read `.value` and never a stat that was not published.
 */
export function projectionCellsModel({ cells, params }) {
  const list = Object.values(cells ?? {})
    .filter(isRecord)
    .sort((a, b) => (a.index ?? 0) - (b.index ?? 0));
  const dimensions = (Array.isArray(params) ? params : []).map(name => ({
    name,
    values: [...new Set(list.map(c => c?.values?.[name]).filter(v => v != null))],
  }));
  const rows = list.map(c => ({
    variation_index: c.index,
    variation_label: typeof c.label === 'string' ? c.label : '',
    values: isRecord(c.values) ? c.values : {},
    trials_planned: Number.isInteger(c.trials_planned) ? c.trials_planned : 0,
    trials_completed: Number.isInteger(c.trials_completed) ? c.trials_completed : 0,
    trials_failed: Number.isInteger(c.trials_failed) ? c.trials_failed : 0,
    trials_cancelled: Number.isInteger(c.trials_cancelled) ? c.trials_cancelled : 0,
    converged: c.converged === true,
    metrics: isRecord(c.authoritative) ? c.authoritative : {},
  }));
  return { dimensions, cells: rows };
}

/**
 * Run-level counters aggregated from the projection's own per-cell counters.
 *
 * These sums combine producer counters of the same unit (trials), exactly as
 * the operator page sums its CR's `completed_runs`/`failed_runs`/
 * `cancelled_runs`; nothing is measured or estimated here.
 */
export function projectionRunCounts(cells) {
  let completed = 0;
  let failed = 0;
  let cancelled = 0;
  let planned = 0;
  let anyPlanned = false;
  for (const cell of Object.values(cells ?? {})) {
    if (!isRecord(cell)) continue;
    completed += Number.isInteger(cell.trials_completed) ? cell.trials_completed : 0;
    failed += Number.isInteger(cell.trials_failed) ? cell.trials_failed : 0;
    cancelled += Number.isInteger(cell.trials_cancelled) ? cell.trials_cancelled : 0;
    if (Number.isInteger(cell.trials_planned)) {
      planned += cell.trials_planned;
      anyPlanned = true;
    }
  }
  return { completed, failed, cancelled, planned: anyPlanned ? planned : null };
}

/**
 * The in-flight trial set, for the header's current-cell caption.
 *
 * In-flight means the controller has not confirmed a terminal: admitted,
 * profiling, processing, executing or cancel-requested. A sweep may run
 * several trials concurrently, so the single-variation caption is used only
 * when exactly one trial is in flight; anything more is reported as a count,
 * never collapsed into one "current" variation the projection did not name.
 */
export function inFlightTrials({ cells, trials }) {
  const inFlight = Object.values(trials ?? {})
    .filter(t => isRecord(t) && ['admitted', 'profiling', 'processing', 'executing', 'cancel_requested']
      .includes(String(t?.state ?? '').toLowerCase()))
    .sort((a, b) => (a.cell_index - b.cell_index) || (a.trial - b.trial));
  const variationIndexes = new Set(inFlight.map(t => t.cell_index));
  let currentCell = null;
  if (inFlight.length === 1) {
    const t = inFlight[0];
    currentCell = {
      variationIndex: t.cell_index,
      label: cells?.[String(t.cell_index)]?.label ?? null,
      trial: t.trial,
      phase: trialPhaseLabel(t),
    };
  }
  return { count: inFlight.length, variationCount: variationIndexes.size, currentCell };
}

/**
 * Hover explanation for a headline KPI tile whose SLA regime cannot be
 * evaluated from the projection.
 *
 * A projection tag is flat (`<metric>.<stat>`), so a constraint IS checkable
 * whenever the producer published that exact statistic — `slaFilterMetricKey`
 * builds the same key. This wording is only used when the claim is genuinely
 * unevaluable, and it names the real reason rather than a wire limitation that
 * does not exist: either the constrained statistic is not among the published
 * tags, or the sweep record carries no filter definitions at all.
 */
export function slaUnevaluableTitle(claim, attributionTitle) {
  const head = attributionTitle ? `${attributionTitle}. ` : '';
  const n = claim?.declaredCount ?? 0;
  const why = claim?.reason === 'unmeasured'
    ? 'the constrained statistic is not among the metrics this projection has '
      + 'published, so it cannot be evaluated'
    : 'this sweep record does not carry their definitions';
  return head
    + `This sweep declared ${n} SLA constraint${n === 1 ? '' : 's'}, but `
    + `${why}, so this tile is NOT filtered for feasibility. The planner `
    + 'verdict, when published, carries the sweep\'s own SLA judgement.';
}

/**
 * The Variations KPI tile's inputs, with the honesty rules the pinned
 * `variationsCardModel` cannot express on its own:
 *
 *   - `total_variations` is Optional on the wire. An absent declaration passed
 *     as 0 would render "0" — a measurement nobody made — so the tile shows
 *     `---` when neither a declared total nor any observed variation exists.
 *   - A progress bar needs a known denominator. When the plan declared no run
 *     count (`runs_planned` absent and no per-cell plan), the bar is withheld
 *     rather than drawn at a fabricated 0%.
 */
export function variationsTileInputs({ meta, cells, variations }) {
  const counts = projectionRunCounts(cells);
  const declared = Number.isInteger(meta?.total_variations) ? meta.total_variations : null;
  const plannedRuns = Number.isInteger(meta?.runs_planned)
    ? meta.runs_planned
    : (counts.planned ?? declared);
  const observed = (variations ?? []).length;
  return {
    totalVariations: declared,
    observedVariations: observed,
    finishedRuns: counts.completed + counts.failed + counts.cancelled,
    plannedRuns: plannedRuns ?? 0,
    // Absent stays absent: no declared total and nothing observed yet is an
    // unknown count, not a zero.
    showValue: declared != null || observed > 0,
    showProgress: plannedRuns != null && plannedRuns > 0,
  };
}
