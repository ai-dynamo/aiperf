// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * The sweep live view: the operator sweep page, driven by the projection.
 *
 * The sections, their order and their wording are the operator's
 * (`crates/kube/assets/operator-ui/pages/sweep-detail.js`), and the presentation logic
 * is the operator's own code: `./sweep-detail-pure.js` and
 * `./sweep-detail-helpers.js` are verbatim ports of it, and the components are
 * the operator's. `./sweep-projection.js` is the only new logic - it builds
 * those helpers' inputs from the live-view projection instead of the
 * operator's Kubernetes REST responses.
 *
 * What a local sweep cannot know is presented as explicitly unavailable rather
 * than as an empty row or a zero: a local sweep has no Kubernetes conditions,
 * no pod diagnostics and no archived artifact epochs. An absent fact is never
 * rendered as a measurement.
 */

import { html } from 'htm/preact';

import { fmtMilliseconds, fmtNumber, fmtReqPerSecond } from '../lib/format.js';

import {
  connection,
  logs,
  sweepCooldown,
  sweepHostObservedBest,
  sweepCells,
  sweepFinished,
  sweepMeta,
  sweepOrder,
  sweepParams,
  sweepSpec,
  sweepTrials,
  sweepTrialsPerCell,
  sweepVerdict,
} from '../lib/state.js';

import {
  buildProjectionVariations,
  inFlightTrials,
  nsToMillis,
  projectionCellsModel,
  projectionHeadlineMetrics,
  projectionManifest,
  projectionRunCounts,
  slaUnevaluableTitle,
  sweepPhaseLabel,
  trialStateLabel,
  translateSpec,
  translateVerdict,
  variationsTileInputs,
} from './sweep-projection.js';

import {
  buildTrialBoardRows,
  isHigherBetterMetric,
  isVariationFeasible,
  objectiveMetricKey,
  pickObjectiveWinner,
  pickSweepWinner,
  sweepPhaseMode,
} from './sweep-detail-helpers.js';

import {
  currentCellCaption,
  kpiSlaAnnotation,
  kpiVariationAttribution,
  nonSuccessCardModel,
  slaClaimState,
  sweepPresentationModel,
  sweepSourceTitle,
  variationsCardModel,
} from './sweep-detail-pure.js';

import { CellsChart } from '../components/cells-chart.js';
import { CellsTable } from '../components/cells-table.js';
import { KpiCard } from '../components/kpi-card.js';
import { LiveVariationsCard } from '../components/live-variations-card.js';
import { SweepLiveRunBoard } from '../components/sweep-live-trial-board.js';
import { SweepRunTable } from '../components/sweep-trial-table.js';
import { SweepWinnerSummary } from '../components/sweep-winner-summary.js';
import { VariationsChart } from '../components/variations-chart.js';
import { VariationsPareto } from '../components/variations-pareto.js';
import { VariationsTable } from '../components/variations-table.js';

/** The Pareto axis presets, mirroring the operator's `PARETO_AXES`. */
const PARETO_AXES = [
  {
    key: 'tps_p99',
    label: 'req/s × lat p99',
    x: { key: 'request_throughput.avg', label: 'Throughput', unit: 'req/s' },
    y: { key: 'request_latency.p99', label: 'Latency P99', unit: 'ms' },
    yIsSmallerBetter: true,
  },
  {
    key: 'tps_ttft',
    label: 'req/s × TTFT',
    x: { key: 'request_throughput.avg', label: 'Throughput', unit: 'req/s' },
    y: { key: 'time_to_first_token.p50', label: 'TTFT', unit: 'ms' },
    yIsSmallerBetter: true,
  },
  {
    key: 'tok_p99',
    label: 'tok/s × lat p99',
    x: { key: 'output_token_throughput.avg', label: 'Token Throughput', unit: 'tok/s' },
    y: { key: 'request_latency.p99', label: 'Latency P99', unit: 'ms' },
    yIsSmallerBetter: true,
  },
];

/**
 * Format a KPI tile value exactly as the operator's page does.
 *
 * Ported from the operator's `sweep-detail.js`. The value handed to the tile
 * is the projection's own f64, so without this a throughput of
 * 142.34948688669292 renders at full precision instead of "142".
 */
function fmtKpi(value, unit) {
  if (value == null) return '---';
  if (unit === 'req/s') return fmtReqPerSecond(value);
  if (unit === 'tok/s') return fmtNumber(value, 0);
  if (unit === 'ms') return fmtMilliseconds(value);
  return fmtNumber(value, 3);
}

/** The four headline tiles the operator page leads with. */
const HEADLINE_TILES = [
  { key: 'output_token_throughput.avg', label: 'Peak output tok/s', unit: 'tok/s' },
  { key: 'request_throughput.avg', label: 'Peak req/s', unit: 'req/s' },
  { key: 'time_to_first_token.p50', label: 'Best TTFT p50', unit: 'ms' },
  { key: 'request_latency.p99', label: 'Best req lat p99', unit: 'ms' },
];

/** The variation holding the best value of `metricKey`, or null. */
function pickBest(variations, metricKey) {
  const higherBetter = isHigherBetterMetric(metricKey);
  let best = null;
  for (const variation of variations ?? []) {
    const value = variation?.perMetric?.[metricKey]?.mean;
    if (typeof value !== 'number' || !Number.isFinite(value)) continue;
    if (best === null) {
      best = variation;
      continue;
    }
    const bestValue = best.perMetric[metricKey].mean;
    if (higherBetter ? value > bestValue : value < bestValue) best = variation;
  }
  return best;
}

/**
 * Why the operator console's other destinations are not reachable here.
 *
 * The shell is the operator's, so its navigation is rendered for fidelity, but
 * only the destination that exists locally is live. The rest are named and
 * explained rather than linked: a local sweep is one subject served by one
 * listener, so there is no other sweep to list, no job console, no cluster
 * leaderboard, no cross-run comparison and no run history to navigate to.
 * Rendering them as working links would be the one thing this whole design
 * refuses to do.
 */
const LOCAL_NAV_REASON =
  'Not available for a local sweep: this page is one subject served by one local listener, '
  + 'so there is no fleet to navigate.';

/** A section the local sweep genuinely cannot populate. */
function Unavailable({ title, reason, testId }) {  return html`
    <section class="panel" data-testid=${testId}>
      <h2 class="panel-title">${title}</h2>
      <div class="text-dim" style="padding:var(--space-3) 0">
        Not available for a local sweep: ${reason}
      </div>
    </section>
  `;
}

function relativeAge(seconds) {
  if (seconds == null) return null;
  const n = Number(seconds);
  if (!Number.isFinite(n)) return null;
  if (n < 60) return `${Math.round(n)}s`;
  if (n < 3600) return `${Math.round(n / 60)}m`;
  return `${Math.round(n / 3600)}h`;
}

export function SweepDetail() {
  const meta = sweepMeta.value;
  const spec = sweepSpec.value;
  const verdict = sweepVerdict.value;
  const params = sweepParams.value;
  const order = sweepOrder.value;
  const trialsPerCell = sweepTrialsPerCell.value;
  const finished = sweepFinished.value;
  const cells = sweepCells.value;
  const trials = sweepTrials.value;

  const phaseLabel = sweepPhaseLabel(meta?.phase);
  const phaseMode = sweepPhaseMode(phaseLabel);
  const isLiveMode = phaseMode === 'live';
  const isFailed = phaseMode === 'terminal' && phaseLabel === 'Failed';
  const isCancelled = phaseMode === 'terminal' && phaseLabel === 'Cancelled';

  const translatedSpec = translateSpec(spec);
  const search = translateVerdict(verdict, translatedSpec);
  const sweepType = translatedSpec?.sweep_type ?? null;

  const headlineMetrics = projectionHeadlineMetrics({ cells, trials });
  const variations = buildProjectionVariations({ cells, headlineMetrics });
  const { manifest, childSummaries } = projectionManifest({ cells, trials });
  const trialBoardRows = buildTrialBoardRows({ manifest, childSummaries, statusRuns: [] });
  const { dimensions, cells: cellRows } = projectionCellsModel({ cells, params });
  const counts = projectionRunCounts(cells);
  const inFlight = inFlightTrials({ cells, trials });

  const presentation = sweepPresentationModel({
    phaseMode,
    sweepType,
    hasPlannerVerdict: (search?.best_trials ?? []).length > 0,
    isFailed,
    isCancelled,
  });

  const tileInputs = variationsTileInputs({ meta, cells, variations });
  const variationsTile = variationsCardModel({
    sweepType,
    totalVariations: tileInputs.totalVariations,
    observedVariations: tileInputs.observedVariations,
    phaseMode,
    finishedRuns: tileInputs.finishedRuns,
    plannedRuns: tileInputs.plannedRuns,
    // The planner's own stop reason is the fact; the spec's declared stop
    // policy is only a fallback for a sweep whose planner published none.
    stopKind: search?.stop_kind ?? translatedSpec?.stop_kind ?? null,
  });
  const nonSuccess = nonSuccessCardModel({
    failedRuns: counts.failed,
    cancelledRuns: counts.cancelled,
  });

  const claim = slaClaimState({
    slaFilters: translatedSpec?.sla_filters ?? null,
    slaFilterCount: search?.sla_filter_count ?? null,
    variations,
  });

  const objectives = translatedSpec?.objectives ?? [];
  const hasMultipleObjectives = objectives.length > 1;
  const metricKey = pickObjectiveWinner({ variations, objectives, slaFilters: translatedSpec?.sla_filters ?? null })
    ? objectiveMetricKey(objectives)
    : 'output_token_throughput.avg';
  const winner = hasMultipleObjectives
    ? pickObjectiveWinner({ variations, objectives, slaFilters: translatedSpec?.sla_filters ?? null })
    : pickSweepWinner({ variations, metricKey });
  const winnerMetric = headlineMetrics.find((m) => m.key === metricKey)
    ?? { key: metricKey, label: metricKey, unit: '' };

  const caption = currentCellCaption({
    currentCell: inFlight.currentCell,
    childPhase: inFlight.currentCell?.phase,
    phaseMode,
    valuesLabel: inFlight.currentCell
      ? (cells?.[String(inFlight.currentCell.variationIndex)]?.label ?? null)
      : null,
  });

  const chartMetric = headlineMetrics.find((m) => m.key === 'output_token_throughput.avg')
    ?? headlineMetrics[0]
    ?? null;
  // The operator's chart takes a per-metric SERIES - each row carrying its own
  // `mean`/`std`/`cv`/`n` - not the variations array, whose statistics live
  // under `perMetric`. Project the selected metric into that shape, keeping
  // absent statistics absent: a metric no variation published yields no series
  // and the chart shows its empty state rather than a zero line.
  const chartSeries = chartMetric === null ? [] : variations.map((v) => {
    const stat = v.perMetric?.[chartMetric.key] ?? null;
    return {
      variation_index: v.variation_index,
      label: v.label,
      valuesLabel: v.valuesLabel,
      mean: stat?.mean ?? null,
      std: stat?.std ?? null,
      cv: stat?.cv ?? null,
      n: stat?.n ?? 0,
    };
  });
  const paretoAxis = PARETO_AXES.find((a) => variations.some(
    (v) => v.perMetric?.[a.x.key]?.mean != null && v.perMetric?.[a.y.key]?.mean != null,
  )) ?? PARETO_AXES[0];

  const startedMs = nsToMillis(meta?.started_at_ns);
  const ageSeconds = startedMs == null ? null : (Date.now() - startedMs) / 1000;

  return html`
    <div class="sweep-detail" data-testid="page-sweep-detail">
      <nav class="sweep-nav" data-testid="sweep-nav">
        <span class="sweep-nav-brand">AIPerf</span>
        <span class="sweep-nav-group">Operate</span>
        <span class="sweep-nav-item" data-testid="sweep-nav-dashboard" title=${LOCAL_NAV_REASON}>
          Dashboard
        </span>
        <span class="sweep-nav-item" data-testid="sweep-nav-jobs" title=${LOCAL_NAV_REASON}>Jobs</span>
        <span class="sweep-nav-item sweep-nav-current" data-testid="sweep-nav-sweeps">Sweeps</span>
        <span class="sweep-nav-group">Analyze</span>
        <span class="sweep-nav-item" data-testid="sweep-nav-leaderboard" title=${LOCAL_NAV_REASON}>
          Leaderboard
        </span>
        <span class="sweep-nav-item" data-testid="sweep-nav-compare" title=${LOCAL_NAV_REASON}>
          Compare
        </span>
        <span class="sweep-nav-item" data-testid="sweep-nav-history" title=${LOCAL_NAV_REASON}>
          History
        </span>
      </nav>
      <nav class="sweep-breadcrumb" data-testid="sweep-breadcrumb">
        <span>Sweeps</span>
        <span class="text-dim">/</span>
        <span>${meta?.sweep_id ?? 'sweep'}</span>
      </nav>
      <div class="sweep-status" data-testid="sweep-status">
        <span class="pill">${phaseLabel}</span>
        <span class="pill" data-testid="sweep-connection">${connection.value}</span>
        ${ageSeconds != null
          ? html`<span class="text-dim">${relativeAge(ageSeconds)}</span>`
          : null}
        ${sweepCooldown.value != null
          ? html`<span class="pill" data-testid="sweep-cooldown">
              cooling down ${sweepCooldown.value}s
            </span>`
          : null}
        ${finished
          ? html`<span class="text-dim">finished</span>`
          : null}
      </div>
      <header class="sweep-detail-header">
        <div class="sweep-detail-title">
          <h1>${meta?.sweep_id ?? 'sweep'}</h1>
          <span class="pill" data-testid="sweep-detail-phase">${phaseLabel}</span>
          ${meta?.model ? html`<span class="pill">${meta.model}</span>` : null}
          ${ageSeconds != null
            ? html`<span class="text-dim">${relativeAge(ageSeconds)}</span>`
            : null}
          ${meta?.source
            ? html`<span class="pill" title=${sweepSourceTitle(meta.source) ?? ''}>${meta.source}</span>`
            : null}
        </div>
        ${caption ? html`<div class="text-dim" data-testid="sweep-detail-caption">${caption}</div>` : null}
        ${order || trialsPerCell != null
          ? html`<div class="text-dim" data-testid="sweep-detail-plan">
              ${order ? html`order ${order}` : null}
              ${order && trialsPerCell != null ? ' · ' : null}
              ${trialsPerCell != null ? html`${trialsPerCell} trials per variation` : null}
            </div>`
          : null}
      </header>

      <${Unavailable}
        title="Conditions"
        testId="sweep-detail-conditions-unavailable"
        reason="a local sweep has no Kubernetes custom-resource conditions."
      />

      <section class="kpi-row" data-testid="sweep-detail-kpis">
        <${KpiCard}
          label=${variationsTile.title ?? 'Variations'}
          value=${tileInputs.showValue ? variationsTile.value : null}
          sub=${variationsTile.sub ?? null}
          progress=${tileInputs.showProgress ? variationsTile.progress : null}
        />
        <${KpiCard}
          label="Completed"
          value=${`${counts.completed}/${counts.planned ?? 0}`}
          tone=${counts.completed > 0 ? 'good' : 'neutral'}
        />
        <${KpiCard}
          label=${nonSuccess.label}
          value=${nonSuccess.value}
          tone=${nonSuccess.tone}
          sub=${nonSuccess.sub ?? null}
          title=${nonSuccess.title ?? null}
        />
        ${HEADLINE_TILES.map((tile) => {
          const best = pickBest(variations, tile.key);
          const observed = best?.perMetric?.[tile.key]?.mean ?? null;
          const feasible = best ? isVariationFeasible(best, translatedSpec?.sla_filters ?? null) : null;
          const annotation = kpiSlaAnnotation({
            claim,
            feasible,
            observedText: observed == null ? null : fmtKpi(observed, tile.unit),
            alternative: null,
            attributionTitle: best ? kpiVariationAttribution(best).text : null,
          });
          const note = annotation.note
            ?? (claim.state === 'unevaluable'
              ? slaUnevaluableTitle(claim, best ? kpiVariationAttribution(best).text : null)
              : null);
          return html`
            <${KpiCard}
              label=${tile.label}
              value=${fmtKpi(observed, tile.unit)}
              unit=${tile.unit}
              tone=${annotation.tone ?? null}
              sub=${best ? kpiVariationAttribution(best).text : null}
              title=${note ?? null}
            />
          `;
        })}
      </section>

      ${presentation.kind === 'study'
        ? html`
            <section class="panel" data-testid="sweep-study-status">
              <h2 class="panel-title">Optimization study in progress</h2>
              <div class="text-dim" style="padding:var(--space-3) 0">
                ${presentation.leaderLabel ?? 'Current leader'}: the planner has not published a
                final recommendation yet.
              </div>
            </section>
          `
        : null}
      ${presentation.kind === 'unavailable'
        ? html`
            <section class="panel" data-testid="sweep-study-unavailable">
              <h2 class="panel-title">No final recommendation</h2>
              <div class="text-dim" style="padding:var(--space-3) 0">
                The planner published no verdict for this sweep, so there is no recommended
                variation. Nothing is inferred from the trial rows.
              </div>
            </section>
          `
        : null}
      ${presentation.showsPlannerVerdict
        ? html`<${SweepWinnerSummary} winner=${winner} metric=${winnerMetric} search=${search} />`
        : null}
      ${(() => {
        // The host's own observation, kept visually and textually distinct from
        // the planner's recommendation: they are different claims, and a reader
        // must be able to tell which one they are looking at.
        const best = sweepHostObservedBest.value;
        if (!best) return null;
        const values = Object.entries(best.values ?? {})
          .map(([k, v]) => `${k}=${v}`)
          .join(' ');
        const objectives = Object.entries(best.objectives ?? {})
          .map(([k, v]) => `${k} ${v}`)
          .join(' · ');
        return html`
          <section class="panel" data-testid="sweep-host-observed-best">
            <h2 class="panel-title">Best observed trial</h2>
            <div class="text-dim" style="padding:var(--space-2) 0">
              The best trial this host observed by its declared objective. This is the
              host's own observation, not the planner's recommendation.
            </div>
            <div class="sweep-observed-best">
              <div>${values || 'no swept values recorded'}</div>
              <div class="text-dim">${objectives || 'no objective values recorded'}</div>
            </div>
          </section>
        `;
      })()}

      ${isLiveMode
        ? html`<${SweepLiveRunBoard}
            manifest=${manifest}
            childSummaries=${childSummaries}
            statusRuns=${[]}
          />`
        : null}

      ${variations.length > 0
        ? html`
            <section class="panel" data-testid="sweep-variation-curve">
              <h2 class="panel-title">Variation curve</h2>
              <${VariationsChart}
                variations=${chartSeries}
                metricLabel=${chartMetric?.label ?? ''}
                unit=${chartMetric?.unit ?? ''}
              />
              <${VariationsTable} variations=${variations} headlineMetrics=${headlineMetrics} />
            </section>
          `
        : null}

      ${hasMultipleObjectives && variations.length > 0
        ? html`
            <section class="panel" data-testid="sweep-variations-pareto">
              <h2 class="panel-title">Pareto frontier</h2>
              <${VariationsPareto}
                variations=${variations}
                xMetric=${paretoAxis.x}
                yMetric=${paretoAxis.y}
                yIsSmallerBetter=${paretoAxis.yIsSmallerBetter}
              />
            </section>
          `
        : null}

      ${cellRows.length > 0
        ? html`
            <section class="panel" data-testid="sweep-cells">
              <h2 class="panel-title">Cells</h2>
              <${CellsChart}
                dimensions=${dimensions}
                cells=${cellRows}
                metric=${chartMetric?.key ?? 'request_throughput.avg'}
              />
              <${CellsTable}
                dimensions=${dimensions}
                cells=${cellRows}
                metric=${chartMetric?.key ?? 'request_throughput.avg'}
              />
            </section>
          `
        : null}

      ${isLiveMode
        ? html`<${LiveVariationsCard}
            manifest=${manifest}
            childData=${childSummaries}
            statusRuns=${[]}
          />`
        : null}

      ${trialBoardRows.length > 0
        ? html`
            <section class="panel" data-testid="sweep-trials">
              <h2 class="panel-title">Trials (${trialBoardRows.length})</h2>
              <${SweepRunTable}
                trials=${Object.values(trials ?? {}).map((t) => ({
                  ...t,
                  stateLabel: trialStateLabel(t),
                  // The table reads `started_ms`; the projection carries the
                  // producer's start as a decimal-string nanosecond value, so
                  // it is converted here rather than left unset (which rendered
                  // every Started cell as absent and sorted on a null key).
                  started_ms: nsToMillis(t.started_at_ns),
                }))}
                model=${meta?.model ?? null}
              />
            </section>
          `
        : null}

      <${Unavailable}
        title="Aggregate artifacts"
        testId="sweep-detail-artifacts-unavailable"
        reason="a local sweep serves no archived artifact epochs."
      />
      <${Unavailable}
        title="Diagnostics"
        testId="sweep-detail-diagnostics-unavailable"
        reason="a local sweep has no pods, events or container logs."
      />

      ${finished
        ? html`<div class="text-dim" data-testid="sweep-detail-finished">The sweep finished.</div>`
        : null}

      ${(() => {
        // The page's own event log: connection and projection notices the
        // client recorded. This is the shell's log strip, and it carries only
        // what the page itself observed - never a fabricated cluster event.
        const entries = logs.value ?? [];
        const count = (severity) => entries.filter((e) => e.severity === severity).length;
        return html`
          <section class="event-log" data-testid="sweep-event-log">
            <div class="event-log-head">
              <span class="panel-title">Event log</span>
              <span class="text-dim">ALL ${entries.length}</span>
              <span class="text-dim">WARN ${count('warn')}</span>
              <span class="text-dim">ERROR ${count('error')}</span>
            </div>
            ${entries.length === 0
              ? html`<div class="text-dim">No page events yet.</div>`
              : html`<ul class="event-log-list">
                  ${entries.slice(-8).map((e) => html`
                    <li>
                      <span class="text-dim">${e.ts}</span>
                      <span class=${e.severity === 'error' ? 'text-error' : 'text-dim'}>
                        ${e.severity}
                      </span>
                      <span>${e.message}</span>
                    </li>
                  `)}
                </ul>`}
          </section>
        `;
      })()}
    </div>
  `;
}
