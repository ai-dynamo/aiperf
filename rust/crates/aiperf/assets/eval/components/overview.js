// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Run overview: the aggregate header (status line, run-wide counts,
 * classification row, scored-coverage line) composed with the execution
 * ribbon and the task table.
 *
 * Aggregate measurement rules:
 * - every aggregate here is run-wide and says so; filtered aggregates live in
 *   the task table and are labelled filtered;
 * - the score is only ever rendered beside its coverage; a zero-scored-
 *   coverage run renders "No scored coverage", never "0% accuracy";
 * - the RunAggregates contract carries no provisional pass@1 value, so the
 *   header renders scored coverage plus the score authority's status, and
 *   reads an optional aggregate score only if a future contract adds one —
 *   the browser never recomputes pass@1 from rows;
 * - before membership is seeded the counts line reads "Resolving task
 *   membership", never "0 of 0".
 *
 * Fixture rendering: when no snapshot is available (no run reference, or the
 * observation surface is unreachable), the empty state offers an explicit
 * "View bundled sample fixture" action that loads ./fixtures/* through the
 * store — development needs no backend. The fixture banner stays visible for
 * the whole session so fixture data is never mistaken for a live run.
 */

import { html } from 'htm/preact';
import { signal, useSignal } from '@preact/signals';
import {
  applyEnvelope,
  applySnapshot,
  connection,
  entities,
  entityEvictions,
  gaps,
  gapsEvicted,
  guardEvictions,
  admissionEvent,
  finalReport,
  runSummary,
  snapshot,
} from '../lib/store.js';
import { ExecutionRibbon } from './ribbon.js';
import { TaskTable } from './task-table.js';

/** idle | loading | loaded | error — module-level so the state persists
 *  across tabs; the shell renders the disclosure banner so it survives
 *  navigating away from Overview. */
export const fixtureState = signal('idle');
const fixtureError = signal(null);

/** Load the bundled sample snapshot + events through the store interfaces. */
async function loadSampleFixture() {
  if (fixtureState.value === 'loading' || fixtureState.value === 'loaded') return;
  fixtureState.value = 'loading';
  fixtureError.value = null;
  try {
    const [snapResp, eventsResp] = await Promise.all([
      fetch('./fixtures/sample-snapshot.json', { headers: { accept: 'application/json' } }),
      fetch('./fixtures/sample-events.jsonl', { headers: { accept: 'application/x-ndjson' } }),
    ]);
    if (!snapResp.ok) throw new Error(`sample-snapshot.json → HTTP ${snapResp.status}`);
    if (!eventsResp.ok) throw new Error(`sample-events.jsonl → HTTP ${eventsResp.status}`);
    const snap = await snapResp.json();
    const text = await eventsResp.text();
    applySnapshot(snap);
    for (const line of text.split('\n')) {
      const trimmed = line.trim();
      if (trimmed) applyEnvelope(JSON.parse(trimmed));
    }
    fixtureState.value = 'loaded';
  } catch (error) {
    fixtureState.value = 'error';
    fixtureError.value = String(error);
  }
}

const EXECUTION_META = {
  preparing: { icon: '◌', label: 'Preparing', tone: 'muted' },
  running: { icon: '▶', label: 'Running', tone: 'ok' },
  finalizing: { icon: '◌', label: 'Finalizing (execution may have ended; evidence/report work continues)', tone: 'warn' },
  finished: { icon: '✓', label: 'Finished', tone: 'ok' },
  unresolved: { icon: '?', label: 'Unresolved (process ended without a terminal receipt)', tone: 'fail' },
};
const ADMISSION_META = {
  open: { icon: '▶', label: 'Open', tone: 'ok' },
  paused: { icon: '⏸', label: 'Paused', tone: 'warn' },
  closed: { icon: '■', label: 'Closed', tone: 'muted' },
};
const SEAL_META = {
  not_sealed: { icon: '◌', label: 'Not sealed', tone: 'muted' },
  sealed: { icon: '✓', label: 'Sealed', tone: 'ok' },
};
const CANCELLATION_META = {
  requested: { icon: '⏸', label: 'Cancellation requested (not yet proved)', tone: 'warn' },
  confirmed: { icon: '■', label: 'Cancellation confirmed', tone: 'muted' },
};
const RELEASE_META = {
  released: { icon: '✓', label: 'Resources released', tone: 'ok' },
  held: { icon: '⚠', label: 'Resources still held', tone: 'warn' },
};

function chip(meta, name, detail) {
  return html`<span class=${`status-chip tone-${meta.tone}`}>
    <span class="status-icon" aria-hidden="true">${meta.icon}</span>
    <span><strong>${name}:</strong> ${meta.label}${detail ? ` — ${detail}` : ''}</span>
  </span>`;
}

/** The newest applied source for a run-level axis wins: the dedicated
 *  admissionEvent signal (which survives single-slot run-entity overwrites)
 *  or a summary (both carry appliedSeq) ahead of the snapshot baseline. A
 *  coalesced summary carries no pause reason — while it still reports
 *  `paused`, the retained pause detail stays visible; a resume drops it. */
function effectiveAdmission(snap, _ents, summary) {
  let best = { status: snap.admission?.status ?? 'open', detail: null, seq: -1 };
  const admission = admissionEvent.value;
  if (admission && (admission.appliedSeq ?? 0) > best.seq) {
    const reason = admission.payload.reason;
    best = {
      status: admission.payload.is_paused ? 'paused' : 'open',
      detail: admission.payload.is_paused
        ? reason
          ? reason.detail
            ? `${reason.code}: ${reason.detail}`
            : reason.code
          : 'reason not reported'
        : null,
      seq: admission.appliedSeq ?? 0,
    };
  }
  if (summary?.admission && (summary.appliedSeq ?? 0) > best.seq) {
    best = {
      status: summary.admission.status ?? best.status,
      detail: summary.admission.status === 'paused' ? best.detail : null,
      seq: summary.appliedSeq,
    };
  }
  return best;
}

function effectiveExecution(snap, ents, summary) {
  let best = { status: snap.execution?.status ?? 'running', seq: -1 };
  const runEntry = ents.get('run');
  if (runEntry?.payload?.kind === 'generation_closed' && (runEntry.appliedSeq ?? 0) > best.seq) {
    best = { status: 'finished', seq: runEntry.appliedSeq ?? 0 };
  }
  if (summary?.execution && (summary.appliedSeq ?? 0) > best.seq) {
    best = { status: summary.execution.status ?? best.status, seq: summary.appliedSeq };
  }
  return best.status;
}

function gapText(gap) {
  switch (gap?.kind) {
    case 'observation_dropped':
      return `Provisional observations dropped under queue pressure: ${gap.count ?? 'unknown'} — committed lifecycle stays repairable from journal replay.`;
    case 'window_evicted':
      return `The retained event window evicted sequences before ${gap.evicted_before ?? 'unknown'}; older facts come from validated evidence.`;
    case 'producer_restarted':
      return `Producer restarted (observation epoch ${gap.new_epoch ?? '?'}); old ephemeral observations remain explicitly incomplete.`;
    case 'coverage_degraded':
      return `Metric coverage degraded${gap.reason?.code ? `: ${gap.reason.code}` : ''}${gap.reason?.detail ? ` — ${gap.reason.detail}` : ''}.`;
    default:
      return `Observation gap: ${gap?.kind ?? 'unknown'}`;
  }
}

/** Score beside coverage, always run-wide; zero coverage never reads as "0%".
 *  The value is the panel's right-hand headline; the authority, the scored
 *  count and the task count sit directly beneath it as three short facts,
 *  because a score is never rendered without them and a paragraph of
 *  qualifiers under a headline is not read. The element carries no percentage
 *  at all when nothing has been scored — "0%" would invent a measured zero the
 *  run does not have. */
export function ScoreLine({ agg, finalReport, preparing = false }) {
  const requested = agg.requested_repetitions ?? 0;
  if (requested === 0) {
    return html`<div class="score-line" data-testid="score-line"><span class="score-kicker">pass@1</span><strong class="score-value score-value-none">${preparing ? 'Awaiting membership' : 'No recorded membership'}</strong><span class="score-meta">${preparing ? 'Coverage appears once repetitions are resolved' : 'No task population or scored coverage was recorded'}</span></div>`;
  }
  const cov = agg.scoring_coverage ?? { known: 0, unknown: 0 };
  const covered = cov.known ?? 0;
  const total = covered + (cov.unknown ?? 0);
  const tasks = agg.tasks_with_scored_coverage ?? 0;
  const authority = finalReport?.status === 'available' ? 'final report' : 'provisional';
  if (tasks === 0) {
    return html`<div class="score-line" data-testid="score-line">
      <span class="score-kicker">pass@1</span>
      <strong class="score-value score-value-none">No scored coverage</strong>
      <span class="score-meta">0 of ${requested} requested repetitions scored (run-wide)</span>
    </div>`;
  }
  if (typeof agg.pass_at_1 === 'number') {
    return html`<div class="score-line" data-testid="score-line">
      <span class="score-kicker">pass@1</span>
      <strong class="score-value">${(agg.pass_at_1 * 100).toFixed(1)}%</strong>
      <span class="score-meta">
        <span class=${`score-authority ${authority === 'final report' ? 'is-final' : ''}`}>${authority}</span>
        <span class="score-fact"><strong class="num">${covered}</strong> / ${total} scored</span>
        <span class="score-fact"><strong class="num">${tasks}</strong> tasks covered</span>
      </span>
    </div>`;
  }
  return html`<div class="score-line" data-testid="score-line">
    <span class="score-kicker">pass@1</span>
    <strong class="score-value score-value-none">Awaiting report</strong>
    <span class="score-meta">
      <span class=${`score-authority ${authority === 'final report' ? 'is-final' : ''}`}>${authority}</span>
      <span class="score-fact"><strong class="num">${covered}</strong> / ${total} scored</span>
      <span class="score-fact"><strong class="num">${tasks}</strong> tasks covered</span>
      <span class="score-fact">estimate arrives with the final report (${finalReport?.status ?? 'pending'})</span>
    </span>
  </div>`;
}

/** One proportional bar for the run-wide outcome composition.
 *
 *  The classification counts are the run's integrity story — a run can look
 *  finished while a fifth of its trials were infrastructure failures — and a
 *  row of pills makes that a counting exercise. A single stacked bar shows the
 *  proportions at a glance and the legend beneath keeps every count exact and
 *  every class named, so the bar never carries meaning alone. */
function CompositionBar({ agg, requested }) {
  const classes = [
    { key: 'scored', label: 'Scored', icon: '✓', tone: 'ok', n: agg.scored ?? 0 },
    { key: 'excluded', label: 'Excluded', icon: '⊘', tone: 'muted', n: agg.excluded ?? 0 },
    { key: 'infra', label: 'Infra failed', icon: '⚠', tone: 'warn', n: agg.infrastructure_failed ?? 0 },
    { key: 'unscored', label: 'Unscored', icon: '?', tone: 'muted', n: agg.unscored ?? 0 },
    { key: 'harness', label: 'Harness fault', icon: '⛔', tone: 'fail', n: agg.harness_fault ?? 0 },
    { key: 'not_admitted', label: 'Not admitted', icon: '⛔', tone: 'warn', n: agg.not_admitted_repetitions ?? 0 },
  ];
  const settled = classes.reduce((sum, c) => sum + c.n, 0);
  const remaining = Math.max(0, requested - settled);
  if (requested <= 0) return null;
  const pct = (n) => `${((n / requested) * 100).toFixed(3)}%`;
  const spoken = classes
    .filter((c) => c.n > 0)
    .map((c) => `${c.n} ${c.label}`)
    .concat(remaining > 0 ? [`${remaining} not yet settled`] : [])
    .join(', ');

  return html`
    <div class="composition">
      <div class="composition-caption"><span>Outcome composition</span><span>${requested} requested repetitions</span></div>
      <div class="composition-bar" role="img"
        aria-label=${`Run-wide outcome composition of ${requested} requested repetitions: ${spoken}.`}>
        ${classes.filter((c) => c.n > 0).map(
          (c) => html`<span key=${c.key} class=${`composition-seg tone-${c.tone}`}
            style=${`flex-grow:${c.n}`} title=${`${c.n} ${c.label} · ${pct(c.n)} of requested repetitions`}>
            ${c.n / requested >= 0.18 ? html`<span>${c.n} ${c.label}</span>` : null}
          </span>`,
        )}
        ${remaining > 0 ? html`<span class="composition-seg tone-pending" style=${`flex-grow:${remaining}`} title=${`${remaining} not yet settled`}>
          ${remaining / requested >= 0.18 ? html`<span>${remaining} not yet settled</span>` : null}
        </span>` : null}
      </div>
      <ul class="composition-legend" data-testid="classification-row">
        <li class="population-label">Run-wide outcomes</li>
        ${classes.filter((c) => c.n > 0).map(
          (c) => html`<li key=${c.key} class=${`composition-key tone-${c.tone}`}>
            <span aria-hidden="true">${c.icon}</span> ${c.label} <strong class="num">${c.n}</strong>
          </li>`,
        )}
        ${remaining > 0
          ? html`<li class="composition-key tone-pending">
              <span aria-hidden="true">◌</span> Not yet settled <strong class="num">${remaining}</strong>
            </li>`
          : null}
      </ul>
    </div>
  `;
}

/** Progress through the run: the bar plus the figures it stands for.
 *
 *  Always renders. A `cond ? html` : null` in the middle of the panel's child
 *  list is a Preact diff trap — the anchor for the following sibling is
 *  computed from a placeholder that is not a DOM node, and a component whose
 *  children are unchanged walks its own children looking for that anchor — so
 *  the unstarted case gets an empty track and an explicit label instead of a
 *  missing block. It also stops the panel jumping when preparation completes. */
function ProgressBlock({ finished, requested, completion, preparing }) {
  const pct = completion === null ? null : (completion * 100).toFixed(1);
  return html`
    <div class="instrument-progress" role="img"
      aria-label=${completion === null
        ? preparing ? 'Repetition progress: resolving task membership; no denominator yet.' : 'No task membership was recorded; repetition progress is unavailable.'
        : `${finished} of ${requested} repetitions finished (run-wide)`}>
      <span class="instrument-label">Repetitions finished</span>
      <span class="progress-figures">
        ${completion === null
          ? html`<span class="progress-preparing">${preparing ? 'Resolving task membership…' : 'No task membership recorded'}</span>`
          : html`
              <strong class="num">${finished}</strong>
              <span class="progress-of num">/ ${requested}</span>
              <span class="progress-pct num">${pct}%</span>
            `}
      </span>
      <span class="progress-track">
        <span class="progress-fill" style=${`width:${pct ?? 0}%`}></span>
      </span>
    </div>
  `;
}

export function AggregateHeader({ snap }) {
  // Aggregates and status axes come from the latest of (streamed run
  // summary, snapshot) — a continuously connected viewer's counts move with
  // the stream, never freeze at the snapshot.
  const summary = runSummary.value;
  const agg = summary?.aggregates ?? snap.aggregates ?? {};
  const ents = entities.value;
  const execStatus = effectiveExecution(snap, ents, summary);
  const admission = effectiveAdmission(snap, ents, summary);
  const seal = summary?.seal ?? snap.seal;
  const cancellation = summary?.cancellation ?? snap.cancellation;
  const release = summary?.release ?? snap.release;
  const requested = agg.requested_repetitions ?? 0;
  const notAdmitted = agg.not_admitted_repetitions ?? 0;
  const harness = agg.harness_fault ?? 0;
  const profiles = new Set();
  for (const t of snap.repetitions ?? []) profiles.add(t.repetition?.endpoint_profile_id);
  for (const la of snap.live_trials ?? []) profiles.add(la.trial?.repetition?.endpoint_profile_id);
  profiles.delete(undefined);

  const preparing = execStatus === 'preparing';
  // The report axis is the store's reducer-precedence fold: snapshot base,
  // streamed report_finalized/report_unavailable rows, and the coalesced
  // summary — a streamed publication surfaces ahead of the next summary,
  // and a failed final fetch never erases an established identity.
  const report = finalReport.value;
  const finalReportChip = report.status === 'available'
    ? chip({ icon: '✓', label: `Available (generation ${report.generation})`, tone: 'ok' }, 'Final report')
    : report.status === 'stale'
      ? chip({ icon: '⚠', label: `Stale — verified generation ${report.generation} predates the latest closed lineage`, tone: 'warn' }, 'Final report')
      : report.status === 'unavailable'
        ? chip({ icon: '⚠', label: `Unavailable${report.reason?.code ? ` (${report.reason.code})` : ''} — live rows retained`, tone: 'fail' }, 'Final report')
        : chip({ icon: '◌', label: 'Pending', tone: 'muted' }, 'Final report');

  const execMeta = EXECUTION_META[execStatus] ?? { icon: '?', label: execStatus, tone: 'muted' };
  const finished = agg.finished_repetitions ?? 0;
  const completion = !preparing && requested > 0 ? finished / requested : null;

  return html`
    <section class="panel agg-header" aria-label="Run aggregates">
      <div class="instrument" key="instrument">
        <div class="instrument-top">
          <div class="instrument-state" key="state">
            <span class=${`state-dot tone-${execMeta.tone}`} aria-hidden="true"></span>
            <span class="state-text">
              <span class="instrument-label">Run status</span>
              <span class="state-word">${execMeta.label.split(' ')[0]}</span>
              <span class="state-detail">
                ${execStatus === 'unresolved'
                  ? 'No terminal receipt for this run'
                  : execStatus === 'running'
                    ? 'Evaluation in progress'
                    : execStatus === 'finished'
                      ? 'Execution ended; see delivery status below'
                      : execStatus === 'finalizing'
                        ? 'Reconciling evidence and final results'
                        : 'Preparing the evaluation'}
              </span>
            </span>
          </div>
          <${ProgressBlock} key="progress" finished=${finished} requested=${requested} completion=${completion} preparing=${preparing} />
          <div class="stat-row counts-line" data-testid="counts-line">
            <span class="population-label">Run-wide activity</span>
            ${requested === 0
              ? html`<span class="preparing-counts">${preparing ? 'Resolving task membership' : 'No task membership recorded'}</span>`
              : html`
                  <span class="stat"><span class="stat-label">active trials</span><strong class="num">${agg.active_trials ?? '—'}</strong></span>
                  <span class="stat"><span class="stat-label">pending repetitions</span><strong class="num">${agg.pending_repetitions ?? '—'}</strong></span>
                  <span class="stat"><span class="stat-label">retry trials</span><strong class="num">${agg.retry_trials ?? '—'}</strong></span>
                  ${notAdmitted > 0 ? html`<span class="stat"><span class="stat-label">not-admitted repetitions</span><strong class="num">${notAdmitted}</strong></span>` : null}`}
          </div>
          <${ScoreLine} key="score" agg=${agg} finalReport=${report} preparing=${preparing} />
        </div>

        ${preparing && requested === 0
          ? html`<p class="preparing-note" key="preparing">
              <strong>Resolving task membership</strong> — preparation is in progress; the fixed
              requested-repetitions denominator appears once membership is seeded.
            </p>`
          : html`
              <${CompositionBar} key="composition" agg=${agg} requested=${requested} />`}
      </div>

      ${harness > 0
        ? html`<p class="integrity-warning" role="alert" key="integrity">
            ⛔ Harness fault: ${harness} trial${harness === 1 ? '' : 's'} terminal by a harness
            invariant break — treat this run's scores as needing integrity review.
          </p>`
        : null}

      <div class="status-line" data-testid="status-line" key="status">
        ${chip(EXECUTION_META[execStatus] ?? { icon: '?', label: execStatus, tone: 'muted' }, 'Execution')}
        ${chip(ADMISSION_META[admission.status] ?? { icon: '?', label: admission.status, tone: 'muted' }, 'Admission', admission.detail)}
        ${chip(SEAL_META[seal] ?? { icon: '?', label: seal, tone: 'muted' }, 'Results')}
        ${cancellation && cancellation !== 'not_requested' && CANCELLATION_META[cancellation]
          ? chip(CANCELLATION_META[cancellation], 'Cancellation')
          : null}
        ${release && release !== 'unknown' && RELEASE_META[release]
          ? chip(RELEASE_META[release], 'Release')
          : null}
        ${finalReportChip}
        <span class="status-chip tone-muted">
          ${profiles.size} profile${profiles.size === 1 ? '' : 's'} observed${typeof snap.admission_concurrency === 'number' ? ` · admission concurrency ${snap.admission_concurrency}` : ''}
        </span>
      </div>
      ${gaps.value.length > 0
        ? html`<div class="gap-strip" role="status">
            ${gaps.value.map((g) => html`<p key=${gapText(g)}><span aria-hidden="true">⚠</span> ${gapText(g)}</p>`)}
          </div>`
        : null}
      ${gapsEvicted.value > 0
        ? html`<p class="unprojected-note" data-testid="unprojected-note" role="status">
            ${gapsEvicted.value} earlier per-event gap notice${gapsEvicted.value === 1 ? '' : 's'}
            ${' '}evicted from the bounded view — the coalesced loss totals above stay current, and a
            reconnect restores the projector's full record.
          </p>`
        : null}
      ${(snap.unprojected_lifecycle_records ?? []).length > 0
        ? html`<p class="unprojected-note" data-testid="unprojected-note">
            ${snap.unprojected_lifecycle_records.length} committed lifecycle record${snap.unprojected_lifecycle_records.length === 1 ? '' : 's'} not yet
            projected (${[...new Set(snap.unprojected_lifecycle_records.map((r) => r.record_kind))].join(', ')}) — retained visibly, not dropped.
          </p>`
        : null}
      ${entityEvictions.value > 0
        ? html`<p class="unprojected-note" data-testid="unprojected-note" role="status">
            ${entityEvictions.value} streamed entity row${entityEvictions.value === 1 ? '' : 's'} evicted from the
            bounded client store — the server projection stays complete; a reconnect restores them.
          </p>`
        : null}
      ${guardEvictions.value > 0
        ? html`<p class="unprojected-note" data-testid="unprojected-note" role="status">
            ${guardEvictions.value} dedupe guard${guardEvictions.value === 1 ? '' : 's'} evicted past the bounded
            client retention — a redelivered fact past the bound re-applies as new; a reconnect restores full
            dedupe state.
          </p>`
        : null}
    </section>
  `;
}

export function EmptyState() {
  const conn = connection.value;
  if (conn === 'connecting' || conn === 'catching_up') {
    return html`<section class="panel">Connecting to the run's observation surface…</section>`;
  }
  return html`
    <section class="panel overview-empty">
      <h2>Run overview</h2>
      <p>
        ${conn === 'offline_artifact'
          ? 'Offline artifact: no snapshot has been loaded.'
          : 'No observation snapshot is available for this view.'}
      </p>
      ${fixtureState.value === 'error'
        ? html`<p class="tone-fail">Sample fixture failed to load: ${fixtureError.value}</p>`
        : null}
      <p>
        <button type="button" disabled=${fixtureState.value === 'loading'} onClick=${() => loadSampleFixture()}>
          ${fixtureState.value === 'loading' ? 'Loading sample fixture…' : 'View bundled sample fixture'}
        </button>
      </p>
      <p class="fine-print">
        Loads ./fixtures/sample-snapshot.json and ./fixtures/sample-events.jsonl from this static
        bundle through the observation store — sample data, not a live run.
      </p>
    </section>
  `;
}

export function Overview({ showTasks }) {
  const snap = snapshot.value;
  if (!snap) return html`<${EmptyState} />`;
  return html`
    <${AggregateHeader} snap=${snap} />
    ${showTasks ? null : html`<${ExecutionRibbon} />`}
    <${TaskTable} expanded=${!!showTasks} />
  `;
}

// -- Evidence view (run level) ------------------------------------------------
//
// The finalization handoff surface: the report identity (generation /
// manifest digest / publication authority), the handoff axes as separate
// facts (execution-ended, admission, cancellation, results-sealed,
// resources-released, report-ready are independent — never one merged
// "done"), and the reconciliation contract — a completed live row stays
// until the authoritative final row replaces it under the same run
// identity; a failed final fetch reads "Final evidence unavailable" and
// nothing vanishes. Per-trial paged payload reads live in the trial
// workbench's Verification tab; this view states the evidence permission
// and points there.

function axisRow(label, value, note = null) {
  return html`<div class="axis-row">
    <dt>${label}</dt>
    <dd>${value}${note ? html` <span class="muted">— ${note}</span>` : null}</dd>
  </div>`;
}

export function EvidenceView() {
  const snap = snapshot.value;
  if (!snap) {
    return html`<section class="panel evidence-view">
      <h2>Evidence</h2>
      <p class="muted">No observation snapshot is loaded — the run-level evidence surface renders once a run is loaded.</p>
    </section>`;
  }
  const summary = runSummary.value;
  const ents = entities.value;
  const report = finalReport.value;
  const caps = snap.capabilities ?? {};
  const execution = effectiveExecution(snap, ents, summary);
  const admission = effectiveAdmission(snap, ents, summary);
  const cancellation = summary?.cancellation ?? snap.cancellation;
  const seal = summary?.seal ?? snap.seal;
  const release = summary?.release ?? snap.release;
  const trajectoryCap = caps.final_trajectory;
  const reportCap = caps.final_report;
  const agg = summary?.aggregates ?? snap.aggregates ?? {};

  return html`<section class="panel evidence-view" aria-label="Evidence">
    <h2>Final evidence</h2>
    <div class="report-identity" data-testid="evidence-report-identity">
      ${report.status === 'available'
        ? html`<dl class="fact-list">
            ${axisRow('Final report', html`<span class="num">generation ${report.generation}</span>`)}
            ${axisRow('Report manifest SHA-256', html`<code class="mono">${report.sha256}</code>`)}
            ${axisRow('Authority', 'report publication (validated artifact)')}
          </dl>`
        : report.status === 'stale'
          ? html`<dl class="fact-list">
              ${axisRow('Final report', html`Stale — verified generation <span class="num">${report.generation}</span> covers journal lineage ${report.covered_journal_generation}; lineage ${report.latest_journal_generation} has not published`)}
              ${axisRow('Report manifest SHA-256', html`<code class="mono">${report.sha256}</code>`)}
              ${axisRow('Authority', 'verified artifact — NOT the current final report')}
            </dl>`
          : report.status === 'unavailable'
            ? html`<p class="integrity-warning" role="alert">
                Final evidence unavailable${report.reason?.code ? ` (${report.reason.code})` : ''}${report.reason?.detail ? ` — ${report.reason.detail}` : ''}.
                The live rows are retained, never vanished; a later verified publication reconciles this state.
              </p>`
            : html`<p class="muted">
                Final report: pending${reportCap?.reason?.code ? ` (${reportCap.reason.code})` : ''} — every total below is a provisional live row until the report authority seals it.
              </p>`}
    </div>
    <h2>Finalization handoff</h2>
    <dl class="fact-list" data-testid="evidence-handoff">
      ${axisRow('Execution', EXECUTION_META[execution]?.label ?? execution,
        execution === 'finalizing' ? 'execution may have ended; evidence/report work continues' : null)}
      ${axisRow('Admission', admission.status, admission.detail)}
      ${axisRow('Cancellation',
        cancellation === 'not_requested' ? 'not requested' : (CANCELLATION_META[cancellation]?.label ?? cancellation),
        cancellation === 'requested' ? 'requested is not proved' : null)}
      ${axisRow('Results seal', SEAL_META[seal]?.label ?? seal)}
      ${axisRow('Resource release', RELEASE_META[release]?.label ?? 'unknown',
        'finished is not a synonym for resources released')}
      ${axisRow('Final report', report.status)}
    </dl>
    <p class="muted">
      Journal-closed, report-ready, results-sealed, and resources-released are separate updates.
      Public-report delivery is a separate explicit disclosure operation this local viewer does not
      track.
    </p>
    <h2>Reconciliation</h2>
    <div data-testid="evidence-reconciliation">
      ${report.status === 'available'
        ? html`<p>
            The authoritative final report (generation <span class="num">${report.generation}</span>)
            replaces the completed live rows under the same run identity. Provisional totals stay
            visible as provisional — a discrepancy with the report reconciles to the report, never
            hidden by animation.
          </p>`
        : report.status === 'stale'
          ? html`<p>
              The verified generation <span class="num">${report.generation}</span> report stays
              viewable, but it predates the latest closed journal lineage — the completed live rows
              are NOT replaced and nothing here reads as the current final authority until the newer
              lineage publishes.
            </p>`
          : report.status === 'unavailable'
            ? html`<p>
                Final evidence unavailable — the completed live rows stay exactly as observed; they
                are not erased and not presented as final.
              </p>`
            : html`<p>
                No final report yet — the rows on this surface are the projection's live rows, all
                provisional.
              </p>`}
      <p class="muted">
        Provisional population: ${agg.scored ?? 0} scored of ${agg.requested_repetitions ?? 0} requested
        repetitions · ${agg.tasks_with_scored_coverage ?? 0} tasks with scored coverage
        ${typeof agg.pass_at_1 === 'number'
          ? html` · pass@1 ${(agg.pass_at_1 * 100).toFixed(1)}% (${report.status === 'available' ? 'final report' : 'provisional'})`
          : ''}.
      </p>
    </div>
    <h2>Evidence permission</h2>
    <p class="muted" data-testid="evidence-permission">
      ${snap.run?.deployment != null
        ? `Producer-attested trajectory evidence (the detached package is digest re-verified at serve): ${trajectoryCap?.status ?? 'unknown'}`
        : `Validated trajectory evidence: ${trajectoryCap?.status ?? 'unknown'}`}${trajectoryCap?.reason?.code ? ` (${trajectoryCap.reason.code})` : ''}.
      Per-trial paged payload reads live in the trial workbench's Verification tab on explicit
      expansion; the permissioned route serves the run owner's validated content and never renders
      producer-redacted payloads raw.
    </p>
  </section>`;
}

// -- Compare view (run level) -------------------------------------------------
//
// The metrics-as-rows comparison surface. Verdicts delegate to
// `aiperf eval compare` semantics — the browser never invents score rules —
// and this observation surface has no compare read route, so baseline
// resolution, deltas and verdicts are not served to the browser.
// What renders today is real: this run's canonical metric rows from the
// projection (never recomputed in the browser), the explicit pinned
// baseline control (a newer run is never silently chosen), and the honest
// unmatched-rows contract.

/** The explicitly pinned baseline reference, or null. Session-local and
 *  user-driven only — pinning is always a deliberate act. */
const pinnedBaseline = signal(null);

/** One canonical metric row for the current run: [label, display value,
 *  isCoverage]. Values come from the projection's aggregates verbatim. */
function compareRows(agg, report) {
  const rows = [
    ['Requested repetitions (fixed denominator)', agg.requested_repetitions ?? 0, false],
    ['Finished repetitions', agg.finished_repetitions ?? 0, false],
    ['Active trials (started, not terminal)', agg.active_trials ?? 0, false],
    ['Pending repetitions', agg.pending_repetitions ?? 0, false],
    ['Not admitted (profile aborted)', agg.not_admitted_repetitions ?? 0, false],
    ['Retry trials (reliability; never score-denominator inflation)', agg.retry_trials ?? 0, false],
    ['Scored', agg.scored ?? 0, false],
    ['Excluded', agg.excluded ?? 0, false],
    ['Unscored', agg.unscored ?? 0, false],
    ['Infrastructure failed', agg.infrastructure_failed ?? 0, false],
    ['Harness fault', agg.harness_fault ?? 0, false],
  ];
  const cov = agg.scoring_coverage ?? { known: 0, unknown: 0 };
  const covered = (cov.known ?? 0) + (cov.unknown ?? 0);
  rows.push([
    'Scoring coverage',
    `${cov.known ?? 0} of ${covered} requested repetitions scored`,
    true,
  ]);
  rows.push(['Tasks with scored coverage', agg.tasks_with_scored_coverage ?? 0, true]);
  const authority = report.status === 'available' ? `final report generation ${report.generation}` : 'provisional';
  if ((agg.tasks_with_scored_coverage ?? 0) === 0) {
    rows.push(['pass@1', 'No scored coverage', false]);
  } else if (typeof agg.pass_at_1 === 'number') {
    rows.push(['pass@1 (task-level estimator)', `${(agg.pass_at_1 * 100).toFixed(1)}% · ${authority}`, false]);
  } else {
    rows.push(['pass@1 (task-level estimator)', 'not pooled — per-authority estimates below', false]);
  }
  for (const [auth, value] of Object.entries(agg.pass_at_1_by_authority ?? {}).sort()) {
    rows.push([`pass@1 · ${auth}`, `${(value * 100).toFixed(1)}% · ${authority}`, false]);
  }
  const tokens = agg.token_usage ?? {};
  rows.push([
    'Token usage (provider-reported)',
    `prompt ${tokens.prompt_tokens ?? 0} (cached ${tokens.cached_prompt_tokens ?? 0}) · completion ${tokens.completion_tokens ?? 0} · ${tokens.calls_known ?? 0} known + ${tokens.calls_unknown ?? 0} unknown calls`,
    false,
  ]);
  return rows;
}

export function CompareView() {
  const snap = snapshot.value;
  const draft = useSignal('');
  if (!snap) {
    return html`<section class="panel compare-view">
      <h2>Compare</h2>
      <p class="muted">No observation snapshot is loaded — the comparison surface renders once a run is loaded.</p>
    </section>`;
  }
  const summary = runSummary.value;
  const agg = summary?.aggregates ?? snap.aggregates ?? {};
  const report = finalReport.value;
  const rows = compareRows(agg, report);
  const pinned = pinnedBaseline.value;

  return html`<section class="panel compare-view" aria-label="Compare">
    <h2>Compare</h2>
    <p class="muted" data-testid="compare-capability">
      Verdicts delegate to <code class="mono">aiperf eval compare</code> semantics — the browser
      never invents score rules. This observation surface has no compare read route: baseline
      resolution, deltas, coverage deltas and verdicts are not served to the browser; use
      <code class="mono">aiperf eval compare</code>.
    </p>
    <div class="compare-baseline" data-testid="compare-baseline">
      ${pinned === null
        ? html`<p>No baseline pinned — baselines are explicit and pinned; a newer run is never silently chosen.</p>`
        : html`<p>
            Baseline pinned: <code class="mono">${pinned}</code>${' '}
            <span class="muted">(pinned explicitly; not resolved in this view)</span>${' '}
            <button type="button" class="link-button" onClick=${() => { pinnedBaseline.value = null; }}>
              Unpin
            </button>
          </p>`}
      <p>
        <input
          type="text"
          class="compare-baseline-input"
          placeholder="baseline run reference"
          aria-label="Baseline run reference"
          value=${draft.value}
          onInput=${(e) => { draft.value = e.currentTarget.value; }}
        />${' '}
        <button
          type="button"
          class="link-button"
          disabled=${draft.value.trim().length === 0}
          onClick=${() => {
            pinnedBaseline.value = draft.value.trim();
            draft.value = '';
          }}
        >
          Pin baseline
        </button>
      </p>
    </div>
    <table class="compare-table" data-testid="compare-rows">
      <thead>
        <tr>
          <th>Metric</th>
          <th>This run</th>
          <th>Baseline</th>
          <th>Δ value</th>
          <th>Δ coverage</th>
          <th>Verdict</th>
        </tr>
      </thead>
      <tbody>
        ${rows.map(
          ([label, value, isCoverage]) => html`<tr key=${label}>
            <td>${label}</td>
            <td class="num">${value}</td>
            <td class="num muted" title="no resolved baseline">—</td>
            <td class="num muted" title=${isCoverage ? 'coverage moves in the coverage column, never here' : 'needs a resolved baseline'}>
              —
            </td>
            <td class="num muted" title="coverage deltas are separate; needs a resolved baseline">—</td>
            <td class="muted" title="verdicts delegate to aiperf eval compare">—</td>
          </tr>`,
        )}
      </tbody>
    </table>
    <p class="muted">
      <button
        type="button"
        class="link-button"
        disabled
        title="Regression-first ordering needs a pinned baseline's compare data, which this view does not serve"
        data-testid="compare-regression-order"
      >
        Regression-first task ordering
      </button>${' '}
      <span class="muted">orders task rows by regression once a pinned baseline resolves.</span>
    </p>
    <div class="compare-unmatched" data-testid="compare-unmatched">
      <h2>Unmatched and incompatible rows</h2>
      <p class="muted">
        Rows that do not match across arms — task identity, repetition, dataset lock, agent/action
        policy, grading metric/predicate, authority, runtime/budget policy — say why here; they
        never disappear. Grading identity and authority are labelled from each arm's report
        metadata, never assumed checked by the compare gate. No baseline is pinned, so no rows are
        matched or unmatched yet.
      </p>
    </div>
  </section>`;
}
