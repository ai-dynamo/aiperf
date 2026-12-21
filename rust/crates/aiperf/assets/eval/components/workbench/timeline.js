// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Timeline tab: model/tool/verification/lifecycle spans for one trial.
 *
 * Semantics per spec: overlapping spans are allowed (concurrent work is not
 * packed onto one lane); instant observations render as markers and never
 * acquire invented durations; the sum of spans is work-time, never labelled
 * wall-time; derived placements (receipt time minus reported latency) are
 * labelled as derived. The follow-time state machine is independent of
 * transcript follow: panning or zooming pauses it, the toggle resumes it.
 * Every bar is keyboard-focusable with a full text label, and a table
 * equivalent is one toggle away.
 */

import { html } from 'htm/preact';
import { useEffect } from 'preact/hooks';
import { useSignal } from '@preact/signals';
import {
  discardedScopeBounds,
  entities,
  followFrozenNs,
  followTime,
  pauseTimeFollow,
  resumeTimeFollow,
  selection,
  snapshot,
  trialPaging,
} from '../../lib/store.js';
import { trialLog } from './observation-log.js';
import { observerNowNs } from './clock.js';
import { pushWorkbenchUrl } from './deeplink.js';
import {
  trialLiveSummary,
  trialSnapshotAgentSeal,
  trialSnapshotTerminal,
  buildTimeline,
  collectTrialEntities,
  foldSpanEntities,
  formatClockNs,
  formatDurationNs,
} from './derive.js';

const LANE_ORDER = ['trial', 'sessions', 'stage', 'lifecycle', 'calls', 'tools', 'verification'];
const LANE_LABELS = {
  trial: 'Trial',
  sessions: 'Sessions',
  stage: 'Stages',
  lifecycle: 'Lifecycle',
  calls: 'Model calls',
  tools: 'Tools',
  verification: 'Verification',
};
const PAN_FRACTION = 0.25;

const PLACEMENT_LABELS = {
  producer: 'producer timing',
  receipt: 'receipt-anchored',
  mixed: 'mixed clocks (duration not shown)',
  derived: 'derived (receipt − latency)',
};

/** One focusable bar or marker; Enter/Space selects its entity. Span-entity
 *  rows select their ENTITY (selectId) so the tree, transcript and timing
 *  pane share one identity; observation-log rows select their own row id. */
function SpanMark({ row, winStart, winEnd, selectedId, onSelect }) {
  const span = winEnd - winStart;
  const pct = (t) => Math.max(0, Math.min(100, ((t - winStart) / span) * 100));
  const selectId = row.selectId ?? row.id;
  let label;
  if (row.kind !== 'span') {
    label = `${row.label} at ${formatClockNs(row.atNs)}`;
  } else if (row.boundLost) {
    // Never a return to running on lost proof: the scope end was observed
    // and then its bound was discarded by retention, so the end is UNKNOWN
    // — the bar's extent is the latest observation, never a duration claim.
    label = `${row.label}: started ${formatClockNs(row.startNs)} — ended — scope-end bound no longer retained (${row.boundLabel}); end time and duration unknown`;
  } else if (row.unobserved) {
    // Never a fake duration: the bar ends at the scope bound that closed any
    // chance of a settle, and says so.
    label = `${row.label}: started ${formatClockNs(row.startNs)} — settlement not observed (bounded by ${row.boundLabel} at ${formatClockNs(row.endNs)}); duration unknown`;
  } else if (row.placement === 'mixed') {
    label = `${row.label}: ${formatClockNs(row.startNs)} → ${formatClockNs(row.endNs)} — producer start against a receipt-time end; duration not shown (different clocks)`;
  } else {
    const placement = row.derived
      ? ' — derived placement'
      : row.placement === 'producer'
        ? ' — producer timing'
        : row.placement === 'receipt'
          ? ' — receipt-anchored'
          : '';
    label = `${row.label}: ${formatClockNs(row.startNs)} → ${row.ongoing ? 'ongoing' : formatClockNs(row.endNs)} (${formatDurationNs(row.endNs - row.startNs)})${placement}`;
  }
  const activate = () => onSelect(selectId);
  if (row.kind === 'span') {
    const left = pct(row.startNs);
    const width = Math.max(0.5, pct(row.endNs) - left);
    return html`
      <div
        role="button"
        tabindex="0"
        class=${`tl-span${row.derived ? ' derived' : ''}${row.ongoing ? ' ongoing' : ''}${row.unobserved ? ' unobserved' : ''}${row.boundLost ? ' bound-lost' : ''}${selectedId === selectId ? ' selected' : ''}`}
        style=${{ left: `${left}%`, width: `${width}%` }}
        aria-label=${label}
        title=${label}
        onClick=${activate}
        onKeyDown=${(event) => {
          if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            activate();
          }
        }}
      ></div>
    `;
  }
  const left = pct(row.atNs);
  return html`
    <div
      role="button"
      tabindex="0"
      class=${`tl-marker${selectedId === selectId ? ' selected' : ''}`}
      style=${{ left: `${left}%` }}
      aria-label=${label}
      title=${label}
      onClick=${activate}
      onKeyDown=${(event) => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault();
          activate();
        }
      }}
    ></div>
  `;
}

/** The timeline tab. */
export function TimelineTab({ trialKey }) {
  const { rows: logRows } = trialLog(trialKey);
  const snap = snapshot.value;
  const liveSummary = trialLiveSummary(snap, trialKey);
  // The fetched trial pages are the current generation's (the store binds
  // pages to the snapshot generation at write time): a trial beyond the
  // live-row cap AND the first page carries its seal or terminal only
  // there — and once that row evicts past the page bound, only the store's
  // retained scope-end record still carries it.
  const fetchedTrialRows = trialPaging.value.extraRows;
  const retainedScopeEnd = trialPaging.value.retainedScopeEnds?.get(trialKey) ?? null;
  // The discarded-bound marker is consulted last of all: a scope end
  // observed and then discarded by retention or a snapshot reset degrades
  // the spans to the explicit unknown state, never back to running.
  const discardedScopeBound = discardedScopeBounds.value.get(trialKey) ?? null;
  // Same precedence as the header's currentStage: a live summary wins; the
  // finished trial row is consulted only when the trial is not listed live.
  const snapshotFinished = trialSnapshotTerminal(
    snap,
    trialKey,
    fetchedTrialRows,
    retainedScopeEnd,
    discardedScopeBound,
  );
  // The snapshot's projected agent-stage seal stands in when the seal
  // envelope never streamed to this client (a same-epoch reconnect's fresh
  // log keeps the earlier starts but not the seal) — open native spans
  // close at the seal; verification-stage state stays open.
  const snapshotAgentSeal = trialSnapshotAgentSeal(
    snap,
    trialKey,
    fetchedTrialRows,
    retainedScopeEnd,
    discardedScopeBound,
  );
  const following = followTime.value;
  const showTable = useSignal(false);
  // Ticking clock drives both the follow-time window edge and ongoing spans.
  const tick = useSignal(Date.now());
  // Manual window (ns), used only while not following time.
  const manualWindow = useSignal(null);
  // The observer-clock instant follow-time was paused at lives in the store
  // (followFrozenNs): a remount while paused freezes ongoing spans at the
  // SAME instant instead of losing the pause or re-anchoring to now.
  const frozenNow = followFrozenNs;

  useEffect(() => {
    if (!following) return undefined;
    const timer = setInterval(() => {
      tick.value = Date.now();
    }, 1000);
    return () => clearInterval(timer);
  }, [following]);

  // Subscribe to the ticking clock so the follow window re-renders.
  void tick.value;
  const nowNanos = following ? observerNowNs() : (frozenNow.value ?? observerNowNs());
  // The span fold is seeded with the store's latest-per-key rows so an
  // entity whose earlier facts the bounded log evicted still renders (with
  // its start honestly unknown), never vanishing mid-view.
  const collected = collectTrialEntities(entities.value, trialKey);
  const spanFold = foldSpanEntities(
    logRows,
    trialKey,
    [...collected.sessions, ...collected.modelCalls, ...collected.toolInvocations],
    discardedScopeBounds.value,
  );
  const { rows, notes } = buildTimeline({
    trialKey,
    logRows,
    liveSummary,
    snapshotFinished,
    snapshotAgentSeal,
    streamBoundary: snap?.stream_boundary ?? null,
    snapshotJournal: snap?.journal ?? null,
    nowNanos,
    spanFold,
  });

  // Window bounds: from the earliest observed time to the latest (or now
  // while following). Padded so edge markers stay visible.
  let minNs = null;
  let maxNs = null;
  for (const row of rows) {
    const start = row.kind === 'span' ? row.startNs : row.atNs;
    const end = row.kind === 'span' ? row.endNs : row.atNs;
    if (typeof start === 'number') minNs = minNs === null ? start : Math.min(minNs, start);
    if (typeof end === 'number') maxNs = maxNs === null ? end : Math.max(maxNs, end);
  }
  if (nowNanos !== null) maxNs = maxNs === null ? nowNanos : Math.max(maxNs, nowNanos);

  let winStart;
  let winEnd;
  if (!following && manualWindow.value) {
    ({ start: winStart, end: winEnd } = manualWindow.value);
  } else if (minNs !== null && maxNs !== null) {
    const pad = Math.max((maxNs - minNs) * 0.05, 1_000_000_000);
    winStart = minNs - pad;
    winEnd = maxNs + pad;
  } else {
    winStart = 0;
    winEnd = 1;
  }

  const pauseFollow = (nextWindow) => {
    pauseTimeFollow(observerNowNs()); // the first freeze wins while paused
    manualWindow.value = nextWindow;
  };
  const pan = (direction) => {
    const span = winEnd - winStart;
    const delta = span * PAN_FRACTION * direction;
    pauseFollow({ start: winStart + delta, end: winEnd + delta });
  };
  const zoom = (factor) => {
    const center = (winStart + winEnd) / 2;
    const half = ((winEnd - winStart) / 2) * factor;
    pauseFollow({ start: center - half, end: center + half });
  };
  const resumeFollow = () => {
    manualWindow.value = null;
    resumeTimeFollow();
  };

  const selectRow = (id) => {
    selection.value = { ...selection.value, eventId: id };
    pushWorkbenchUrl();
  };

  const lanes = LANE_ORDER.map((lane) => ({
    lane,
    rows: rows.filter((r) => r.lane === lane),
  })).filter((l) => l.rows.length > 0);
  const selectedId = selection.value.eventId;

  return html`
    <div class="timeline-tab">
      <div class="timeline-controls">
        <button
          type="button"
          aria-pressed=${following}
          onClick=${() => {
            if (following) {
              pauseTimeFollow(observerNowNs());
            } else {
              resumeFollow();
            }
          }}
        >
          Follow time: ${following ? 'on' : 'off'}
        </button>
        <button type="button" onClick=${() => pan(-1)} aria-label="Pan earlier">←</button>
        <button type="button" onClick=${() => pan(1)} aria-label="Pan later">→</button>
        <button type="button" onClick=${() => zoom(0.5)} aria-label="Zoom in">+</button>
        <button type="button" onClick=${() => zoom(2)} aria-label="Zoom out">−</button>
        <button
          type="button"
          aria-pressed=${showTable.value}
          onClick=${() => {
            showTable.value = !showTable.value;
          }}
        >
          ${showTable.value ? 'View as chart' : 'View as table'}
        </button>
      </div>
      ${rows.length === 0
        ? html`<p class="muted">No timing observations for this trial yet.</p>`
        : showTable.value
          ? html`<table class="tl-table">
              <caption>Timeline spans and markers (table equivalent)</caption>
              <thead>
                <tr><th>Lane</th><th>Label</th><th>Start</th><th>End</th><th>Duration</th><th>Placement</th></tr>
              </thead>
              <tbody>
                ${rows.map(
                  (row) => html`<tr key=${row.id}>
                    <td>${LANE_LABELS[row.lane] ?? row.lane}</td>
                    <td>${row.label}</td>
                    <td class="num">${formatClockNs(row.kind === 'span' ? row.startNs : row.atNs) ?? '—'}</td>
                    <td class="num">
                      ${row.kind !== 'span'
                        ? 'marker'
                        : row.boundLost
                          ? 'unknown (bound discarded)'
                          : row.unobserved
                            ? 'not observed'
                            : row.ongoing
                              ? 'ongoing'
                              : (formatClockNs(row.endNs) ?? '—')}
                    </td>
                    <td class="num">
                      ${row.kind === 'span' && !row.unobserved && !row.boundLost && row.placement !== 'mixed'
                        ? (formatDurationNs(row.endNs - row.startNs) ?? '—')
                        : '—'}
                    </td>
                    <td>
                      ${row.boundLost
                        ? `ended — bound no longer retained (${row.boundLabel})`
                        : row.unobserved
                          ? `settlement not observed — bounded by ${row.boundLabel}`
                          : (PLACEMENT_LABELS[row.placement] ?? (row.derived ? PLACEMENT_LABELS.derived : 'observed'))}
                    </td>
                  </tr>`,
                )}
              </tbody>
            </table>`
          : html`<div class="tl-chart" role="group" aria-label="Trial timeline">
              ${lanes.map(
                ({ lane, rows: laneRows }) => html`<div class="tl-lane" key=${lane}>
                  <span class="tl-lane-label">${LANE_LABELS[lane] ?? lane}</span>
                  <div class="tl-lane-track">
                    ${laneRows.map(
                      (row) => html`<${SpanMark}
                        key=${row.id}
                        row=${row}
                        winStart=${winStart}
                        winEnd=${winEnd}
                        selectedId=${selectedId}
                        onSelect=${selectRow}
                      />`,
                    )}
                  </div>
                </div>`,
              )}
              <div class="tl-axis">
                <span class="num">${formatClockNs(winStart)}</span>
                <span class="num">${following ? 'now (following)' : formatClockNs(winEnd)}</span>
              </div>
            </div>`}
      ${notes.map((note) => html`<p class="muted tl-note" key=${note}>${note}</p>`)}
    </div>
  `;
}
