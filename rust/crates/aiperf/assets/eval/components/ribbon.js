// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Execution ribbon: active and recently settled trials as lanes on a shared
 * time axis, with an accessible table equivalent of the same data.
 *
 * Data provenance — nothing is invented:
 * - trial starts come from the snapshot's live_trials (durable start) or
 *   a streamed trial_started observation;
 * - stage segments come from streamed trial_stage_changed observations; a
 *   span is drawn only between two known instants, and the span after the
 *   last known boundary reads as "running" only while the trial is
 *   genuinely non-terminal (no terminal classification observed);
 * - settled model calls come from streamed model_call_settled observations: a
 *   known latency draws a span, an absent latency draws an instant marker;
 * - terminal instants come from finished repetition rows / trial_finished.
 *
 * The store keeps only the latest revision per entity, so this module keeps
 * its own bounded per-trial observation log (fed by a signals effect over
 * the store's entity map) to reconstruct segment history. Facts are deduped
 * by the store's application order — receipt time is never a dedupe
 * boundary. The log is capped per trial and per run; per-trial overflow
 * marks the lane "earlier observations evicted" and run-wide eviction is
 * counted in the ribbon footer — eviction is visible, never silent. A
 * cumulative settled-call total is tracked separately from the retained
 * window so eviction never moves a displayed count backwards. A new
 * snapshot boundary resets the log, and the rebuilt log dedupes replayed
 * retained rows against the snapshot's transport boundary: a row at or
 * below `stream_boundary` is already counted in the snapshot's
 * settled_calls, so it replays as segment history but is never counted
 * again — a same-epoch resync never moves a displayed count without a
 * new call.
 */

import { html } from 'htm/preact';
import { useEffect, useState } from 'preact/hooks';
import { effect, signal } from '@preact/signals';
import {
  connection,
  entities,
  entityKey,
  followFrozenNs,
  followTime,
  membership,
  trialPaging,
  pauseTimeFollow,
  resumeTimeFollow,
  selection,
  snapshot,
} from '../lib/store.js';
import { observerNowNs } from './workbench/clock.js';
import { pushWorkbenchUrl } from './workbench/deeplink.js';

/** Timed lanes have three density steps; terminal-only records belong in the
 *  outcome field, not on an invented time span. No trial is silently capped. */
const LANE_H_COMFORTABLE = 36;
const LANE_H_COMPACT = 28;
const LANE_H_HAIRLINE = 4;
const BOARD_MAX_H = 360;
/** Bounded per-trial observation log (client-side segment history). */
const MAX_LOG_TRIALS = 512;
const MAX_LOG_ENTRIES = 256;
const AXIS_H = 24;
const PAD_L = 4;
const PAD_R = 10;
const MIN_WINDOW_MS = 5_000;
const MAX_WINDOW_MS = 86_400_000;

const WINDOW_OPTIONS = [
  { label: 'Last 1m', ms: 60_000 },
  { label: 'Last 5m', ms: 300_000 },
  { label: 'Last 15m', ms: 900_000 },
  { label: 'All observed', ms: null },
];

/** A run-scoped registry shared with the task table. Seed from the complete
 *  known membership, append newly observed profiles, never recolor survivors. */
const ENTITY_SLOTS = ['entity-0', 'entity-1', 'entity-2', 'entity-3'];
let profileRunId = null;
const profileSlots = new Map();
export function profileSlotOf(snap, lanes) {
  if (profileRunId !== snap?.run?.run_id) {
    profileRunId = snap?.run?.run_id;
    profileSlots.clear();
  }
  const ids = new Set([
    ...(membership.value?.repetitions ?? []).map((trial) => trial.endpoint_profile_id),
    ...(snap?.repetitions ?? []).map((row) => row.repetition?.endpoint_profile_id),
    ...trialPaging.value.extraRows.map((row) => row.repetition?.endpoint_profile_id),
    ...lanes.map((lane) => lane.profile),
  ]);
  for (const id of [...ids].filter((id) => typeof id === 'string').sort()) {
    if (!profileSlots.has(id)) profileSlots.set(id, ENTITY_SLOTS[profileSlots.size] ?? 'entity-other');
  }
  return (id) => profileSlots.get(id) ?? 'entity-other';
}

const STAGE_LABEL = {
  provision: 'Provision',
  agent: 'Agent',
  oracle: 'Oracle',
  freeze: 'Freeze',
  verify: 'Verify',
  teardown: 'Teardown',
};
const stageLabel = (stage) => STAGE_LABEL[stage] ?? stage ?? 'Unknown stage';

const NS_PER_MS = 1e6;
const nsToMs = (ns) => (typeof ns === 'number' && isFinite(ns) ? ns / NS_PER_MS : null);
const maxNs = (a, b) => {
  if (typeof a !== 'number') return typeof b === 'number' ? b : null;
  return typeof b === 'number' && b > a ? b : a;
};

function fmtClock(ms) {
  const d = new Date(ms);
  const pad = (n) => String(n).padStart(2, '0');
  return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

function fmtAgo(deltaMs) {
  if (deltaMs == null || !isFinite(deltaMs)) return '—';
  const s = Math.max(0, Math.round(deltaMs / 1000));
  if (s < 1) return 'just now';
  if (s < 60) return `${s}s ago`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ago`;
  const h = Math.floor(m / 60);
  if (h < 24) return `${h}h ago`;
  return `${Math.floor(h / 24)}d ago`;
}

/** Plain-language outcome: icon + label, never color alone. */
function outcomeMeta(classification) {
  if (!classification || typeof classification.kind !== 'string') {
    return { icon: '…', label: 'Outcome pending', tone: 'muted' };
  }
  switch (classification.kind) {
    case 'scored':
      return classification.passed
        ? { icon: '✓', label: 'Scored pass', tone: 'ok' }
        : { icon: '✗', label: 'Scored fail', tone: 'fail' };
    case 'excluded':
      return { icon: '⊘', label: 'Excluded', tone: 'muted' };
    case 'unscored':
      return { icon: '?', label: 'Unscored', tone: 'muted' };
    case 'infrastructure_failed':
      return { icon: '⚠', label: 'Infra failed', tone: 'fail' };
    case 'harness_fault':
      return { icon: '⛔', label: 'Harness fault', tone: 'fail' };
    default:
      return { icon: '?', label: classification.kind, tone: 'muted' };
  }
}

/** Score-authority label for retained terminal results. */
function authorityLabel(authority) {
  switch (authority) {
    case 'aiperf_verified':
      return 'AIPerf verified';
    case 'harbor_reported':
      return 'Harbor reported';
    case 'unverified_replay':
      return 'Unverified replay';
    default:
      return authority ?? null;
  }
}

/** Settled-call count, capability-qualified: when capture is unavailable
 *  (or the capability is absent from the map — the contract reads absent
 *  as unavailable/not_configured) a bare number would claim a count that
 *  was never captured, so the cell reads "unknown". Exported so the task
 *  table qualifies counts identically. */
export function settledCallsLabel(count, cap) {
  return cap?.status === 'available' ? String(count) : 'unknown';
}

/** The capability note behind an "unknown" settled-call label, or null
 *  when capture is available. */
export function settledCallsNote(cap) {
  if (cap?.status === 'available') return null;
  const status = cap?.status ?? 'unavailable';
  const code = cap?.reason?.code ?? 'not_configured';
  return `Settled-call capture: ${status} (${code}) — a count was never captured`;
}

/** Journal ordering with null = pre-stream (snapshot-sourced), which any
 *  streamed journal position supersedes within one epoch. */
function journalNewer(journal, prior) {
  if (!journal) return false;
  if (!prior) return true;
  if (journal.generation !== prior.generation) return journal.generation > prior.generation;
  return journal.seq > prior.seq;
}

/** Invert the store's trial entity key (profile/task…/rep/index). */
function parseTrialKey(key) {
  if (!key.startsWith('trial:')) return null;
  const parts = key.slice('trial:'.length).split('/');
  if (parts.length < 4) return null;
  const trialIndex = Number(parts[parts.length - 1]);
  const repetition = Number(parts[parts.length - 2]);
  if (!Number.isInteger(trialIndex) || !Number.isInteger(repetition)) return null;
  return {
    repetition: {
      endpoint_profile_id: parts[0],
      task_id: parts.slice(1, -2).join('/'),
      repetition_index: repetition,
    },
    trial_index: trialIndex,
  };
}

function trialKeyOf(trial, trialIndex) {
  return entityKey({ kind: 'trial', trial: { repetition: trial, trial_index: trialIndex } });
}

// -- Bounded per-trial observation log ------------------------------------

/** trialKey → { entries, lastAppliedSeq, truncated, touched, settledTotal }.
 *  settledTotal is cumulative across the whole retained lifetime and never
 *  shrinks when entries evict. */
const trialLog = new Map();
let lastSnapshotObj = null;
let logInstalled = false;
let logTick = 0;
/** Run-wide trial-log evictions, surfaced in the ribbon footer. The
 *  signal is WRITE-ONLY inside the feed effect (reading it there would
 *  subscribe the effect to its own output — a signals cycle). */
export const evictedTrialLogs = signal(0);
let evictedTrialTotal = 0;
/** Tombstones for evicted trial logs: key → the store appliedSeq at
 *  eviction. The store re-presents its latest row for a key on every change;
 *  without the tombstone an evicted lane's log would be re-created from
 *  stale state and flap against the bound on every store update. A genuinely
 *  new fact (newer appliedSeq) legitimately recreates the log. */
const evictedTrialSeq = new Map();
const EVICTED_SEQ_BOUND = 1024;

/** Evict the oldest-touched trial log past the run bound; the selected
 *  trial is protected while any other candidate remains. */
function evictOldestTrialLog() {
  const selectedTrial = selection.value.trialKey;
  let oldestKey = null;
  let oldestTick = Infinity;
  let selectedTick = Infinity;
  for (const [k, v] of trialLog) {
    if (k === selectedTrial) {
      selectedTick = v.touched;
      continue;
    }
    if (v.touched < oldestTick) {
      oldestTick = v.touched;
      oldestKey = k;
    }
  }
  if (oldestKey === null) {
    // Only the selected trial remains past the bound: bound wins.
    for (const [k, v] of trialLog) {
      if (v.touched < selectedTick) {
        selectedTick = v.touched;
        oldestKey = k;
      }
    }
  }
  if (oldestKey !== null) {
    const log = trialLog.get(oldestKey);
    trialLog.delete(oldestKey);
    if (evictedTrialSeq.size >= EVICTED_SEQ_BOUND) {
      const oldest = evictedTrialSeq.keys().next();
      if (!oldest.done) evictedTrialSeq.delete(oldest.value);
    }
    evictedTrialSeq.set(oldestKey, log?.lastAppliedSeq ?? -1);
    evictedTrialTotal += 1;
    evictedTrialLogs.value = evictedTrialTotal;
  }
}

function noteTrialEntry(key, entry) {
  let log = trialLog.get(key);
  if (!log) {
    // An evicted lane is not re-created by re-presented store state; only a
    // fact the store accepted after the eviction restarts its log.
    const tombstone = evictedTrialSeq.get(key);
    if (tombstone !== undefined && !(entry.appliedSeq > tombstone)) return;
    if (tombstone !== undefined) evictedTrialSeq.delete(key);
    log = { entries: [], lastAppliedSeq: -1, truncated: false, touched: 0, settledTotal: 0 };
    trialLog.set(key, log);
    if (trialLog.size > MAX_LOG_TRIALS) evictOldestTrialLog();
  }
  // Dedupe on the store's application order: a row is re-presented on every
  // store change but its appliedSeq changes only when a new fact was
  // accepted. Revisions are never compared across dimensions here.
  if (typeof entry.appliedSeq !== 'number' || entry.appliedSeq <= log.lastAppliedSeq) return;
  log.lastAppliedSeq = entry.appliedSeq;
  log.touched = ++logTick;
  const kind = entry.payload?.kind ?? 'unknown';
  log.entries.push({
    revision: entry.revision,
    kind,
    atNs: typeof entry.observedAtNs === 'number' ? entry.observedAtNs : null,
    payload: entry.payload ?? {},
    journal: entry.journal ?? null,
    authority: entry.authority ?? null,
  });
  if (kind === 'model_call_settled') {
    // A row at or below the fresh snapshot's transport boundary is already
    // counted in the snapshot's settled_calls: it replays into the rebuilt
    // log for segment history but is never counted again — a same-epoch
    // resync must not move a displayed count without a new call.
    const boundary = lastSnapshotObj?.stream_boundary ?? null;
    const coveredBySnapshot =
      typeof entry.streamSequence === 'number' &&
      boundary !== null &&
      entry.streamSequence <= boundary;
    if (!coveredBySnapshot) log.settledTotal += 1;
  }
  if (log.entries.length > MAX_LOG_ENTRIES) {
    log.entries.splice(0, log.entries.length - MAX_LOG_ENTRIES);
    log.truncated = true;
  }
}

/**
 * App-lifetime log feed. A new snapshot object resets the log; the client
 * refuses deltas at or below the snapshot's transport boundary, so every
 * row presented afterwards is a fact the snapshot does not already include.
 */
function installRibbonObservationLog() {
  if (logInstalled) return;
  logInstalled = true;
  effect(() => {
    const snap = snapshot.value;
    if (snap !== lastSnapshotObj) {
      lastSnapshotObj = snap;
      trialLog.clear();
      evictedTrialSeq.clear();
      evictedTrialTotal = 0;
      evictedTrialLogs.value = 0;
    }
    for (const [key, entry] of entities.value) {
      if (key.startsWith('trial:')) noteTrialEntry(key, entry);
    }
  });
}
installRibbonObservationLog();

// -- Lane derivation ----------------------------------------------------------

/**
 * Build all known trial lanes from the snapshot (repetitions + live_trials)
 * folded with the streamed observation log. Active lanes precede settled
 * lanes; each group is ordered by earliest known start, then activity.
 */
export function buildLanes(snap) {
  const lanes = new Map();
  // The snapshot's covered journal high-water (the latest committed journal
  // position the projection had applied) stands in for the journal position
  // of the snapshot's authoritative rows, which carry none: journal repair
  // re-delivers covered history with a FRESH transport sequence, so a
  // streamed start/terminal at or below the high-water is history the
  // snapshot already projected — never a restart, never the current
  // execution's start.
  const snapshotJournal =
    snap?.journal && typeof snap.journal.seq === 'number'
      ? {
          generation: typeof snap.journal.generation === 'number' ? snap.journal.generation : 0,
          seq: snap.journal.seq,
        }
      : null;
  const ensure = (trial, trialIndex) => {
    const key = trialKeyOf(trial, trialIndex);
    let lane = lanes.get(key);
    if (!lane) {
      lane = {
        key,
        profile: trial.endpoint_profile_id,
        task: trial.task_id,
        repetition: trial.repetition_index,
        trialIndex,
        startedAtNs: null,
        startJournal: null,
        startedFromSnapshot: false,
        stage: null,
        terminal: null, // { classification, atNs, journal, authority } — current execution only
        supersededTerminals: [], // retained prior results, authority-labelled
        lastActivityAtNs: null,
        settledCalls: 0,
        retryObserved: false,
        evictedEarlier: false,
        stageMarks: [],
        callMarks: [],
      };
      lanes.set(key, lane);
    }
    return lane;
  };
  const touch = (lane, ns) => {
    lane.lastActivityAtNs = maxNs(lane.lastActivityAtNs, ns);
  };

  for (const t of snap?.repetitions ?? []) {
    const st = t.state ?? {};
    if (st.state === 'active') {
      const lane = ensure(t.repetition, typeof st.trial_index === 'number' ? st.trial_index : 0);
      lane.stage = st.stage ?? lane.stage;
      lane.settledCalls = Math.max(lane.settledCalls, t.settled_calls ?? 0);
      touch(lane, t.last_activity_at_ns);
    } else if (st.state === 'finished') {
      const lane = ensure(t.repetition, typeof st.trial_index === 'number' ? st.trial_index : 0);
      lane.terminal = {
        classification: st.classification ?? null,
        atNs: typeof t.last_activity_at_ns === 'number' ? t.last_activity_at_ns : null,
        // Snapshot-sourced: the covered journal high-water stands in for the
        // terminal's own position, so a repair-restored start it covers (at
        // or below the high-water, even with a fresh transport sequence) is
        // history and never re-opens the trial — only a start journaled
        // ABOVE it does.
        journal: snapshotJournal,
        authority: st.authority ?? null,
      };
      lane.settledCalls = Math.max(lane.settledCalls, t.settled_calls ?? 0);
      touch(lane, t.last_activity_at_ns);
    }
    // pending / not_admitted trials have no trial identity yet: no lane
  }
  for (const la of snap?.live_trials ?? []) {
    const idx = typeof la.trial?.trial_index === 'number' ? la.trial.trial_index : 0;
    if (!la.trial?.repetition) continue;
    const lane = ensure(la.trial.repetition, idx);
    lane.stage = la.stage ?? lane.stage;
    if (typeof la.started_at_ns === 'number') {
      lane.startedAtNs = la.started_at_ns;
      lane.startedFromSnapshot = true;
    }
    lane.settledCalls = Math.max(lane.settledCalls, la.settled_calls ?? 0);
    touch(lane, la.last_activity_at_ns);
  }
  for (const [key, log] of trialLog) {
    const parsed = parseTrialKey(key);
    if (!parsed) continue;
    const lane = ensure(parsed.repetition, parsed.trial_index);
    lane.evictedEarlier = lane.evictedEarlier || log.truncated;
    for (const e of log.entries) {
      touch(lane, e.atNs);
      switch (e.kind) {
        case 'trial_started': {
          // A verify-only rerun reuses the trial key: an accepted start
          // whose journal position is newer than the current terminal's
          // re-opens the execution — the prior terminal is retained as a
          // labelled result, never shown as the current state. A
          // repair-restored start the snapshot already projected (journal
          // position at or below the covered high-water) is history even
          // with a fresh transport sequence: it can supply a start the
          // snapshot row lacks (a finished trial row carries none) but never
          // re-opens the snapshot's terminal and never displaces the
          // snapshot's current-execution start.
          const startJournal = e.journal ?? null;
          const coveredHistory =
            snapshotJournal !== null &&
            startJournal !== null &&
            !journalNewer(startJournal, snapshotJournal);
          const reopens = lane.terminal && journalNewer(startJournal, lane.terminal.journal);
          const advances = journalNewer(startJournal, lane.startJournal);
          if (reopens) {
            lane.supersededTerminals.push(lane.terminal);
            lane.terminal = null;
            lane.stage = null;
            lane.stageMarks = [];
          }
          if (
            (reopens || advances || lane.startedAtNs === null) &&
            !(coveredHistory && lane.startedFromSnapshot)
          ) {
            lane.startJournal = startJournal ?? lane.startJournal;
            if (typeof e.atNs === 'number') lane.startedAtNs = e.atNs;
          }
          break;
        }
        case 'trial_stage_changed':
          if (typeof e.atNs === 'number' && e.payload?.stage) {
            lane.stageMarks.push({ stage: e.payload.stage, atNs: e.atNs });
            lane.stage = e.payload.stage;
          }
          break;
        case 'model_call_settled':
          if (typeof e.atNs === 'number') {
            lane.callMarks.push({
              atNs: e.atNs,
              latencyNs: typeof e.payload?.latency_ns === 'number' ? e.payload.latency_ns : null,
              isCompleted: !!e.payload?.is_completed,
              isIssued: e.payload?.is_issued !== false,
            });
          }
          break;
        case 'trial_finished': {
          const terminal = {
            classification: e.payload?.classification ?? null,
            atNs: e.atNs,
            journal: e.journal ?? null,
            authority: e.authority ?? null,
          };
          if (lane.startJournal && !journalNewer(terminal.journal, lane.startJournal)) {
            // A terminal of a superseded execution: retained, not current.
            lane.supersededTerminals.push(terminal);
            break;
          }
          if (lane.terminal && journalNewer(terminal.journal, lane.terminal.journal)) {
            lane.supersededTerminals.push(lane.terminal);
          }
          if (!lane.terminal || journalNewer(terminal.journal, lane.terminal.journal)) {
            lane.terminal = terminal;
          }
          break;
        }
        case 'trial_retry':
          lane.retryObserved = true;
          break;
        default:
          break;
      }
    }
    // The cumulative total survives entry eviction; the retained window is
    // only the segment history.
    lane.settledCalls += log.settledTotal;
  }

  const all = [...lanes.values()];
  for (const lane of all) {
    lane.stageMarks.sort((a, b) => a.atNs - b.atNs);
    lane.callMarks.sort((a, b) => a.atNs - b.atNs);
  }
  const startOf = (l) => l.startedAtNs ?? l.lastActivityAtNs ?? Infinity;
  all.sort((a, b) => {
    const settledA = a.terminal ? 1 : 0;
    const settledB = b.terminal ? 1 : 0;
    if (settledA !== settledB) return settledA - settledB;
    // Within a group, oldest start first. A timeline reads top-to-bottom as
    // time moves forward, and staggering by start is what turns a block of
    // identical full-width bars into a cascade you can actually read.
    return startOf(a) - startOf(b);
  });
  return all;
}

/**
 * Grounded stage segments for one lane. A segment spans two known instants;
 * the final segment extends to `anchorNs` and is marked running only when the
 * trial has no observed terminal. With no observed stage transition and a
 * known non-provision current stage, the span from the trial start is
 * labelled unknown rather than misattributing the whole span to that stage.
 */
function buildSegments(lane, anchorNs) {
  const bounds = [];
  if (typeof lane.startedAtNs === 'number') {
    // trial_started means admitted; provisioning begins next (contract).
    bounds.push({ atNs: lane.startedAtNs, kind: 'provision' });
  }
  for (const m of lane.stageMarks) bounds.push({ atNs: m.atNs, kind: m.stage });
  bounds.sort((a, b) => a.atNs - b.atNs);
  const terminalAt = lane.terminal && typeof lane.terminal.atNs === 'number' ? lane.terminal.atNs : null;

  const segs = [];
  for (let i = 0; i < bounds.length; i += 1) {
    const from = bounds[i];
    const isLast = i === bounds.length - 1;
    const to = !isLast ? bounds[i + 1].atNs : (terminalAt ?? anchorNs);
    if (typeof to !== 'number' || to <= from.atNs) {
      // No grounded duration: an instant marker may show without one.
      segs.push({ fromMs: from.atNs / NS_PER_MS, toMs: from.atNs / NS_PER_MS, kind: from.kind, running: false, instant: true, uncertain: false });
      continue;
    }
    segs.push({
      fromMs: from.atNs / NS_PER_MS,
      toMs: to / NS_PER_MS,
      kind: from.kind,
      running: isLast && terminalAt === null,
      instant: false,
      uncertain: false,
    });
  }
  if (
    segs.length === 1 &&
    bounds.length === 1 &&
    lane.stageMarks.length === 0 &&
    lane.stage !== 'provision' &&
    !segs[0].instant
  ) {
    segs[0].kind = 'unknown';
    segs[0].uncertain = true;
    segs[0].note = lane.stage
      ? `${lane.terminal ? 'last' : 'current'} observed stage: ${stageLabel(lane.stage)} — stage transitions not observed`
      : 'Stage not observed — interval since the recorded trial start';
  }
  return segs;
}

function latestObservedMs(snap, lanes) {
  let latest = null;
  const f = snap?.freshness ?? {};
  latest = maxNs(latest, f.last_producer_observation_at_ns);
  latest = maxNs(latest, f.last_transport_heartbeat_at_ns);
  if (typeof snap?.generated_at_ns === 'number') latest = maxNs(latest, snap.generated_at_ns);
  for (const lane of lanes) {
    latest = maxNs(latest, lane.lastActivityAtNs);
    latest = maxNs(latest, lane.terminal?.atNs ?? null);
  }
  return nsToMs(latest);
}

function earliestObservedMs(lanes) {
  let earliest = null;
  const minMs = (ns) => {
    const ms = nsToMs(ns);
    if (ms !== null && (earliest === null || ms < earliest)) earliest = ms;
  };
  for (const lane of lanes) {
    minMs(lane.startedAtNs);
    minMs(lane.terminal?.atNs ?? null);
    for (const m of lane.stageMarks) minMs(m.atNs);
    for (const c of lane.callMarks) minMs(c.atNs);
  }
  return earliest;
}

function useElementWidth() {
  // A callback ref re-attaches after the table toggle or an initially empty
  // snapshot. An effect with [] would keep watching the removed chart node.
  const [element, setElement] = useState(null);
  const [width, setWidth] = useState(0);
  useEffect(() => {
    if (!element) return undefined;
    const update = () => setWidth(element.clientWidth);
    update();
    if (typeof ResizeObserver !== 'undefined') {
      const ro = new ResizeObserver(update);
      ro.observe(element);
      return () => ro.disconnect();
    }
    window.addEventListener('resize', update);
    return () => window.removeEventListener('resize', update);
  }, [element]);
  return [setElement, width];
}

/** One lane's accessible text detail, shared by the tooltip and the table. */
function laneDetail(lane, anchorMs, settledCap) {
  const bits = [
    `${lane.profile} / ${lane.task} · repetition ${lane.repetition} · trial ${lane.trialIndex}`,
  ];
  if (lane.terminal) {
    const meta = outcomeMeta(lane.terminal.classification);
    bits.push(`${meta.label}${typeof lane.terminal.atNs === 'number' ? ` at ${fmtClock(lane.terminal.atNs / NS_PER_MS)}` : ''}`);
  } else if (lane.supersededTerminals.length > 0) {
    bits.push(lane.stage ? `Running — ${stageLabel(lane.stage)}` : 'Running — stage not reported');
    bits.push('re-started (verify-only rerun)');
  } else {
    bits.push(lane.stage ? `Running — ${stageLabel(lane.stage)}` : 'Running — stage not reported');
  }
  bits.push(`${settledCallsLabel(lane.settledCalls, settledCap)} settled model calls`);
  for (const prev of lane.supersededTerminals) {
    const meta = outcomeMeta(prev.classification);
    const authority = authorityLabel(prev.classification?.authority ?? prev.authority);
    bits.push(
      `previous result retained: ${meta.label}${authority ? ` (${authority})` : ''} — superseded by a later start`,
    );
  }
  if (typeof lane.lastActivityAtNs === 'number' && anchorMs !== null) {
    bits.push(`last activity ${fmtAgo(anchorMs - lane.lastActivityAtNs / NS_PER_MS)}`);
  } else {
    bits.push('no activity observed');
  }
  if (lane.evictedEarlier) bits.push('earlier observations evicted from the bounded log');
  return bits.join(' · ');
}

// -- Component ----------------------------------------------------------------

/** Terminal records without observed spans are an outcome field, not a fake
 *  waterfall. One tile is one trial (including retries), in source order.
 *  The focus/hover inspector and the full table carry identity and authority. */
function OutcomeField({ lanes, anchorMs, settledCap, onSelect }) {
  const [inspectedKey, setInspectedKey] = useState(null);
  const [focusKey, setFocusKey] = useState(null);
  const focusIndex = Math.max(0, lanes.findIndex((lane) => lane.key === focusKey));
  const inspected = lanes.find((lane) => lane.key === inspectedKey);
  const counts = new Map();
  for (const lane of lanes) {
    const meta = outcomeMeta(lane.terminal.classification);
    const item = counts.get(meta.label) ?? { ...meta, n: 0 };
    item.n += 1;
    counts.set(meta.label, item);
  }
  const moveFocus = (event, index) => {
    let next = index;
    if (event.key === 'ArrowRight') next += 1;
    else if (event.key === 'ArrowLeft') next -= 1;
    else if (event.key === 'Home') next = 0;
    else if (event.key === 'End') next = lanes.length - 1;
    else return;
    event.preventDefault();
    next = Math.max(0, Math.min(lanes.length - 1, next));
    setFocusKey(lanes[next].key);
    event.currentTarget.parentElement.children[next]?.focus();
  };
  return html`<div class="outcome-field">
    <div class="outcome-field-head">
      <div><strong>Settled outcomes</strong><span>${lanes.length} trial${lanes.length === 1 ? '' : 's'} · duration not recorded</span></div>
      <div class="outcome-field-legend">
        ${[...counts.values()].map((item) => html`<span key=${item.label}><i class=${`tone-${item.tone}`}>${item.icon}</i> ${item.n} ${item.label.toLowerCase()}</span>`)}
      </div>
    </div>
    <div class="outcome-cells" role="group" aria-label="Settled trials without observed durations. Use left and right arrows to inspect; Enter to open.">
      ${lanes.map((lane, index) => {
        const meta = outcomeMeta(lane.terminal.classification);
        return html`<button type="button" key=${lane.key}
          class=${`outcome-cell tone-${meta.tone}${inspectedKey === lane.key ? ' inspected' : ''}`}
          tabindex=${index === Math.min(focusIndex, lanes.length - 1) ? 0 : -1}
          aria-label=${laneDetail(lane, anchorMs, settledCap)}
          title=${`${lane.profile} / ${lane.task} · ${meta.label} · duration not recorded`}
          onMouseEnter=${() => setInspectedKey(lane.key)}
          onFocus=${() => { setInspectedKey(lane.key); setFocusKey(lane.key); }}
          onKeyDown=${(event) => moveFocus(event, index)}
          onClick=${() => onSelect(lane)}><span aria-hidden="true">${meta.icon}</span></button>`;
      })}
    </div>
    <div class="outcome-inspector">
      ${inspected
        ? html`<span><strong class="mono">${inspected.task}</strong> ${outcomeMeta(inspected.terminal.classification).label} · ${inspected.profile} · rep ${inspected.repetition} · trial ${inspected.trialIndex}</span>`
        : html`<span>Each tile is one trial. Hover or focus to inspect; select to open.</span>`}
      <span>Not a time scale</span>
    </div>
  </div>`;
}

export function ExecutionRibbon() {
  const snap = snapshot.value;
  entities.value; // subscribe: re-derive lanes on every accepted envelope
  const conn = connection.value;
  const follow = followTime.value;
  const selectedTrialKey = selection.value.trialKey;

  // Default to the whole observed span rather than a fixed five minutes. A
  // fixed window is wrong for most of a run's life: a suite that started a
  // minute ago renders as a column of marks pinned to the right edge with the
  // rest of the board empty, which reads as "nothing is happening" when the
  // opposite is true. Fit-to-data shows the actual shape, and the window
  // selector is one click away for zooming in.
  const [windowMs, setWindowMs] = useState(null);
  const [frozenEndMs, setFrozenEndMs] = useState(null);
  // The ticking "now" rides the observer clock (snapshot-anchored), never a
  // bare browser wall clock subtracted from producer timestamps.
  const [nowMs, setNowMs] = useState(() => observerNowNs() / NS_PER_MS);
  const [asTable, setAsTable] = useState(false);
  const [forceLabels, setForceLabels] = useState(false);
  const [hoveredLane, setHoveredLane] = useState(null);
  const [focusedLaneKey, setFocusedLaneKey] = useState(null);
  const [trackRef, trackWidth] = useElementWidth();

  const liveish = conn === 'live' || conn === 'catching_up';
  useEffect(() => {
    if (!follow || !liveish) return undefined;
    const id = setInterval(() => setNowMs(observerNowNs() / NS_PER_MS), 1000);
    return () => clearInterval(id);
  }, [follow, liveish]);

  const lanes = buildLanes(snap);
  // Missing starts cannot become duration bars. Keep those settled outcomes
  // outside the time scale as well as outside the plot.
  const terminalOnly = lanes.filter((lane) => lane.terminal && lane.startedAtNs === null && lane.stageMarks.length === 0 && lane.callMarks.length === 0);
  const terminalKeys = new Set(terminalOnly.map((lane) => lane.key));
  const visible = lanes.filter((lane) => !terminalKeys.has(lane.key));
  const focusedLaneIndex = Math.max(0, visible.findIndex((lane) => lane.key === focusedLaneKey));
  const inspectedLane = visible.find((lane) => lane.key === hoveredLane);
  const latestMs = latestObservedMs(snap, visible);
  // Follow time tracks the wall clock only while the run is live; for an
  // offline/disconnected view the window anchors to the newest observation.
  // While paused, the frozen pause instant comes from the store so a
  // remounted ribbon freezes at the SAME instant the timeline does.
  const endMs = follow
    ? (liveish ? Math.max(nowMs, latestMs ?? nowMs) : (latestMs ?? nowMs))
    : (frozenEndMs
      ?? (followFrozenNs.value !== null ? followFrozenNs.value / NS_PER_MS : null)
      ?? latestMs
      ?? nowMs);
  const earliestMs = earliestObservedMs(visible);
  const startMs = windowMs === null ? (earliestMs ?? endMs - 300_000) : endMs - windowMs;
  const anchorNs = endMs * NS_PER_MS;

  const pauseTime = (end) => {
    setFrozenEndMs(end);
    // Zoom/pan pause follow-time (independently of transcript follow); the
    // frozen instant lives in the store so a remounted timeline freezes
    // ongoing spans at the same instant.
    pauseTimeFollow(observerNowNs());
  };
  const panBy = (dir) => {
    const span = Math.max(MIN_WINDOW_MS, endMs - startMs);
    if (windowMs === null) setWindowMs(span);
    pauseTime(endMs + dir * span * 0.5);
  };
  const zoomBy = (factor) => {
    pauseTime(endMs);
    setWindowMs(Math.min(Math.max((windowMs ?? endMs - startMs) * factor, MIN_WINDOW_MS), MAX_WINDOW_MS));
  };

  const dense = visible.length * LANE_H_COMPACT > BOARD_MAX_H;
  const hairline = !forceLabels && dense;
  const laneH = hairline ? LANE_H_HAIRLINE
    : visible.length * LANE_H_COMFORTABLE <= BOARD_MAX_H || forceLabels ? LANE_H_COMFORTABLE : LANE_H_COMPACT;
  const showLaneSub = laneH === LANE_H_COMFORTABLE;
  const barH = hairline ? 2 : showLaneSub ? 10 : 7;
  const barY = (yMid) => yMid - barH / 2;
  const runningCount = lanes.filter((l) => !l.terminal).length;
  const profiles = [...new Set(lanes.map((l) => l.profile))].sort();
  const slotOf = profileSlotOf(snap, lanes);

  const width = trackWidth || 640;
  const spanMs = Math.max(1, endMs - startMs);
  const x = (ms) => {
    const raw = PAD_L + ((ms - startMs) / spanMs) * Math.max(1, width - PAD_L - PAD_R);
    return Math.min(Math.max(raw, 0), width);
  };
  const selectLane = (lane) => {
    selection.value = { ...selection.value, trialKey: lane.key, eventId: null, view: 'trial' };
    // Explicit user navigation goes through the deep-link push so Back
    // returns to the overview/tasks view.
    pushWorkbenchUrl();
  };

  const moveLaneFocus = (event, index) => {
    if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault();
    const next = event.key === 'Home' ? 0 : event.key === 'End' ? visible.length - 1
      : Math.max(0, Math.min(visible.length - 1, index + (event.key === 'ArrowDown' ? 1 : -1)));
    setFocusedLaneKey(visible[next].key);
    event.currentTarget.parentElement.children[next]?.focus();
  };

  const spansCapability = snap?.capabilities?.live_model_tool_spans;
  const spansNote = spansCapability && spansCapability.status !== 'available'
    ? `Live model/tool spans: ${spansCapability.status}${spansCapability.reason?.code ? ` (${spansCapability.reason.code})` : ''} — showing settled model calls only.`
    : null;
  const settledCap = snap?.capabilities?.settled_model_calls ?? null;
  const settledNote = settledCallsNote(settledCap);

  const ticks = [0, 1, 2, 3].map((i) => startMs + (spanMs * i) / 3);
  // Tick labels drop out rather than collide: an 8-char hh:mm:ss label at
  // 11px tabular figures is ~53px wide, so a label renders only when its
  // center clears the previously kept label by that width plus a margin.
  // Edge labels keep the middle anchor with their center clamped inside the
  // track (a center-anchored label at tx≈0 would clip at the SVG edge), and
  // the gap check runs on the CLAMPED centers so a clamped first label can
  // never drift into its neighbor. The gridlines always render.
  const TICK_LABEL_HALF_W = 30;
  const MIN_TICK_LABEL_GAP_PX = 60;
  let lastTickLabelX = -Infinity;
  const tickViews = ticks.map((t) => {
    const tx = x(t);
    const cx = Math.min(
      Math.max(tx, TICK_LABEL_HALF_W),
      Math.max(TICK_LABEL_HALF_W, width - TICK_LABEL_HALF_W),
    );
    const showLabel = cx - lastTickLabelX >= MIN_TICK_LABEL_GAP_PX;
    if (showLabel) lastTickLabelX = cx;
    return { t, tx, cx, showLabel };
  });

  return html`
    <section class="panel ribbon" aria-label="Execution ribbon">
      <div class="ribbon-head">
        <div class="ribbon-heading-group">
          <h2 data-testid="ribbon-heading">Execution ribbon</h2>
          <p><strong>${lanes.length}</strong> observed trial${lanes.length === 1 ? '' : 's'} <span>Shared time, individual outcomes</span></p>
        </div>
        <div class="ribbon-controls">
          <label>
            <span class="control-label">Window</span>
            <select
              value=${windowMs === null ? 'all' : String(windowMs)}
              onChange=${(e) => {
                const v = e.currentTarget.value;
                setWindowMs(v === 'all' ? null : Number(v));
              }}
            >
              ${WINDOW_OPTIONS.map(
                (o) => html`<option value=${o.ms === null ? 'all' : String(o.ms)}>${o.label}</option>`,
              )}
              ${WINDOW_OPTIONS.every((o) => o.ms !== windowMs)
                ? html`<option value=${String(windowMs)}>Last ${Math.round(windowMs / 1000)}s</option>`
                : null}
            </select>
          </label>
          <button type="button" onClick=${() => panBy(-1)} title="Pan earlier (pauses follow time)">◀</button>
          <button type="button" onClick=${() => panBy(1)} title="Pan later (pauses follow time)">▶</button>
          <button type="button" onClick=${() => zoomBy(2)} title="Zoom out (pauses follow time)">−</button>
          <button type="button" onClick=${() => zoomBy(0.5)} title="Zoom in (pauses follow time)">+</button>
          <button
            type="button"
            class="follow-toggle"
            data-testid="follow-time-toggle"
            aria-pressed=${follow}
            onClick=${() => { resumeTimeFollow(); }}
            title="When on, the window tracks the newest observation; pan or zoom pauses it"
          >
            Follow time: ${follow ? 'on' : 'paused'}
          </button>
          ${dense ? html`<button type="button" aria-pressed=${forceLabels} onClick=${() => setForceLabels(!forceLabels)}>${forceLabels ? 'Dense lanes' : 'Show labels'}</button>` : null}
          <button type="button" onClick=${() => setAsTable(!asTable)}>
            ${asTable ? 'View as ribbon' : 'View as table'}
          </button>
        </div>
      </div>
      ${lanes.length === 0
        ? html`<p class="empty-state">
            ${snap?.execution?.status === 'preparing'
              ? 'Resolving task membership — preparation is in progress; trials appear once admitted.'
              : 'No trials observed yet.'}
          </p>`
        : asTable
          ? html`<${RibbonTable} lanes=${lanes} anchorMs=${endMs} selectedTrialKey=${selectedTrialKey} onSelect=${selectLane} settledCap=${settledCap} />`
          : html`
            <div class="ribbon-surface">
            ${visible.length > 0 ? html`<div class="ribbon-board-meta"><span>${visible.length} trial${visible.length === 1 ? '' : 's'} with observed timing</span><span>${hairline ? 'Dense view · scroll for all · arrow keys to inspect' : 'Start → latest observation'}</span></div>
            <div class=${`ribbon-grid${hairline ? ' hairline' : ''}`}>
              <div class="ribbon-labels">
                ${visible.map(
                  (lane, index) => html`
                    <button
                      type="button"
                      key=${lane.key}
                      class=${`lane-label${selection.value.trialKey === lane.key ? ' selected' : ''}${showLaneSub ? '' : ' compact'}`}
                      style=${`height:${laneH}px`}
                      tabindex=${dense && index !== Math.min(focusedLaneIndex, visible.length - 1) ? -1 : 0}
                      aria-pressed=${selection.value.trialKey === lane.key}
                      aria-label=${laneDetail(lane, endMs, settledCap)}
                      title=${laneDetail(lane, endMs, settledCap)}
                      onMouseEnter=${() => setHoveredLane(lane.key)}
                      onMouseLeave=${() => setHoveredLane(null)}
                      onFocus=${() => { setHoveredLane(lane.key); setFocusedLaneKey(lane.key); }}
                      onBlur=${() => setHoveredLane(null)}
                      onKeyDown=${(event) => moveLaneFocus(event, index)}
                      onClick=${() => selectLane(lane)}
                    >
                      <span class=${`entity-chip ${slotOf(lane.profile)}`} aria-hidden="true"></span>
                      <span class="lane-text">
                        <span class="lane-name mono" data-testid="lane-name">${profiles.length > 1 ? `${lane.profile} / ` : ''}${lane.task}</span>
                        <span class="lane-sub" data-testid="lane-sub" title=${settledNote ?? undefined}>
                          ${lane.terminal ? 'Finished' : lane.stage ? stageLabel(lane.stage) : 'Stage not observed'} · rep ${lane.repetition} · trial ${lane.trialIndex}${lane.trialIndex > 0 ? ' · retry' : ''} · ${settledCallsLabel(lane.settledCalls, settledCap)} calls
                        </span>
                      </span>
                    </button>
                  `,
                )}
              </div>
              <div class="ribbon-track" ref=${trackRef}>
                <svg
                  width=${width}
                  height=${visible.length * laneH}
                  role="img"
                  aria-label=${`Execution ribbon: ${visible.length} of ${lanes.length} trials in view, ${runningCount} running. The table view lists the same data as text.`}
                >
                  <defs>
                    <pattern id="ribbon-unknown-hatch" width="6" height="6" patternUnits="userSpaceOnUse">
                      <path d="M-1 1L1-1M0 6L6 0M5 7L7 5" class="unknown-hatch-stroke" />
                    </pattern>
                  </defs>
                  <g class="grid" aria-hidden="true">
                    ${visible.map((lane, i) =>
                      i === 0
                        ? null
                        : html`<line key=${`lane-grid-${lane.key}`} class="lane-grid" x1=${0} y1=${i * laneH} x2=${width} y2=${i * laneH} />`,
                    )}
                    ${tickViews.map(
                      ({ t, tx }) => html`<line key=${`axis-grid-${t}`} class="axis-grid" x1=${tx} y1=${0} x2=${tx} y2=${visible.length * laneH + 2} />`,
                    )}
                  </g>
                  ${visible.map((lane, i) => {
                    const yMid = i * laneH + laneH / 2;
                    const segs = buildSegments(lane, anchorNs);
                    const meta = lane.terminal ? outcomeMeta(lane.terminal.classification) : null;
                    return html`
                      <g key=${lane.key} class=${`lane ${slotOf(lane.profile)}`}
                        onMouseEnter=${() => setHoveredLane(lane.key)} onMouseLeave=${() => setHoveredLane(null)} onClick=${() => selectLane(lane)}>
                        <rect class=${`lane-hit${hoveredLane === lane.key ? ' hovered' : ''}`} x="0" y=${i * laneH} width=${width} height=${laneH}>
                          <title>${laneDetail(lane, endMs, settledCap)}</title>
                        </rect>
                        ${segs.map((s) => {
                          if (s.toMs < startMs || s.fromMs > endMs) return null;
                          const x0 = x(s.fromMs);
                          const x1 = x(s.toMs);
                          if (s.instant) {
                            return html`<line
                              class=${`seg seg-${s.kind} seg-instant`}
                              x1=${x0}
                              y1=${yMid - barH / 2}
                              x2=${x0}
                              y2=${yMid + barH / 2}
                            >
                              <title>${stageLabel(s.kind)} at ${fmtClock(s.fromMs)} — instant, no duration observed</title>
                            </line>`;
                          }
                          const w = Math.max(2, x1 - x0);
                          if (hairline && s.kind === 'unknown') {
                            return html`<line class="seg seg-unknown dense-unknown" x1=${x0} x2=${x1} y1=${yMid} y2=${yMid}>
                              <title>${s.note}: ${fmtClock(s.fromMs)} → ${s.running ? 'no terminal observed' : fmtClock(s.toMs)}</title>
                            </line>`;
                          }
                          return html`
                            <rect
                              class=${`seg seg-${s.kind}${s.running ? ' running' : ''}`}
                              x=${x0}
                              y=${barY(yMid)}
                              width=${w}
                              height=${barH}
                              rx=${Math.min(3, barH / 2)}
                            >
                              <title>
                                ${s.uncertain ? s.note : stageLabel(s.kind)}: ${fmtClock(s.fromMs)} → ${s.running ? 'running' : fmtClock(s.toMs)}
                              </title>
                            </rect>
                            ${showLaneSub && w > 260 ? html`<text class="segment-label" x=${x0 + 8} y=${yMid + 15}>
                              ${s.kind === 'unknown' ? 'Stage not observed' : stageLabel(s.kind)}${s.running ? ' · no terminal observed' : ''}
                            </text>` : null}
                            ${s.running
                              ? html`
                                  <line
                                    class="seg-running-edge"
                                    x1=${x1}
                                    y1=${barY(yMid)}
                                    x2=${x1}
                                    y2=${barY(yMid) + barH}
                                  >
                                    <title>Running — no terminal observed</title>
                                  </line>
                                  <path
                                    class="seg-running-cap"
                                    d=${`M ${x1} ${yMid - barH / 2 + 1} l 6 ${barH / 2 - 1} l -6 ${barH / 2 - 1} z`}
                                  >
                                    <title>Running — no terminal observed</title>
                                  </path>
                                `
                              : null}
                          `;
                        })}
                        ${lane.callMarks.map((c) => {
                          const atMs = c.atNs / NS_PER_MS;
                          const fromMs = atMs - Math.max(0, c.latencyNs ?? 0) / NS_PER_MS;
                          if (atMs < startMs || fromMs > endMs) return null;
                          const callState = c.isCompleted
                            ? 'completed'
                            : c.isIssued
                              ? 'issued · failed'
                              : 'not issued (pre-issue refusal)';
                          if (typeof c.latencyNs === 'number' && c.latencyNs > 0) {
                            const x0 = x(atMs - c.latencyNs / NS_PER_MS);
                            const x1 = x(atMs);
                            return html`<rect
                              class=${`call ${c.isCompleted ? 'call-ok' : 'call-fail'}`}
                              x=${x0}
                              y=${yMid - Math.min(6, barH) / 2}
                              width=${Math.max(1.5, x1 - x0)}
                              height=${Math.min(6, barH)}
                            >
                              <title>
                                Model call ${callState} · ${(c.latencyNs / 1e9).toFixed(2)}s · settled ${fmtClock(atMs)}
                              </title>
                            </rect>`;
                          }
                          return html`<line
                            class=${`call ${c.isCompleted ? 'call-ok' : 'call-fail'}`}
                            x1=${x(atMs)}
                            y1=${yMid - Math.min(5, barH / 2)}
                            x2=${x(atMs)}
                            y2=${yMid + Math.min(5, barH / 2)}
                          >
                            <title>
                              Model call ${callState} ·
                              duration not reported · settled ${fmtClock(atMs)}
                            </title>
                          </line>`;
                        })}
                        ${lane.supersededTerminals.map((prev) => {
                          if (typeof prev.atNs !== 'number' || prev.atNs / NS_PER_MS < startMs || prev.atNs / NS_PER_MS > endMs) return null;
                          const prevMeta = outcomeMeta(prev.classification);
                          const authority = authorityLabel(prev.classification?.authority ?? prev.authority);
                          return html`<text
                            class=${`term term-${prevMeta.tone} term-superseded`}
                            x=${x(prev.atNs / NS_PER_MS)}
                            y=${yMid + 4}
                            opacity=${0.45}
                          >
                            ${prevMeta.icon}
                            <title>
                              Previous result retained: ${prevMeta.label}${authority ? ` (${authority})` : ''} at ${fmtClock(prev.atNs / NS_PER_MS)} — superseded by a later start (verify-only rerun), never the current state
                            </title>
                          </text>`;
                        })}
                        ${lane.terminal && typeof lane.terminal.atNs === 'number' && lane.terminal.atNs / NS_PER_MS >= startMs && lane.terminal.atNs / NS_PER_MS <= endMs
                          ? html`<g
                              class=${`term-badge term-${meta.tone}`}
                              transform=${`translate(${x(lane.terminal.atNs / NS_PER_MS)}, ${yMid})`}
                            >
                              <circle r=${hairline ? 1.5 : 6.5} />
                              ${hairline ? null : html`<text class="term-glyph" y=${3.5}>${meta.icon}</text>`}
                              <title>${laneDetail(lane, endMs, settledCap)}</title>
                            </g>`
                          : null}
                      </g>
                    `;
                  })}
                  ${visible.length > 0 && !follow && latestMs !== null && latestMs >= startMs && latestMs <= endMs
                    ? html`<g class="playhead-group">
                        <line
                          class="playhead"
                          x1=${x(latestMs)}
                          y1=${0}
                          x2=${x(latestMs)}
                          y2=${visible.length * laneH}
                        >
                          <title>Newest observation — ${fmtClock(latestMs)}</title>
                        </line>
                        <rect
                          class="playhead-cap"
                          x=${Math.min(Math.max(x(latestMs) - 3, 0), Math.max(0, width - 6))}
                          y=${0}
                          width=${6}
                          height=${3}
                          rx=${1.5}
                        >
                          <title>Newest observation — ${fmtClock(latestMs)}</title>
                        </rect>
                      </g>`
                    : null}
                </svg>
              </div>
            </div>
            <div class=${`ribbon-axis-strip${hairline ? ' hairline' : ''}`}>
              <span>Wall clock</span>
              <svg width=${width} height=${AXIS_H} role="img" aria-label="Observed time axis">
                  <g class="axis" data-testid="ribbon-axis">
                    <line x1=${0} y1=${1} x2=${width} y2=${1} />
                    ${tickViews.map(
                      ({ t, tx, cx, showLabel }) => html`
                        <g key=${t}>
                          <line x1=${tx} y1=${1} x2=${tx} y2=${5} />
                          ${showLabel
                            ? html`<text
                                x=${cx}
                                y=${AXIS_H - 6}
                                text-anchor="middle"
                              >
                                ${fmtClock(t)}
                              </text>`
                            : null}
                        </g>
                      `,
                    )}
                  </g>
              </svg>
            </div>
            <div class="ribbon-lane-inspector">${inspectedLane ? laneDetail(inspectedLane, endMs, settledCap) : 'Select a trial to inspect its activity. Hatched spans have no observed stage history.'}</div>` : null}
            ${terminalOnly.length > 0 ? html`<${OutcomeField} lanes=${terminalOnly} anchorMs=${endMs} settledCap=${settledCap} onSelect=${selectLane} />` : null}
            <div class="ribbon-foot">
              <span class="foot-note">${lanes.length} trial${lanes.length === 1 ? '' : 's'} represented · ${runningCount} without a terminal</span>
              ${evictedTrialLogs.value > 0
                ? html`<span class="foot-note" role="status">
                    ${evictedTrialLogs.value} trials' streamed history evicted (bounded log) — snapshot rows unaffected
                  </span>`
                : null}
              <span class="legend">
                <span class="legend-item"><span class="swatch seg seg-provision"></span>Provision</span>
                <span class="legend-item"><span class="swatch seg seg-agent"></span>Agent</span>
                <span class="legend-item"><span class="swatch seg seg-verify"></span>Verify</span>
                <span class="legend-item"><span class="swatch seg seg-unknown"></span>Stage not observed</span>
                <span class="legend-item"><span class="swatch call-ok"></span>Settled call (profile color)</span>
                <span class="legend-item"><span class="swatch term-ok">✓</span> Scored pass</span>
                <span class="legend-item"><span class="swatch term-fail">✗</span> Scored fail</span>
              </span>
            </div>
            </div>`}
      ${spansNote ? html`<p class="capability-note" data-testid="capability-note">${spansNote}</p>` : null}
    </section>
  `;
}

/** Accessible table equivalent of the ribbon: every known trial, as text. */
function RibbonTable({ lanes, anchorMs, selectedTrialKey, onSelect, settledCap }) {
  return html`
    <table class="ribbon-table">
      <caption>
        All ${lanes.length} observed trial${lanes.length === 1 ? '' : 's'}, listed as text: the same data the
        ribbon board draws.
      </caption>
      <thead>
        <tr>
          <th scope="col">Trial</th>
          <th scope="col">Stage</th>
          <th scope="col">Started</th>
          <th scope="col">Last activity</th>
          <th scope="col" class="num">Settled calls</th>
          <th scope="col">Outcome</th>
        </tr>
      </thead>
      <tbody>
        ${lanes.map((lane) => {
          const meta = lane.terminal ? outcomeMeta(lane.terminal.classification) : null;
          return html`
            <tr key=${lane.key} class=${selectedTrialKey === lane.key ? 'selected' : ''}>
              <td>
                <button type="button" class="linklike mono" onClick=${() => onSelect(lane)}>
                  ${lane.profile} / ${lane.task} · rep ${lane.repetition} · trial ${lane.trialIndex}${lane.trialIndex > 0 ? ' (retry)' : ''}
                </button>
              </td>
              <td>
                ${lane.terminal
                  ? 'Finished'
                  : lane.stage
                    ? `Running — ${stageLabel(lane.stage)}`
                    : 'Running — stage not reported'}
                ${!lane.terminal && lane.supersededTerminals.length > 0
                  ? html`<span class="tone-muted" title=${laneDetail(lane, anchorMs, settledCap)}>${' '}· re-started (verify-only)</span>`
                  : null}
              </td>
              <td>
                ${typeof lane.startedAtNs === 'number' ? fmtClock(lane.startedAtNs / NS_PER_MS) : 'Start not observed'}
              </td>
              <td>
                ${typeof lane.lastActivityAtNs === 'number'
                  ? fmtAgo(anchorMs - lane.lastActivityAtNs / NS_PER_MS)
                  : 'No activity observed'}
              </td>
              <td class="num" title=${settledCallsNote(settledCap) ?? undefined}>${settledCallsLabel(lane.settledCalls, settledCap)}</td>
              <td>
                ${lane.terminal
                  ? html`<span class=${`outcome tone-${meta.tone}`}>
                      <span aria-hidden="true">${meta.icon}</span> ${meta.label}
                    </span>`
                  : html`<span class="outcome tone-info"><span aria-hidden="true">▶</span> Running</span>`}
              </td>
            </tr>
          `;
        })}
      </tbody>
    </table>
  `;
}
