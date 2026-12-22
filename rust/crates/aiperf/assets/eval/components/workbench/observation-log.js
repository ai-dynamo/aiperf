// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Bounded per-trial observation log (presentation-layer state).
 *
 * The signals store intentionally keeps only the latest revision per entity:
 * a terminal update replaces a running row under one identity. The trial
 * entity therefore carries many payload *kinds* over its life (started,
 * budget, stage changes, settled calls, sealed, finished) but the store
 * retains only the newest. The transcript and timeline need the succession,
 * so this module appends every newly applied fact into a bounded per-trial
 * log as it lands.
 *
 * Facts are deduped by the store's application order (`appliedSeq`), which
 * changes exactly when the store accepts a new fact — revisions are never
 * compared across authorities or fact dimensions here. Row ids come from
 * the store's stable per-dimension identity (journal position for committed
 * facts, dimension+revision for provisional), so deep links survive reloads
 * and distinct facts at colliding raw revisions never share an id.
 *
 * Rows are appended in arrival order and are never mutated; a superseded
 * revision simply appears as a later row for the same key. Eviction past
 * the per-trial bound is counted and surfaced ("view truncated"), and
 * eviction of whole trials past the run-wide bound is counted likewise —
 * never silent. A run identity or observation-epoch change resets the log:
 * rows from another run or producer generation are never merged.
 *
 * Each trial entry carries a `version` that increments on every append
 * batch, so follow effects trigger on capped-length replacement arrivals
 * where the row count alone would not change.
 */

import { effect, signal } from '@preact/signals';
import {
  entities,
  noteScopeBoundDiscarded,
  rowStableId,
  selection,
  snapshot,
  spanResidencyProbe,
} from '../../lib/store.js';
import { childEntityKind } from './derive.js';

/** Note the discarded-bound marker for any scope-ending facts in dropped
 *  rows: a trimmed or trial-evicted seal/terminal row is a bound source
 *  lost, and the trial's retained open spans must degrade to the explicit
 *  unknown state ("ended — bound no longer retained") — never back to
 *  running on lost proof. A dropped SESSION stop row is the per-session
 *  stop class of the same loss: it bounds the session's own span and its
 *  children, so the marker is noted under the session's key. */
function noteDiscardedScopeBounds(trialKey, rows) {
  let seal = false;
  let terminal = false;
  let stoppedSessions = null;
  for (const row of rows ?? []) {
    if (row?.kind === 'agent_stage_sealed') seal = true;
    else if (row?.kind === 'trial_finished') terminal = true;
    else if (row?.kind === 'session_stopped' && typeof row?.key === 'string') {
      if (stoppedSessions === null) stoppedSessions = new Set();
      stoppedSessions.add(row.key);
    }
  }
  if (seal || terminal) noteScopeBoundDiscarded(trialKey, { seal, terminal });
  if (stoppedSessions !== null) {
    for (const sessionKey of stoppedSessions) noteScopeBoundDiscarded(sessionKey, { stop: true });
  }
}

/** Per-trial retention bound; eviction is reported via `truncated`. */
export const LOG_BOUND_PER_TRIAL = 2000;
/** Run-wide bound on retained trial logs; eviction is reported via
 *  `logEvictions`. The selected trial's log is evicted last. */
export const LOG_BOUND_TRIALS = 256;

/**
 * trialKey → { rows: LogRow[], truncated: number, version: number }. A
 * fresh Map identity is published per batch so signal subscribers re-render.
 * LogRow = { id, key, revision, kind, authority, payload, observedAtNs,
 * journal, streamSequence, producer }. streamSequence lets current-state
 * derivations tell whether a row sits at or below the installed snapshot's
 * transport boundary (covered — the snapshot's summary is authoritative) or
 * above it. producer is the envelope's producer timing ({ wall_started_at_ns,
 * monotonic_duration_ns } when the producer owns one): span placement and
 * first-token instants read it; it is never mixed with receipt time inside
 * one duration.
 */
export const observationLog = signal(new Map());

/** Run-wide eviction accounting: trials whose whole log was evicted and
 *  rows evicted past per-trial bounds. Surfaced as a visible marker. The
 *  signal is WRITE-ONLY inside the feed effect (a read would subscribe the
 *  effect to its own output — a signals cycle); the totals live in plain
 *  counters. */
export const logEvictions = signal({ trials: 0, rows: 0 });
let evictedTrialsTotal = 0;
let evictedRowsTotal = 0;

function publishEvictions() {
  logEvictions.value = { trials: evictedTrialsTotal, rows: evictedRowsTotal };
}

/** entity key → the store appliedSeq already logged (dedupe across
 *  re-renders; the store replaces a row only when it accepts a new fact). */
const seenApplied = new Map();
/** The (run, epoch) the log currently belongs to; a change wipes it. */
let logRunId = null;
let logEpoch = null;

let installed = false;

/** Evict whole trial logs past the run-wide bound, oldest retained first
 *  (Map insertion order); the selected trial is protected while any other
 *  candidate remains. Dedupe state for the evicted trial is KEPT: the
 *  store still holds its latest rows, and re-presented old rows must not
 *  re-create the log (that would flap the trial in and out on every store
 *  change). seenApplied is FIFO-bounded separately, well past the store's
 *  own retention bound. */
function enforceTrialBound(next) {
  if (next.size <= LOG_BOUND_TRIALS) return;
  const selectedTrial = selection.value.trialKey;
  let evicted = 0;
  for (const key of next.keys()) {
    if (next.size <= LOG_BOUND_TRIALS) break;
    if (key === selectedTrial && next.size - evicted > 1) continue;
    // A whole-log eviction drops the trial's succession; any scope-ending
    // rows it held are bound sources lost — note the marker first.
    noteDiscardedScopeBounds(key, next.get(key)?.rows);
    next.delete(key);
    evicted += 1;
  }
  if (evicted > 0) {
    evictedTrialsTotal += evicted;
    publishEvictions();
  }
}

/** seenApplied covers every row the bounded store can hold, with headroom. */
const SEEN_APPLIED_BOUND = 8192;

function rememberApplied(key, appliedSeq) {
  if (seenApplied.size >= SEEN_APPLIED_BOUND && !seenApplied.has(key)) {
    // FIFO trim: the oldest entries belong to rows the bounded store has
    // itself evicted long ago.
    const oldest = seenApplied.keys().next();
    if (!oldest.done) seenApplied.delete(oldest.value);
  }
  seenApplied.set(key, appliedSeq);
}

/**
 * Install the log's feed effect. Idempotent; called once at module scope by
 * the workbench. Lives at module level so the log survives workbench
 * unmount/remount (tab switches) and snapshot resyncs.
 */
export function installObservationLog() {
  if (installed) return;
  installed = true;
  // The store's scope-end proof eviction pins proof while any span it
  // bounds is still resident; the log's half of that residency is reported
  // through the store's probe hook (the store cannot import this module
  // back). A span observation is any session/model-call/tool row.
  spanResidencyProbe.value = () => {
    const scopes = new Set();
    for (const [trialKey, entry] of observationLog.value) {
      for (const row of entry?.rows ?? []) {
        const key = row?.key;
        if (typeof key !== 'string') continue;
        if (key.startsWith('session:')) {
          scopes.add(trialKey);
          scopes.add(key);
        } else if (key.startsWith('model_call:') || key.startsWith('tool:')) {
          scopes.add(trialKey);
          const inner = key.slice(key.indexOf(':') + 1);
          const slash = inner.lastIndexOf('/');
          if (slash > 0) scopes.add(`session:${inner.slice(0, slash)}`);
        }
      }
    }
    return scopes;
  };
  effect(() => {
    const snap = snapshot.value;
    const runId = snap?.run?.run_id ?? null;
    const epoch = snap?.observation_epoch ?? null;
    if (runId !== logRunId || epoch !== logEpoch) {
      // A new run OR a new producer epoch: retained rows and dedupe state
      // from the prior generation are never merged forward. On a same-run
      // epoch change the wiped rows' scope-ending facts are bound sources
      // lost — note the discarded-bound markers so retained open spans
      // degrade to the explicit unknown state, never back to running. A
      // cross-run replace belongs to a new identity space: the store
      // cleared the markers with the run, and nothing is noted here.
      if (runId === logRunId && epoch !== logEpoch) {
        for (const [trialKey, entry] of observationLog.value) {
          noteDiscardedScopeBounds(trialKey, entry?.rows);
        }
      }
      logRunId = runId;
      logEpoch = epoch;
      seenApplied.clear();
      observationLog.value = new Map();
      evictedTrialsTotal = 0;
      evictedRowsTotal = 0;
      publishEvictions();
    }
    const map = entities.value;
    const additions = new Map(); // trialKey → LogRow[]
    for (const [key, value] of map) {
      if (typeof value.appliedSeq !== 'number') continue;
      const seen = seenApplied.get(key);
      if (seen !== undefined && value.appliedSeq <= seen) continue;
      rememberApplied(key, value.appliedSeq);
      const trialKey = trialKeyOfEntityKey(key);
      if (trialKey === null) continue;
      const row = {
        id: rowStableId(key, {
          kind: value.payload?.kind,
          authority: value.authority,
          journal: value.journal,
          entity_revision: value.revision,
        }),
        key,
        revision: value.revision,
        kind: value.payload?.kind ?? null,
        authority: value.authority ?? null,
        payload: value.payload ?? {},
        observedAtNs: value.observedAtNs ?? null,
        journal: value.journal ?? null,
        streamSequence: value.streamSequence ?? null,
        producer: value.producer ?? null,
      };
      if (!additions.has(trialKey)) additions.set(trialKey, []);
      additions.get(trialKey).push(row);
    }
    if (additions.size === 0) return;
    const next = new Map(observationLog.value);
    let rowsEvicted = 0;
    for (const [trialKey, rows] of additions) {
      const prior = next.get(trialKey) ?? { rows: [], truncated: 0, version: 0 };
      let combined = [...prior.rows, ...rows];
      let truncated = prior.truncated;
      if (combined.length > LOG_BOUND_PER_TRIAL) {
        const over = combined.length - LOG_BOUND_PER_TRIAL;
        truncated += over;
        rowsEvicted += over;
        // The trimmed rows may carry the trial's seal/terminal — bound
        // sources lost to the per-trial bound; note the marker first.
        noteDiscardedScopeBounds(trialKey, combined.slice(0, over));
        combined = combined.slice(combined.length - LOG_BOUND_PER_TRIAL);
      }
      next.set(trialKey, { rows: combined, truncated, version: prior.version + 1 });
    }
    enforceTrialBound(next);
    if (rowsEvicted > 0) {
      evictedRowsTotal += rowsEvicted;
      publishEvictions();
    }
    observationLog.value = next;
  });
}

/**
 * The trial an entity key belongs to: the bare trial key, or the trial
 * embedded in a child key ('<kind>:trial:…/<child-path>'). The embedded
 * trial key ends at its first /<repetition>/<trial_index> numeric pair —
 * the child path follows it. (The store keeps only encoded keys, not the
 * structured entity id; task ids containing a numeric/numeric segment pair
 * would be ambiguous and are outside the producer's id rules.)
 */
function trialKeyOfEntityKey(key) {
  if (key.startsWith('trial:')) return key;
  for (const prefix of ['session:', 'model_call:', 'tool:', 'verification:']) {
    if (!key.startsWith(prefix)) continue;
    const rest = key.slice(prefix.length); // trial:<profile>/<task>/<rep>/<index>/<child…>
    const match = rest.match(/\/\d+\/\d+\//);
    if (!match || match.index === undefined) return null;
    return rest.slice(0, match.index + match[0].length - 1);
  }
  return null;
}

/** The log for one trial: { rows, truncated, version } — empty when
 *  unknown. `version` increments on every append batch, including
 *  capped-length replacement arrivals. */
export function trialLog(trialKey) {
  return observationLog.value.get(trialKey) ?? { rows: [], truncated: 0, version: 0 };
}

export { childEntityKind };
