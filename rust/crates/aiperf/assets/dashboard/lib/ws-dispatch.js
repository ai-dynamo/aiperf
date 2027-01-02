// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Projection client for `aiperf.live.view.v1`.
 *
 * The browser installs a snapshot and applies bounded keyed diffs. It does not
 * reduce raw protocol-v2 events, merge phase lifecycle, compute rates or ETAs,
 * or aggregate anything: every fact it renders arrived already interpreted
 * from the server-side reducer.
 *
 * Frame rules (the wire is `crates/results/src/live_view/`):
 *
 *   - `snapshot_begin` opens a paged cut. Parts are staged, never installed;
 *     an incomplete part set can never replace a valid view.
 *   - `snapshot_part` carries one page. Its identity must match the cut, its
 *     index must be in range, its revision must equal the cut cursor (a part
 *     from a different cut is refused), and a repeated index must repeat
 *     byte-identical content (idempotent retransmission) or the cut is refused.
 *   - `snapshot_end` closes the cut. It installs only when every declared part
 *     arrived and its cursor equals the begin cursor — one frozen cut, not a
 *     mixture of two.
 *   - `diff` names the exact `base_cursor` it applies to. Schema, identity and
 *     base cursor are all checked before a single operation runs; the batch is
 *     applied to a copy, so a malformed op leaves the installed view untouched.
 *   - `reset` and `refusal` discard the cursor and resynchronize. A refusal
 *     whose reason is `schema_mismatch` or `identity_mismatch` is terminal:
 *     reconnecting would be refused identically.
 *
 * There is no client→server frame. "Request a fresh snapshot" therefore means
 * *reconnect*, which `handleFrame` reports by returning a resync directive
 * rather than sending anything.
 */

import {
  LIVE_VIEW_SCHEMA,
  MAX_DIFF_OPS,
  MAX_SNAPSHOT_PARTS,
  isDecimalString,
} from './api.js';
import {
  cursor,
  identity,
  installView,
  log,
  view,
} from './state.js';

/** Client-side resync labels. The wire carries no such frame; these name why
 *  the client is reconnecting, for the log pane. */
export const RESYNC = Object.freeze({
  SCHEMA_MISMATCH: 'schema_mismatch',
  SUBJECT_MISMATCH: 'subject_mismatch',
  IDENTITY_MISMATCH: 'identity_mismatch',
  INVALID_PARTS: 'invalid_parts',
  PART_WITHOUT_BEGIN: 'part_without_begin',
  END_WITHOUT_BEGIN: 'end_without_begin',
  INCOMPLETE_SNAPSHOT: 'incomplete_snapshot',
  SNAPSHOT_CURSOR_MISMATCH: 'snapshot_cursor_mismatch',
  CONFLICTING_DUPLICATE: 'conflicting_duplicate_part',
  DIFF_WITHOUT_SNAPSHOT: 'diff_without_snapshot',
  CURSOR_MISMATCH: 'cursor_mismatch',
  MALFORMED_DIFF: 'malformed_diff',
  UNKNOWN_FRAME: 'unknown_frame',
});

/** Reasons that will be refused identically on every reconnect. */
const TERMINAL_REFUSALS = new Set(['schema_mismatch', 'identity_mismatch', 'snapshot_unavailable']);

/** Keyed sections that a snapshot part may contribute rows to. */
const KEYED_SECTIONS = ['phases', 'metrics', 'series', 'workers', 'gpus'];

/**
 * Every diff operation tag this client implements, in contract order.
 *
 * `crates/metrics/live-view/src/diff.rs` is the owner of this vocabulary. A tag the
 * server emits that is missing here must not be silently ignored — it falls
 * into `applyDiffOps`'s refusal path — but it must also not be discovered in
 * production, because a refusal resyncs, reconnects, receives the same diff,
 * and loops forever. `tests/ui/test_dashboard_projection_client.py` pins this
 * list against the Rust enum so the skew fails in CI instead.
 */
export const DIFF_OPS = Object.freeze([
  'replace_run',
  'replace_records',
  'replace_phase',
  'remove_phase',
  'replace_metric',
  'remove_metric',
  'replace_series',
  'replace_worker',
  'remove_worker',
  'replace_gpu',
  'remove_gpu',
  'replace_coverage',
  'replace_metrics_coverage',
  'replace_omitted_gpus',
  'replace_sweep_cell',
  'remove_sweep_cell',
  'replace_sweep_run',
  'remove_sweep_run',
  'replace_sweep_plan',
  'replace_sweep_meta',
  'replace_sweep_spec',
  'replace_sweep_verdict',
]);

/** The in-flight paged cut, or null. Never installed until `snapshot_end`. */
let staging = null;

/** Drop all client-side projection state. Used by tests and by teardown. */
export function resetProjectionClient() {
  staging = null;
}

function isRecord(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

/** Clone a peer-keyed section so `__proto__` is an ordinary own row key. */
function copyKeyedRows(rows) {
  return Object.assign(Object.create(null), rows);
}

/** Two identities address the same projection incarnation. */
export function sameIdentity(a, b) {
  return isRecord(a) && isRecord(b)
    && a.subject === b.subject
    && a.id === b.id
    && a.incarnation === b.incarnation;
}

function validIdentity(value) {
  return isRecord(value)
    && (value.subject === 'run' || value.subject === 'sweep')
    && typeof value.id === 'string'
    && value.id.length > 0
    && isDecimalString(value.incarnation);
}

/** Whether a projection identity addresses the page's own `{subject, id}`. */
export function addressesSubject(identity, expected) {
  if (!isRecord(identity) || !isRecord(expected)) return false;
  if (identity.subject !== expected.subject) return false;
  // A cluster page names its run in the route, and the projection's id is the
  // controller's own host-owned identity, so the route — not this check —
  // binds the run there. A local page owns the id and must match it exactly.
  if (expected.kind === 'cluster') return true;
  return identity.id === expected.id;
}

// ---------------------------------------------------------------------------
// Snapshot assembly
// ---------------------------------------------------------------------------

function defaultRun() {
  return { terminal: { state: 'not_received' } };
}

function defaultRecords() {
  return {
    success_records: 0,
    error_records: 0,
    final_requests_completed: null,
    start_ns: null,
    records_end_ns: null,
    active: false,
    complete: false,
  };
}

function defaultMetricsCoverage() {
  return { worker_groups_observed: 0, worker_groups_expected: 0, stale_worker_groups: [] };
}

function defaultUpstreamCoverage() {
  return { lossy: false, upstream_resets: 0 };
}

function isDefaultRun(row) {
  return !isRecord(row)
    || (row.benchmark_id == null
      && row.started_at_ns == null
      && row.host_clock_ns == null
      && (row.terminal?.state ?? 'not_received') === 'not_received');
}

function isDefaultRecords(row) {
  return !isRecord(row)
    || (row.success_records === 0
      && row.error_records === 0
      && row.final_requests_completed == null
      && row.start_ns == null
      && row.records_end_ns == null
      && row.active !== true
      && row.complete !== true);
}

function isDefaultMetricsCoverage(row) {
  return !isRecord(row)
    || ((row.worker_groups_expected ?? 0) === 0
      && (row.worker_groups_observed ?? 0) === 0
      && (row.stale_worker_groups?.length ?? 0) === 0);
}

/**
 * Merge two upstream-coverage reports.
 *
 * Coverage describes what the projection has observed, so the union of two
 * observations is monotone: the later sequence wins, a loss flag on either
 * side sticks, and the larger reset count wins. Nothing is ever lost and
 * nothing is fabricated. `last_sequence` is compared as a decimal string via
 * `BigInt`, because it is a full-width integer.
 */
export function mergeUpstreamCoverage(a, b) {
  const left = isRecord(a) ? a : defaultUpstreamCoverage();
  const right = isRecord(b) ? b : defaultUpstreamCoverage();
  const leftSeq = parseSequence(left.last_sequence);
  const rightSeq = parseSequence(right.last_sequence);
  let lastSequence = null;
  if (leftSeq !== null && rightSeq !== null) {
    lastSequence = (rightSeq > leftSeq ? right : left).last_sequence;
  } else if (rightSeq !== null) {
    lastSequence = right.last_sequence;
  } else if (leftSeq !== null) {
    lastSequence = left.last_sequence;
  }
  const merged = {
    lossy: left.lossy === true || right.lossy === true,
    upstream_resets: Math.max(left.upstream_resets ?? 0, right.upstream_resets ?? 0),
  };
  if (lastSequence !== null) merged.last_sequence = lastSequence;
  return merged;
}

function parseSequence(value) {
  return isDecimalString(value) ? BigInt(value) : null;
}

/**
 * Merge a staged cut's parts into one `RunView`.
 *
 * Keyed sections are unioned in part order. The singleton sections (`run`,
 * `records`, `omitted_gpus`, metrics coverage) are taken from the first part
 * that actually carries one, so a part that contributes only rows never
 * overwrites a header. Upstream coverage is seeded from the cut's own
 * `snapshot_begin.coverage` — a publisher may legally declare it only there —
 * and then merged with each part's, so neither level can silently drop it.
 * `revision` is the cut's cursor: the parts of one snapshot describe one
 * revision.
 *
 * Exported for tests; the caller has already validated part count, identity
 * and the cut cursor.
 */
export function assembleSnapshot(cut) {
  const parts = [...cut.parts.entries()].sort((a, b) => a[0] - b[0]).map(([, part]) => part);
  if (parts.length === 0) return null;

  // A sweep cut carries `SweepView` parts; the run shape below is not a
  // container a sweep's facts can be poured into.
  if (cut.identity?.subject === 'sweep') return assembleSweepSnapshot(cut, parts);

  const merged = {
    identity: cut.identity,
    run: defaultRun(),
    phases: copyKeyedRows(),
    records: defaultRecords(),
    metrics: copyKeyedRows(),
    series: copyKeyedRows(),
    workers: copyKeyedRows(),
    gpus: copyKeyedRows(),
    omitted_gpus: 0,
    metrics_coverage: defaultMetricsCoverage(),
    coverage: mergeUpstreamCoverage(cut.coverage, null),
    revision: cut.cursor,
  };

  for (const part of parts) {
    for (const section of KEYED_SECTIONS) {
      const rows = part?.[section];
      if (isRecord(rows)) Object.assign(merged[section], rows);
    }
    if (isDefaultRun(merged.run) && !isDefaultRun(part?.run)) merged.run = part.run;
    if (isDefaultRecords(merged.records) && !isDefaultRecords(part?.records)) merged.records = part.records;
    if (merged.omitted_gpus === 0 && (part?.omitted_gpus ?? 0) > 0) merged.omitted_gpus = part.omitted_gpus;
    if (isDefaultMetricsCoverage(merged.metrics_coverage) && !isDefaultMetricsCoverage(part?.metrics_coverage)) {
      merged.metrics_coverage = part.metrics_coverage;
    }
    merged.coverage = mergeUpstreamCoverage(merged.coverage, part?.coverage);
  }
  return merged;
}

/**
 * Merge a staged cut's parts into one sweep view.
 *
 * Each part is a serialized `SweepView` (`crates/metrics/live-view/src/sweep.rs`), and
 * its sections land under the `sweep_*` keys the state module exposes. The
 * keyed sections (`cells`, `trials`) are unioned in part order, exactly as the
 * run path unions its own keyed sections. The singletons are taken from the
 * first part that carries one — every part of one cut describes the same
 * revision, so they agree — except `finished`, which is monotone: a part the
 * controller declared finished sticks. `identity`, `coverage` and `revision`
 * are carried exactly as the run path carries them.
 */
function assembleSweepSnapshot(cut, parts) {
  const merged = {
    identity: cut.identity,
    sweep_meta: null,
    sweep_spec: null,
    sweep_verdict: null,
    sweep_host_observed_best: null,
    sweep_params: [],
    sweep_order: null,
    sweep_trials_per_cell: null,
    sweep_finished: false,
    sweep_cooldown_seconds: null,
    sweep_cells: copyKeyedRows(),
    sweep_trials: copyKeyedRows(),
    coverage: mergeUpstreamCoverage(cut.coverage, null),
    revision: cut.cursor,
  };

  for (const part of parts) {
    if (merged.sweep_meta === null && isRecord(part?.meta)) merged.sweep_meta = part.meta;
    if (merged.sweep_spec === null && isRecord(part?.spec)) merged.sweep_spec = part.spec;
    if (merged.sweep_verdict === null && isRecord(part?.verdict)) merged.sweep_verdict = part.verdict;
    if (merged.sweep_host_observed_best === null && isRecord(part?.host_observed_best)) {
      merged.sweep_host_observed_best = part.host_observed_best;
    }
    if (merged.sweep_params.length === 0 && Array.isArray(part?.params)) merged.sweep_params = part.params;
    if (merged.sweep_order === null && typeof part?.order === 'string') merged.sweep_order = part.order;
    if (merged.sweep_trials_per_cell === null && Number.isInteger(part?.trials_per_cell)) {
      merged.sweep_trials_per_cell = part.trials_per_cell;
    }
    if (part?.finished === true) merged.sweep_finished = true;
    if (merged.sweep_cooldown_seconds === null && typeof part?.cooldown_seconds === 'number') {
      merged.sweep_cooldown_seconds = part.cooldown_seconds;
    }
    if (isRecord(part?.cells)) Object.assign(merged.sweep_cells, part.cells);
    if (isRecord(part?.trials)) Object.assign(merged.sweep_trials, part.trials);
    merged.coverage = mergeUpstreamCoverage(merged.coverage, part?.coverage);
  }
  return merged;
}

// ---------------------------------------------------------------------------
// Diff application
// ---------------------------------------------------------------------------

function requireKey(op) {
  if (typeof op.key !== 'string' || op.key.length === 0) {
    throw new Error(`${op.op} carried no key`);
  }
  return op.key;
}

function requireRow(op) {
  if (!isRecord(op.row)) throw new Error(`${op.op} carried no row`);
  return op.row;
}

/**
 * Apply one diff batch to a copy of `current`.
 *
 * Operations run in order against the copy, so a batch that fails partway
 * throws with the installed view untouched. Row ordering is data, not object
 * order: each operation names its own key. A removal of a key that is already
 * absent is a no-op — the base-cursor check has already established that the
 * client and server agree on the base.
 *
 * `replace_coverage` replaces the upstream report but never clears loss the
 * installed view already carries. A degraded snapshot omits rows that no later
 * diff restores, and the projection's own loss never clears within an
 * incarnation, so only installing a new snapshot can clear `lossy`.
 *
 * Exported for tests.
 */
export function applyDiffOps(current, ops) {
  if (!isRecord(current)) throw new Error('no installed view to apply a diff to');
  if (!Array.isArray(ops)) throw new Error('diff batch is not an array');

  const next = {
    ...current,
    phases: copyKeyedRows(current.phases),
    metrics: copyKeyedRows(current.metrics),
    series: copyKeyedRows(current.series),
    workers: copyKeyedRows(current.workers),
    gpus: copyKeyedRows(current.gpus),
  };

  for (const op of ops) {
    if (!isRecord(op)) throw new Error('diff operation is not an object');
    switch (op.op) {
      case 'replace_run':
        next.run = requireRow(op);
        break;
      case 'replace_records':
        next.records = requireRow(op);
        break;
      case 'replace_phase':
        next.phases[requireKey(op)] = requireRow(op);
        break;
      case 'remove_phase':
        delete next.phases[requireKey(op)];
        break;
      case 'replace_metric':
        next.metrics[requireKey(op)] = requireRow(op);
        break;
      case 'remove_metric':
        delete next.metrics[requireKey(op)];
        break;
      case 'replace_series':
        if (typeof op.tag !== 'string' || op.tag.length === 0) {
          throw new Error('replace_series carried no tag');
        }
        if (!isRecord(op.series)) throw new Error('replace_series carried no series');
        next.series[op.tag] = op.series;
        break;
      case 'replace_worker':
        next.workers[requireKey(op)] = requireRow(op);
        break;
      case 'remove_worker':
        delete next.workers[requireKey(op)];
        break;
      case 'replace_gpu':
        next.gpus[requireKey(op)] = requireRow(op);
        break;
      case 'remove_gpu':
        delete next.gpus[requireKey(op)];
        break;
      case 'replace_coverage':
        if (!isRecord(op.coverage)) throw new Error('replace_coverage carried no coverage');
        next.coverage = mergeUpstreamCoverage(next.coverage, op.coverage);
        break;
      case 'replace_metrics_coverage':
        if (!isRecord(op.coverage)) throw new Error('replace_metrics_coverage carried no coverage');
        next.metrics_coverage = op.coverage;
        break;
      case 'replace_omitted_gpus':
        if (!Number.isInteger(op.omitted_gpus) || op.omitted_gpus < 0) {
          throw new Error('replace_omitted_gpus carried no count');
        }
        next.omitted_gpus = op.omitted_gpus;
        break;
      // Sweep sections. The wire carries these facts and the client must not
      // silently drop them: the vocabulary pin in the test suite is what keeps
      // the two in step.
      case 'replace_sweep_cell':
        next.sweep_cells = copyKeyedRows(next.sweep_cells);
        next.sweep_cells[op.key] = op.row;
        break;
      case 'remove_sweep_cell': {
        const cells = copyKeyedRows(next.sweep_cells);
        delete cells[op.key];
        next.sweep_cells = cells;
        break;
      }
      case 'replace_sweep_run':
        next.sweep_trials = copyKeyedRows(next.sweep_trials);
        next.sweep_trials[op.key] = op.row;
        break;
      case 'remove_sweep_run': {
        const trials = copyKeyedRows(next.sweep_trials);
        delete trials[op.key];
        next.sweep_trials = trials;
        break;
      }
      case 'replace_sweep_plan':
        next.sweep_params = op.params;
        next.sweep_order = op.order ?? null;
        next.sweep_trials_per_cell = op.trials_per_cell ?? null;
        next.sweep_finished = op.finished;
        break;
      case 'replace_sweep_meta':
        if (!isRecord(op.meta)) throw new Error('replace_sweep_meta carried no meta');
        next.sweep_meta = op.meta;
        break;
      case 'replace_sweep_spec':
        if (!isRecord(op.spec)) throw new Error('replace_sweep_spec carried no spec');
        next.sweep_spec = op.spec;
        break;
      case 'replace_sweep_verdict':
        if (!isRecord(op.verdict)) throw new Error('replace_sweep_verdict carried no verdict');
        next.sweep_verdict = op.verdict;
        break;
      default:
        throw new Error(`unknown diff operation ${JSON.stringify(op.op)}`);
    }
  }
  return next;
}

// ---------------------------------------------------------------------------
// Frame handling
// ---------------------------------------------------------------------------

/** Discard the cut and the held cursor, log why, and tell the caller to
 *  reconnect. The installed view is deliberately kept on screen: a
 *  resynchronizing client shows its last known state, never a blank page. */
function resync(reason, message, terminal = false) {
  staging = null;
  cursor.value = null;
  log({ severity: terminal ? 'error' : 'warn', category: 'resync', message });
  return { resync: reason, terminal };
}

function onSnapshotBegin(frame, expected) {
  if (frame.schema !== LIVE_VIEW_SCHEMA) {
    return resync(RESYNC.SCHEMA_MISMATCH,
      `snapshot schema ${JSON.stringify(frame.schema)} is not ${LIVE_VIEW_SCHEMA}`);
  }
  if (!validIdentity(frame.identity)) {
    return resync(RESYNC.IDENTITY_MISMATCH, 'snapshot_begin carried no usable projection identity');
  }
  // The page already knows which subject it opened; a stream describing a
  // different one is a routing error, and rendering it would silently show
  // another run's data.
  if (expected !== null && !addressesSubject(frame.identity, expected)) {
    return resync(RESYNC.IDENTITY_MISMATCH,
      `snapshot describes ${frame.identity.subject} ${JSON.stringify(frame.identity.id)}, `
      + `not the ${expected.subject} ${JSON.stringify(expected.id)} this page opened`);
  }
  const partsTotal = frame.parts_total;
  if (!Number.isInteger(partsTotal) || partsTotal < 1 || partsTotal > MAX_SNAPSHOT_PARTS) {
    return resync(RESYNC.INVALID_PARTS,
      `snapshot declares ${JSON.stringify(partsTotal)} parts (allowed 1..${MAX_SNAPSHOT_PARTS})`);
  }
  if (!isDecimalString(frame.cursor)) {
    return resync(RESYNC.SCHEMA_MISMATCH, 'snapshot_begin carried no decimal cursor');
  }
  staging = {
    identity: frame.identity,
    cursor: frame.cursor,
    coverage: frame.coverage ?? null,
    partsTotal,
    parts: new Map(),
  };
  log({ severity: 'info', category: 'snapshot',
        message: `snapshot begin: ${partsTotal} part(s) at revision ${frame.cursor}` });
  return null;
}

function onSnapshotPart(frame) {
  if (!staging) {
    return resync(RESYNC.PART_WITHOUT_BEGIN, 'snapshot_part arrived before snapshot_begin');
  }
  const index = frame.index;
  if (!Number.isInteger(index) || index < 0 || index >= staging.partsTotal) {
    return resync(RESYNC.INVALID_PARTS,
      `snapshot_part index ${JSON.stringify(index)} is outside 0..${staging.partsTotal - 1}`);
  }
  // The page carries its own subject's view: the envelope family names its
  // members for what they observe, so a part states which subject it belongs
  // to and a mismatched subject is refused rather than merged.
  const payload = frame.payload;
  if (!isRecord(payload) || !isRecord(payload.view)) {
    return resync(RESYNC.SCHEMA_MISMATCH, `snapshot_part ${index} carried no view`);
  }
  if (payload.subject !== staging.identity.subject) {
    return resync(RESYNC.SUBJECT_MISMATCH,
      `snapshot_part ${index} carries a ${JSON.stringify(payload.subject)} view for a ${JSON.stringify(staging.identity.subject)} projection`);
  }
  const part = payload.view;
  if (!sameIdentity(part.identity, staging.identity)) {
    return resync(RESYNC.IDENTITY_MISMATCH, `snapshot_part ${index} addresses a different projection`);
  }
  if (part.revision !== staging.cursor) {
    return resync(RESYNC.SNAPSHOT_CURSOR_MISMATCH,
      `snapshot_part ${index} revision ${part.revision} does not match snapshot_begin cursor ${staging.cursor}`);
  }
  const existing = staging.parts.get(index);
  if (existing !== undefined) {
    // Identical retransmission is idempotent; conflicting content is a
    // contract failure, because the client cannot know which cut is real.
    if (JSON.stringify(existing) === JSON.stringify(part)) return null;
    return resync(RESYNC.CONFLICTING_DUPLICATE,
      `snapshot_part ${index} was delivered twice with different content`);
  }
  staging.parts.set(index, part);
  return null;
}

function onSnapshotEnd(frame) {
  if (!staging) {
    return resync(RESYNC.END_WITHOUT_BEGIN, 'snapshot_end arrived before snapshot_begin');
  }
  if (!isDecimalString(frame.cursor)) {
    return resync(RESYNC.SCHEMA_MISMATCH, 'snapshot_end carried no decimal cursor');
  }
  if (staging.parts.size !== staging.partsTotal) {
    // An incomplete part set must never replace a valid view.
    return resync(RESYNC.INCOMPLETE_SNAPSHOT,
      `snapshot ended with ${staging.parts.size} of ${staging.partsTotal} parts`);
  }
  if (frame.cursor !== staging.cursor) {
    return resync(RESYNC.SNAPSHOT_CURSOR_MISMATCH,
      `snapshot_end cursor ${frame.cursor} does not match snapshot_begin cursor ${staging.cursor}`);
  }

  const assembled = assembleSnapshot(staging);
  if (assembled === null) {
    return resync(RESYNC.INCOMPLETE_SNAPSHOT, 'snapshot parts could not be assembled');
  }
  const cutIdentity = staging.identity;
  const parts = staging.partsTotal;
  staging = null;

  installView(assembled);
  identity.value = cutIdentity;
  cursor.value = frame.cursor;
  log({ severity: 'info', category: 'snapshot',
        message: `snapshot installed: ${parts} part(s), revision ${frame.cursor}` });
  return null;
}

function onDiff(frame) {
  if (frame.schema !== LIVE_VIEW_SCHEMA) {
    return resync(RESYNC.SCHEMA_MISMATCH,
      `diff schema ${JSON.stringify(frame.schema)} is not ${LIVE_VIEW_SCHEMA}`);
  }
  // A frame from a foreign projection is refused whichever state this client
  // happens to be in. With no installed projection there is nothing to
  // contradict, so the missing-snapshot check below reports instead.
  if (identity.value !== null && !sameIdentity(frame.identity, identity.value)) {
    return resync(RESYNC.IDENTITY_MISMATCH, 'diff addresses a different projection than the installed view');
  }
  const current = view.value;
  if (!current) {
    return resync(RESYNC.DIFF_WITHOUT_SNAPSHOT, 'diff arrived before any snapshot was installed');
  }
  if (!isDecimalString(frame.base_cursor) || frame.base_cursor !== cursor.value) {
    return resync(RESYNC.CURSOR_MISMATCH,
      `diff base_cursor ${JSON.stringify(frame.base_cursor)} is not the held cursor ${JSON.stringify(cursor.value)}`);
  }
  const ops = frame.batch?.ops;
  if (!Array.isArray(ops)) {
    return resync(RESYNC.MALFORMED_DIFF, 'diff carried no operation batch');
  }
  if (ops.length > MAX_DIFF_OPS) {
    return resync(RESYNC.MALFORMED_DIFF, `diff carried ${ops.length} operations (max ${MAX_DIFF_OPS})`);
  }
  if (!isDecimalString(frame.cursor)) {
    return resync(RESYNC.MALFORMED_DIFF, 'diff carried no decimal cursor');
  }

  let next;
  try {
    next = applyDiffOps(current, ops);
  } catch (error) {
    // Atomic: the installed view is untouched, so the client resynchronizes
    // instead of rendering a partially applied batch.
    return resync(RESYNC.MALFORMED_DIFF, `diff could not be applied: ${error.message}`);
  }
  next.revision = frame.cursor;

  installView(next);
  cursor.value = frame.cursor;
  return null;
}

function onReset(frame) {
  const reason = typeof frame.reason === 'string' ? frame.reason : 'unknown';
  return resync(`reset:${reason}`, `server reset (${reason}) — requesting a fresh snapshot`);
}

function onRefusal(frame) {
  const reason = typeof frame.reason === 'string' ? frame.reason : 'unknown';
  const detail = typeof frame.detail === 'string' && frame.detail.length > 0
    ? ` — ${frame.detail}`
    : '';
  const terminal = TERMINAL_REFUSALS.has(reason);
  return resync(`refusal:${reason}`,
    `subscription refused (${reason})${detail}`, terminal);
}

/**
 * Handle one decoded frame.
 *
 * `expected` is the `{ subject, id }` the page opened, when known: a stream
 * describing any other subject is refused rather than rendered.
 *
 * Returns null when the frame was installed or applied, or a directive
 * `{ resync, terminal }` when the connection must be re-established. It never
 * throws for a wire-level problem: a bad frame resynchronizes, it does not
 * take the page down.
 */
export function handleFrame(frame, expected = null) {
  if (!isRecord(frame)) {
    log({ severity: 'warn', category: 'ws', message: 'ignored a frame that was not an object' });
    return null;
  }
  switch (frame.frame) {
    case 'snapshot_begin':
      return onSnapshotBegin(frame, expected);
    case 'snapshot_part':
      return onSnapshotPart(frame);
    case 'snapshot_end':
      return onSnapshotEnd(frame);
    case 'diff':
      return onDiff(frame);
    case 'reset':
      return onReset(frame);
    case 'refusal':
      return onRefusal(frame);
    default:
      return resync(RESYNC.UNKNOWN_FRAME,
        `unknown frame kind ${JSON.stringify(frame.frame)} — requesting a fresh snapshot`);
  }
}
