// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Pure derivation helpers for the trial workbench.
 *
 * This module imports nothing: it runs both in the browser (via the
 * components) and under plain `node` for fixture-driven checks. Every
 * function treats payload content as untrusted text — no HTML, no Markdown,
 * no ANSI interpretation; previews are bounded and control characters are
 * stripped (except \n and \t) so hostile payload text cannot alter layout.
 *
 * Entity-key encoding mirrors the `trial`/`session`/`model_call`/
 * `tool_invocation`/`verification` arms of `entityKey` in ../../lib/store.js
 * (the store's format is the compatibility surface; do not diverge):
 *   trial:<profile>/<task>/<repetition>/<trial_index>
 *   session:<trialKey>/<session>
 *   model_call:<trialKey>/<session>/<call_index>
 *   tool:<trialKey>/<session>/<invocation>
 *   verification:<trialKey>/<generation>
 */

export const WORKBENCH_TABS = Object.freeze([
  'transcript',
  'timeline',
  'verification',
  'artifacts',
  'metadata',
]);

/** entityKey-compatible string for a structured TrialKey. */
export function trialEntityKey(trial) {
  const t = trial.repetition;
  return `trial:${t.endpoint_profile_id}/${t.task_id}/${t.repetition_index}/${trial.trial_index}`;
}

/**
 * Parse a trial entity key back into its identity parts. Task ids may
 * contain '/', so profile is taken from the left and the numeric repetition
 * and trial index from the right; the middle is the task.
 */
export function parseTrialKey(key) {
  if (typeof key !== 'string' || !key.startsWith('trial:')) return null;
  const rest = key.slice('trial:'.length);
  const segments = rest.split('/');
  if (segments.length < 4) return null;
  const index = Number(segments[segments.length - 1]);
  const repetition = Number(segments[segments.length - 2]);
  if (!Number.isInteger(index) || !Number.isInteger(repetition)) return null;
  return {
    profile: segments[0],
    task: segments.slice(1, segments.length - 2).join('/'),
    repetition,
    index,
  };
}

/**
 * The child-entity kind of `key` relative to `trialKey`, or null when the
 * key is not the trial itself nor parented under it. Child kinds are
 * prefix-tested ('session:' + trialKey + '/') rather than parsed, so ids
 * containing separators cannot escape the parent.
 */
export function childEntityKind(key, trialKey) {
  if (key === trialKey) return 'trial';
  for (const kind of ['session', 'model_call', 'tool', 'verification']) {
    if (key.startsWith(`${kind}:${trialKey}/`)) {
      return kind === 'tool' ? 'tool_invocation' : kind;
    }
  }
  return null;
}

/**
 * Collect the retained entity rows for one trial from the store's entities
 * map (key → { revision, authority, payload, observedAtNs, journal }).
 * Returns the trial row plus child rows grouped by kind, each as
 * { key, revision, authority, payload, observedAtNs, journal }.
 */
export function collectTrialEntities(entitiesMap, trialKey) {
  const out = {
    trial: null,
    sessions: [],
    modelCalls: [],
    toolInvocations: [],
    verifications: [],
  };
  for (const [key, value] of entitiesMap) {
    const kind = childEntityKind(key, trialKey);
    if (kind === null) continue;
    const row = { key, ...value };
    switch (kind) {
      case 'trial':
        out.trial = row;
        break;
      case 'session':
        out.sessions.push(row);
        break;
      case 'model_call':
        out.modelCalls.push(row);
        break;
      case 'tool_invocation':
        out.toolInvocations.push(row);
        break;
      case 'verification':
        out.verifications.push(row);
        break;
    }
  }
  const byKey = (a, b) => (a.key < b.key ? -1 : a.key > b.key ? 1 : 0);
  out.sessions.sort(byKey);
  out.modelCalls.sort(byKey);
  out.toolInvocations.sort(byKey);
  out.verifications.sort(byKey);
  return out;
}

/**
 * All known trial keys in stable identity order (profile, task, repetition,
 * trial index). Sources: the snapshot's structured trial/live-trial rows
 * first (no key parsing needed), then any trial entities seen on the
 * stream (which include superseded retries the snapshot no longer lists).
 */
export function orderedTrialKeys(snapshotValue, entitiesMap) {
  const keys = new Set();
  if (snapshotValue) {
    for (const summary of snapshotValue.live_trials ?? []) {
      if (summary.trial) keys.add(trialEntityKey(summary.trial));
    }
    for (const trial of snapshotValue.repetitions ?? []) {
      const state = trial.state;
      const index = state?.trial_index;
      if (trial.repetition && Number.isInteger(index)) {
        keys.add(
          `trial:${trial.repetition.endpoint_profile_id}/${trial.repetition.task_id}/${trial.repetition.repetition_index}/${index}`,
        );
      }
    }
  }
  for (const key of entitiesMap.keys()) {
    if (parseTrialKey(key)) keys.add(key);
  }
  return [...keys].sort(compareTrialKeys);
}

function compareTrialKeys(a, b) {
  const pa = parseTrialKey(a);
  const pb = parseTrialKey(b);
  if (!pa || !pb) return a < b ? -1 : a > b ? 1 : 0;
  if (pa.profile !== pb.profile) return pa.profile < pb.profile ? -1 : 1;
  if (pa.task !== pb.task) return pa.task < pb.task ? -1 : 1;
  if (pa.repetition !== pb.repetition) return pa.repetition - pb.repetition;
  return pa.index - pb.index;
}

/** The previous/next trial key around `trialKey`, or null at the ends. */
export function neighborTrialKey(orderedKeys, trialKey, direction) {
  const i = orderedKeys.indexOf(trialKey);
  if (i < 0) return null;
  const j = i + direction;
  return j >= 0 && j < orderedKeys.length ? orderedKeys[j] : null;
}

// ---------------------------------------------------------------------------
// Journal-position ordering. Committed lifecycle facts carry their durable
// journal position ({ generation, seq }) on the log row. The journal-repair
// path can deliver an older terminal AFTER a newer verify-only start, so
// arrival order is never authoritative for committed facts — the journal
// position is. A terminal with an EARLIER journal position than the current
// execution's start is retained history and must not finish the current
// execution.
// ---------------------------------------------------------------------------

/**
 * Order two observation-log rows by committed journal position. Two journaled
 * rows order by (generation, seq). A journaled row outranks an unjournaled
 * one: a committed row without a journal position violates the wire contract
 * and must never outrank a positioned fact. Two unjournaled rows fall back to
 * their arrival index — the only order left. Returns negative when
 * (a, indexA) precedes (b, indexB), positive when it follows.
 */
export function compareRowsByJournalPosition(a, indexA, b, indexB) {
  const ja = a?.journal && typeof a.journal.seq === 'number' ? a.journal : null;
  const jb = b?.journal && typeof b.journal.seq === 'number' ? b.journal : null;
  if (ja && jb) {
    const generationA = typeof ja.generation === 'number' ? ja.generation : 0;
    const generationB = typeof jb.generation === 'number' ? jb.generation : 0;
    if (generationA !== generationB) return generationA - generationB;
    return ja.seq - jb.seq;
  }
  if (ja) return 1;
  if (jb) return -1;
  return indexA - indexB;
}

/** Selection accumulator: the journal-newer of the current { row, index }
 *  selection and the candidate row (ties keep the candidate — later arrival
 *  at an indistinguishable position is the newer observation). */
export function journalNewerSelection(current, row, index) {
  if (!current) return { row, index };
  return compareRowsByJournalPosition(row, index, current.row, current.index) >= 0
    ? { row, index }
    : current;
}

/** True when selection a sits strictly after selection b in journal order. */
export function journalSelectionAfter(a, b) {
  return compareRowsByJournalPosition(a.row, a.index, b.row, b.index) > 0;
}

/**
 * Compare two bare journal positions ({ generation, seq }): negative when a
 * precedes b, positive when it follows. A missing generation reads as 0.
 */
export function compareJournalPositions(a, b) {
  const generationA = typeof a?.generation === 'number' ? a.generation : 0;
  const generationB = typeof b?.generation === 'number' ? b.generation : 0;
  if (generationA !== generationB) return generationA - generationB;
  return (typeof a?.seq === 'number' ? a.seq : 0) - (typeof b?.seq === 'number' ? b.seq : 0);
}

/**
 * The journal-newest row of `rows`, or null for an empty list. Committed
 * lifecycle facts order by their journal position, never arrival order:
 * journal repair can deliver an older fact after a newer one (the store's
 * per-dimension guards accept every unseen position), and the older fact is
 * retained history, not the current record. Unjournaled rows fall back to
 * arrival order — the only order left.
 */
export function journalLatestRow(rows) {
  let selection = null;
  for (let i = 0; i < rows.length; i += 1) {
    selection = journalNewerSelection(selection, rows[i], i);
  }
  return selection?.row ?? null;
}

/**
 * Entity key → the row id that anchors the entity in the transcript feed:
 * the entity's FIRST retained observation row (its start fact while
 * retained), which is where a cross-tab entity selection lands. Timeline
 * bars and the sessions tree select entity keys while transcript rows select
 * their own row ids, so an entity selection otherwise finds no row to
 * highlight or scroll to. The bare trial key anchors to its first
 * trial-level row. Rows are oldest-first, so the first match wins; the
 * selection itself is never rewritten (Back and the URL keep the user's
 * entity identity).
 */
export function entityAnchorRowIds(logRows, trialKey) {
  const anchors = new Map();
  for (const row of logRows ?? []) {
    if (typeof row?.key !== 'string' || row.id === null || row.id === undefined) continue;
    if (row.key !== trialKey && !spanKeyParts(row.key, trialKey)) continue;
    if (!anchors.has(row.key)) anchors.set(row.key, row.id);
  }
  return anchors;
}

// ---------------------------------------------------------------------------
// Time formatting. All formatting is explicit about which clock a value came
// from; nothing here mixes producer and browser clocks (callers anchor).
// ---------------------------------------------------------------------------

/** A duration in ns → compact text: "182ms", "1.82s", "2:14", "1:02:03". */
export function formatDurationNs(ns) {
  if (ns === null || ns === undefined || !Number.isFinite(ns)) return null;
  if (ns < 0) return '0s';
  if (ns < 1_000) return `${ns}ns`;
  if (ns < 1_000_000) return `${Math.round(ns / 1_000)}µs`;
  if (ns < 1_000_000_000) {
    const ms = ns / 1_000_000;
    return `${ms >= 100 ? Math.round(ms) : ms.toFixed(1).replace(/\.0$/, '')}ms`;
  }
  const seconds = ns / 1_000_000_000;
  if (seconds < 60) {
    return `${seconds >= 10 ? seconds.toFixed(1) : seconds.toFixed(2).replace(/0$/, '')}s`;
  }
  const totalSeconds = Math.floor(seconds);
  const m = Math.floor(totalSeconds / 60);
  const s = totalSeconds % 60;
  if (m < 60) return `${m}:${String(s).padStart(2, '0')}`;
  const h = Math.floor(m / 60);
  return `${h}:${String(m % 60).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

/** An age (ns, always non-negative) → "12s", "2:14", "1:02:03". */
export function formatAgeNs(ns) {
  if (ns === null || ns === undefined || !Number.isFinite(ns)) return null;
  if (ns < 1_000_000_000) return '<1s';
  return formatDurationNs(ns);
}

/** A wall time in ns since epoch → "12:06:01 UTC". */
export function formatClockNs(ns) {
  if (ns === null || ns === undefined || !Number.isFinite(ns)) return null;
  const date = new Date(Math.trunc(ns / 1_000_000));
  if (Number.isNaN(date.getTime())) return null;
  return `${date.toISOString().slice(11, 19)} UTC`;
}

// ---------------------------------------------------------------------------
// Payload classification. Renderers use these labels; they never invent a
// score or a stop reason.
// ---------------------------------------------------------------------------

const STAGE_LABELS = Object.freeze({
  provision: 'Provisioning',
  agent: 'Agent',
  oracle: 'Oracle',
  freeze: 'Freeze',
  verify: 'Verification',
  teardown: 'Teardown',
});

const STAGE_ICONS = Object.freeze({
  provision: '◔',
  agent: '▶',
  oracle: '◆',
  freeze: '▣',
  verify: '✦',
  teardown: '■',
});

export function stageLabel(stage) {
  return STAGE_LABELS[stage] ?? `Stage: ${String(stage)}`;
}

export function stageIcon(stage) {
  return STAGE_ICONS[stage] ?? '•';
}

/**
 * Normalize an AgentStopReason from any of its observed encodings:
 *  - the wire's serde external tagging: "submitted" or {"provider_failed":
 *    {"class": "auth"}}
 *  - the sample fixture's {kind, ...fields} object form.
 * Returns { kind, label, detail } or null when absent.
 */
export function stopInfo(stop) {
  if (stop === null || stop === undefined) return null;
  let kind;
  let fields = {};
  if (typeof stop === 'string') {
    kind = stop;
  } else if (typeof stop === 'object') {
    if (typeof stop.kind === 'string') {
      kind = stop.kind;
      fields = { ...stop };
      delete fields.kind;
    } else {
      const keys = Object.keys(stop);
      if (keys.length !== 1) return { kind: 'unknown', label: 'Unknown stop', detail: '' };
      kind = keys[0];
      fields = stop[kind] && typeof stop[kind] === 'object' ? stop[kind] : {};
    }
  } else {
    return { kind: 'unknown', label: 'Unknown stop', detail: '' };
  }
  switch (kind) {
    case 'submitted':
      return { kind, label: 'Submitted', detail: 'agent called submit' };
    case 'limit':
      return {
        kind,
        label: 'Limit reached',
        detail: fields.limit ? `limit: ${String(fields.limit)}` : '',
      };
    case 'context_overflow':
      return { kind, label: 'Context overflow', detail: '' };
    case 'format_errors':
      return {
        kind,
        label: 'Format errors',
        detail: fields.consecutive !== undefined ? `${fields.consecutive} consecutive` : '',
      };
    case 'provider_failed':
      return {
        kind,
        label: 'Provider failed',
        detail: fields.class ? `class: ${String(fields.class)}` : '',
      };
    case 'sandbox_lost':
      return { kind, label: 'Sandbox lost', detail: 'never graded' };
    case 'cancelled':
      return {
        kind,
        label: 'Cancelled',
        detail: fields.source ? `source: ${summarizeValue(fields.source)}` : 'requested is not proved',
      };
    case 'harness_fault':
      return {
        kind,
        label: 'Harness fault',
        detail: fields.code ? `code: ${String(fields.code)}` : '',
      };
    default:
      return { kind, label: `Stop: ${kind}`, detail: '' };
  }
}

/**
 * A classification (serde tag = kind) → { kind, label, passed|null,
 * authority|null, integrityWarning }.
 */
export function classificationInfo(classification) {
  if (!classification || typeof classification !== 'object') return null;
  const kind = classification.kind;
  switch (kind) {
    case 'scored':
      return {
        kind,
        label: classification.passed ? 'Scored · passed' : 'Scored · failed',
        passed: classification.passed === true,
        authority: classification.authority ?? null,
        integrityWarning: false,
      };
    case 'excluded':
      return {
        kind,
        label: `Excluded (${summarizeValue(classification.reason)})`,
        passed: null,
        authority: null,
        integrityWarning: false,
      };
    case 'unscored':
      return {
        kind,
        label: `Unscored (${summarizeValue(classification.reason)})`,
        passed: null,
        authority: null,
        integrityWarning: false,
      };
    case 'infrastructure_failed':
      return {
        kind,
        label: `Infrastructure failed (${summarizeValue(classification.cause)})`,
        passed: null,
        authority: null,
        integrityWarning: false,
      };
    case 'harness_fault':
      return {
        kind,
        label: `Harness fault (${summarizeValue(classification.code)})`,
        passed: null,
        authority: null,
        integrityWarning: true,
      };
    default:
      return {
        kind: kind ?? 'unknown',
        label: `Classification: ${String(kind ?? 'unknown')}`,
        passed: null,
        authority: null,
        integrityWarning: false,
      };
  }
}

/**
 * Bounded, layout-safe summary of an arbitrary reason/cause/code value:
 * strings pass through (sanitized), tagged objects show their kind, anything
 * else is bounded JSON. Never throws on hostile shapes.
 */
export function summarizeValue(value, limit = 80) {
  if (value === null || value === undefined) return 'unspecified';
  let text;
  if (typeof value === 'string') {
    text = value;
  } else if (typeof value === 'object' && typeof value.kind === 'string') {
    text = value.kind;
  } else {
    try {
      text = JSON.stringify(value);
    } catch {
      text = String(value);
    }
  }
  const clean = sanitizeText(text);
  return clean.length > limit ? `${clean.slice(0, limit)}…` : clean;
}

/** Strip control characters (except \n and \t); the result renders as text. */
export function sanitizeText(text) {
  // eslint-disable-next-line no-control-regex
  return String(text).replace(/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/g, '�');
}

/**
 * Progressive-disclosure preview: bounded sanitized text plus the original
 * size in bytes so truncation is stated, never silent.
 */
export function previewText(value, limit = 160) {
  let raw;
  if (typeof value === 'string') {
    raw = value;
  } else {
    try {
      raw = JSON.stringify(value);
    } catch {
      raw = String(value);
    }
  }
  const clean = sanitizeText(raw);
  const originalBytes = new TextEncoder().encode(raw).length;
  if (clean.length <= limit) {
    return { text: clean, originalBytes, truncated: false };
  }
  return { text: `${clean.slice(0, limit)}…`, originalBytes, truncated: true };
}

/**
 * Provider-usage state of a settled call: reported (with numbers), partial
 * (defensive: a field is missing), or absent. Absent is never rendered as 0.
 */
export function usageInfo(usage) {
  if (usage === null || usage === undefined) return { state: 'absent' };
  const fields = ['prompt_tokens', 'cached_prompt_tokens', 'completion_tokens'];
  const missing = fields.filter((f) => typeof usage[f] !== 'number');
  if (missing.length > 0) return { state: 'partial', usage, missing };
  return { state: 'reported', usage };
}

// ---------------------------------------------------------------------------
// Span entities: sessions, per-call model spans, tool invocations.
// The store keeps the latest fact per entity key while the observation log
// keeps the accepted succession; folding the succession per entity yields the
// span's current state (started / first token observed / settled). A span
// whose settle never arrived is bounded by its scope's end — its session's
// stop, else the agent-stage seal (the seal proves agent execution ended
// before verification), else the trial's terminal — and renders
// "settlement not observed": an explicitly unknown duration, never a fake
// one and never silently running. Producer timing (envelope.producer) and
// observer receipt time are different clocks: a span's two endpoints come
// from one clock or the row is labelled for the mix and shows no duration.
// ---------------------------------------------------------------------------

/**
 * Parse a span entity key relative to its trial key:
 *   session:<trialKey>/<session>
 *   model_call:<trialKey>/<session>/<call_index>
 *   tool:<trialKey>/<session>/<invocation>
 * Session ids are producer-minted path elements (AgentPath strings such as
 * "[]" and "[0]") and never contain '/'.
 */
export function spanKeyParts(key, trialKey) {
  if (typeof key !== 'string' || typeof trialKey !== 'string') return null;
  const sessionPrefix = `session:${trialKey}/`;
  const callPrefix = `model_call:${trialKey}/`;
  const toolPrefix = `tool:${trialKey}/`;
  if (key.startsWith(sessionPrefix)) {
    const sessionId = key.slice(sessionPrefix.length);
    return sessionId ? { kind: 'session', sessionId } : null;
  }
  if (key.startsWith(callPrefix)) {
    const rest = key.slice(callPrefix.length);
    const slash = rest.lastIndexOf('/');
    if (slash <= 0) return null;
    const callIndex = Number(rest.slice(slash + 1));
    if (!Number.isInteger(callIndex) || callIndex < 0) return null;
    return { kind: 'model_call', sessionId: rest.slice(0, slash), callIndex };
  }
  if (key.startsWith(toolPrefix)) {
    const rest = key.slice(toolPrefix.length);
    const slash = rest.indexOf('/');
    if (slash <= 0 || slash === rest.length - 1) return null;
    return {
      kind: 'tool_invocation',
      sessionId: rest.slice(0, slash),
      invocationId: rest.slice(slash + 1),
    };
  }
  return null;
}

/**
 * Fold one trial's span-entity facts into per-entity state. Reads the
 * observation log's succession (started / first-token / settled rows per
 * entity); `latestRows` optionally seeds entities whose earlier facts the
 * bounded log evicted — the store's latest-per-key rows keep such an entity
 * visible with its evicted start honestly unknown. Returns Maps keyed by
 * entity key:
 *   session: { key, kind, sessionId, parent, sessionUuid, startedAtNs,
 *              startWallNs, stopped: null | { atNs, stop, modelCalls, toolCalls } }
 *     parent is a tri-state: a string for the observed delegation parent,
 *     null ONLY for an observed start fact naming no parent (the root), and
 *     undefined while the start fact was never retained (dropped or evicted)
 *     — an unknown parentage is never presented as root.
 *   every record also carries lastFactAtNs: the receipt time of the entity's
 *     latest retained row — the span was provably active then, so a scope
 *     bound earlier than that belongs to an earlier same-key execution (or a
 *     dropped-start gap) and never closes this span.
 *   model call: { key, kind, sessionId, sessionKey, callIndex, startedAtNs,
 *              startWallNs, maxOutputTokens, firstTokenAtNs, firstTokenWallNs,
 *              settled: null | { atNs, isIssued, isCompleted, latencyNs,
 *              ttftNs, usage, recordUuid, wallNs } }
 *   tool invocation: { key, kind, sessionId, sessionKey, invocationId, tool,
 *              startedAtNs, startWallNs,
 *              settled: null | { atNs, termination, durationNs, outputBytes, wallNs } }
 * *AtNs fields are observer receipt times; *WallNs fields are the producer's
 * own stamps. They are never mixed inside one duration.
 *
 * `discardedStops` is the store's discarded-bound marker map; the result's
 * `stopDiscarded` set carries the session keys whose STOP was observed and
 * then discarded by retention while a span of that session (or a child)
 * still folds — the per-session stop class of "losing presentation data
 * never reads as renewed execution". spanScopeEnd degrades those spans to
 * the explicit unknown state, never back to running.
 */
export function foldSpanEntities(logRows, trialKey, latestRows = [], discardedStops = null) {
  const sessions = new Map();
  const modelCalls = new Map();
  const tools = new Map();

  const ensure = (map, key, blank) => {
    if (!map.has(key)) map.set(key, blank);
    return map.get(key);
  };

  // The receipt of the entity's latest retained row: the span was provably
  // active then, which is the only ordering evidence a scope bound can be
  // tested against when the start fact itself was never retained.
  const trackActivity = (rec, atNs) => {
    if (typeof atNs === 'number') {
      rec.lastFactAtNs = rec.lastFactAtNs === null ? atNs : Math.max(rec.lastFactAtNs, atNs);
    }
  };

  const applyRow = (row) => {
    const parts = spanKeyParts(row?.key, trialKey);
    if (!parts) return;
    const kind = row.kind ?? row.payload?.kind ?? null;
    const payload = row.payload ?? {};
    const atNs = typeof row.observedAtNs === 'number' ? row.observedAtNs : null;
    const wallNs =
      typeof row.producer?.wall_started_at_ns === 'number'
        ? row.producer.wall_started_at_ns
        : null;
    const producerDurationNs =
      typeof row.producer?.monotonic_duration_ns === 'number'
        ? row.producer.monotonic_duration_ns
        : null;
    if (parts.kind === 'session') {
      const rec = ensure(sessions, row.key, {
        key: row.key,
        kind: 'session',
        sessionId: parts.sessionId,
        parent: undefined,
        sessionUuid: null,
        startedAtNs: null,
        startWallNs: null,
        stopped: null,
        lastFactAtNs: null,
      });
      trackActivity(rec, atNs);
      if (kind === 'session_started') {
        // The wire types parent as a nullable string: a string is the
        // delegation parent, absent/null names the root, and a present
        // non-string violates the contract — unknown, never silently root.
        // The blank's undefined parent marks "start fact never retained".
        rec.parent =
          typeof payload.parent === 'string'
            ? payload.parent
            : payload.parent === null || payload.parent === undefined
              ? null
              : undefined;
        rec.sessionUuid = typeof payload.session_uuid === 'string' ? payload.session_uuid : null;
        rec.startedAtNs = atNs;
        rec.startWallNs = wallNs;
      } else if (kind === 'session_stopped') {
        rec.stopped = {
          atNs,
          stop: payload.stop ?? null,
          modelCalls: typeof payload.model_calls === 'number' ? payload.model_calls : null,
          toolCalls: typeof payload.tool_calls === 'number' ? payload.tool_calls : null,
        };
      }
      return;
    }
    if (parts.kind === 'model_call') {
      const rec = ensure(modelCalls, row.key, {
        key: row.key,
        kind: 'model_call',
        sessionId: parts.sessionId,
        sessionKey: `session:${trialKey}/${parts.sessionId}`,
        callIndex: parts.callIndex,
        startedAtNs: null,
        startWallNs: null,
        maxOutputTokens: null,
        firstTokenAtNs: null,
        firstTokenWallNs: null,
        settled: null,
        lastFactAtNs: null,
      });
      trackActivity(rec, atNs);
      if (kind === 'model_call_started') {
        rec.startedAtNs = atNs;
        rec.startWallNs = wallNs;
        rec.maxOutputTokens =
          typeof payload.max_output_tokens === 'number' ? payload.max_output_tokens : null;
      } else if (kind === 'model_call_first_token_observed') {
        rec.firstTokenAtNs = atNs;
        rec.firstTokenWallNs = wallNs;
      } else if (kind === 'model_call_settled') {
        rec.settled = {
          atNs,
          isIssued: payload.is_issued === true,
          isCompleted: payload.is_completed === true,
          latencyNs:
            typeof payload.latency_ns === 'number' ? payload.latency_ns : producerDurationNs,
          ttftNs:
            typeof payload.time_to_first_token_ns === 'number'
              ? payload.time_to_first_token_ns
              : null,
          usage: payload.usage ?? null,
          recordUuid: typeof payload.record_uuid === 'string' ? payload.record_uuid : null,
          wallNs,
        };
      }
      return;
    }
    const rec = ensure(tools, row.key, {
      key: row.key,
      kind: 'tool_invocation',
      sessionId: parts.sessionId,
      sessionKey: `session:${trialKey}/${parts.sessionId}`,
      invocationId: parts.invocationId,
      tool: null,
      startedAtNs: null,
      startWallNs: null,
      settled: null,
      lastFactAtNs: null,
    });
    trackActivity(rec, atNs);
    if (kind === 'tool_invocation_started') {
      rec.tool = typeof payload.tool === 'string' ? payload.tool : null;
      rec.startedAtNs = atNs;
      rec.startWallNs = wallNs;
    } else if (kind === 'tool_invocation_settled') {
      rec.settled = {
        atNs,
        termination: typeof payload.termination === 'string' ? payload.termination : 'unknown',
        durationNs:
          typeof payload.duration_ns === 'number' ? payload.duration_ns : producerDurationNs,
        outputBytes: typeof payload.output_bytes === 'number' ? payload.output_bytes : null,
        wallNs,
      };
    }
  };

  for (const row of logRows ?? []) applyRow(row);
  for (const row of latestRows ?? []) {
    if (!row?.key) continue;
    if (sessions.has(row.key) || modelCalls.has(row.key) || tools.has(row.key)) continue;
    applyRow(row);
  }
  // The per-session stop class of the discarded-bound markers: a session
  // whose stop was observed and then discarded by retention (its log row
  // trimmed AND its latest entity row evicted) must never let a surviving
  // open child — or the session's own span — read as running again.
  const stopDiscarded = new Set();
  if (discardedStops !== null) {
    const mark = (sessionKey) => {
      if (discardedStops.get(sessionKey)?.stop === true) stopDiscarded.add(sessionKey);
    };
    for (const key of sessions.keys()) mark(key);
    for (const rec of modelCalls.values()) mark(rec.sessionKey);
    for (const rec of tools.values()) mark(rec.sessionKey);
  }
  return { sessions, modelCalls, tools, stopDiscarded };
}

/**
 * A session's parentage: 'delegated' with the observed parent id, 'root'
 * ONLY when the session's start fact was observed and named no delegation
 * parent, or 'unknown' when the start fact was dropped or evicted (or its
 * parent violated the wire's nullable-string contract). Unknown parentage is
 * never rendered as root.
 */
export function sessionParentage(rec) {
  if (typeof rec?.parent === 'string') return { kind: 'delegated', parent: rec.parent };
  if (rec?.parent === null) return { kind: 'root' };
  return { kind: 'unknown' };
}

/** The tree/feed/timeline label for a session: 'Root session' is reserved
 *  for a proven root; delegated and unknown-parentage sessions render as
 *  their plain session id. */
export function sessionSpanLabel(rec) {
  return sessionParentage(rec).kind === 'root' ? 'Root session' : `Session ${rec.sessionId}`;
}

/** A folded span's start: the producer's stamp when reported, else the start
 *  observation's receipt. Null when the start fact was never observed. */
export function spanStartNs(rec) {
  return (
    rec?.startWallNs ??
    rec?.startedAtNs ??
    rec?.settled?.atNs ??
    rec?.stopped?.atNs ??
    null
  );
}

/** Retained SETTLED model calls — the numerator of the tree's settled-call
 *  coverage note. A retained call whose settlement was never observed
 *  (unfinished, or the settle was lost) is not settled coverage. */
export function countSettledModelCalls(modelCalls) {
  let settled = 0;
  for (const rec of modelCalls?.values() ?? []) {
    if (rec?.settled !== null && rec?.settled !== undefined) settled += 1;
  }
  return settled;
}

/** The trial's committed terminal proof: { times, discarded }. `times`
 *  are the terminal receipt times, oldest first — the loaded projection's
 *  cold-finished activity time stands in when no terminal streamed. A span
 *  that started at or before a terminal died with that execution; its
 *  settle can never arrive. `discarded` is true when `snapshotFinished`
 *  carries the bound-was-discarded marker: the terminal was observed and
 *  then its bound was lost to retention or a snapshot reset — the scope
 *  provably ended but the end is unknown, never a return to running. */
export function trialTerminalTimes(logRows, snapshotFinished = null) {
  const times = [];
  for (const row of logRows ?? []) {
    if (row.kind === 'trial_finished' && typeof row.observedAtNs === 'number') {
      times.push(row.observedAtNs);
    }
  }
  times.sort((a, b) => a - b);
  if (times.length === 0 && typeof snapshotFinished?.atNs === 'number') {
    times.push(snapshotFinished.atNs);
  }
  return { times, discarded: snapshotFinished?.discarded === true };
}

/** The trial's agent-stage seal proof: { times, discarded }. `times` are
 *  the seal receipt times, oldest first. The seal proves agent execution
 *  ended (the trajectory is durable before verification runs): a span still
 *  open at the seal can never settle, even while verification — and
 *  therefore the trial terminal — is still pending. The seal bounds
 *  native spans only; verification-stage state is untouched.
 *  `snapshotSeal` is the loaded projection's seal fact ({ atNs }): a
 *  same-epoch reconnect's fresh log preserves the earlier starts but not
 *  the seal envelope they predate (it streamed while this client was
 *  disconnected), so the projection's fact stands in when no seal
 *  observation streamed to this client. `discarded` is true when
 *  `snapshotSeal` carries the bound-was-discarded marker: the seal was
 *  observed and then its bound was lost to retention or a snapshot reset —
 *  the scope provably ended but the end is unknown, never a return to
 *  running. */
export function agentStageSealTimes(logRows, snapshotSeal = null) {
  const times = [];
  for (const row of logRows ?? []) {
    if (row.kind === 'agent_stage_sealed' && typeof row.observedAtNs === 'number') {
      times.push(row.observedAtNs);
    }
  }
  times.sort((a, b) => a - b);
  if (times.length === 0 && typeof snapshotSeal?.atNs === 'number') {
    times.push(snapshotSeal.atNs);
  }
  return { times, discarded: snapshotSeal?.discarded === true };
}

/** The earliest bound time at or after `startNs`, or null — the tightest
 *  honest bound an unsettled span can claim. A null start accepts the
 *  earliest bound: with no retained start there is no ordering evidence to
 *  reject one. */
export function terminalAtOrAfter(times, startNs) {
  let best = null;
  for (const t of times ?? []) {
    if (startNs !== null && t < startNs) continue;
    best = best === null ? t : Math.min(best, t);
  }
  return best;
}

/**
 * The scope bound that ended an open span, or null while the span can still
 * settle: the span's own session's stop when that stop is at/after the
 * span's start, else the earliest agent-stage seal at/after the start (the
 * seal proves agent execution ended before verification), else the earliest
 * trial terminal at/after the start. `sealBounds`/`terminalBounds` are the
 * { times, discarded } results of agentStageSealTimes/trialTerminalTimes;
 * `stopDiscarded` is the fold's set of session keys whose stop was observed
 * and then discarded by retention (the per-session stop class — it bounds
 * the session's own span and its children's). When no bound survives but
 * any source carries the discarded marker — the scope end was OBSERVED and
 * then its bound was lost to retention or a snapshot reset — the result is
 * { atNs: null, discarded: true, bound }: the span's scope provably ended
 * but the end is unknown, and the span degrades to the explicit unknown
 * state, NEVER back to running.
 */
export function spanScopeEnd(rec, sessions, sealBounds, terminalBounds, stopDiscarded = null) {
  // Same start precedence the drawn span uses (producer stamp first): the
  // bound and the bar describe the same start.
  const start = rec?.startWallNs ?? rec?.startedAtNs ?? null;
  // The ordering anchor every bound must not PREDATE: the start when known,
  // else the receipt of the span's latest retained fact — the span was
  // provably active then, so a scope end earlier than that belongs to an
  // earlier same-key execution (or a dropped-start gap) and never closes
  // this span. With no retained timestamp at all there is no ordering
  // evidence, and a scope end is still the scope's end.
  const anchor = start ?? rec?.lastFactAtNs ?? null;
  // A session's own span SETTLES by stopping (spanState reads rec.stopped),
  // so the stop is a scope bound only for children; a discarded stop marker
  // degrades both.
  let stopLost = false;
  if (rec?.kind === 'session') {
    stopLost = stopDiscarded?.has(rec.key) === true;
  } else if (rec?.kind) {
    const stoppedAt = sessions?.get(rec.sessionKey)?.stopped?.atNs ?? null;
    if (typeof stoppedAt === 'number' && (anchor === null || stoppedAt >= anchor)) {
      return { atNs: stoppedAt, bound: 'session stop' };
    }
    stopLost = stopDiscarded?.has(rec.sessionKey) === true;
  }
  const sealAt = terminalAtOrAfter(sealBounds?.times, anchor);
  if (typeof sealAt === 'number') return { atNs: sealAt, bound: 'the agent-stage seal' };
  const terminalAt = terminalAtOrAfter(terminalBounds?.times, anchor);
  if (typeof terminalAt === 'number') return { atNs: terminalAt, bound: 'trial terminal' };
  // No bound survives, but one was observed and then discarded: the loss
  // must never read as renewed execution. The marker carries no time, so it
  // cannot be ordered against the span — "ended, bound unknown" is the
  // honest state either way.
  const discarded = [];
  if (stopLost) {
    discarded.push(rec.kind === 'session' ? 'its own stop' : 'its session stop');
  }
  if (sealBounds?.discarded === true) discarded.push('the agent-stage seal');
  if (terminalBounds?.discarded === true) discarded.push('the trial terminal');
  if (discarded.length > 0) {
    return { atNs: null, discarded: true, bound: discarded.join(' and ') };
  }
  return null;
}

/** 'settled' | 'running' | 'settlement_not_observed' | 'bound_lost'.
 *  Sessions settle by stopping; for them the settlement_not_observed state
 *  reads "stop not observed" at render. 'bound_lost' is the explicit
 *  unknown: a scope end was observed, then its bound was discarded by
 *  retention or a snapshot reset — the span renders "ended — bound no
 *  longer retained", NEVER running again on lost proof. */
export function spanState(rec, scopeEnd) {
  const settled = rec?.kind === 'session' ? rec?.stopped !== null : rec?.settled !== null;
  if (settled) return 'settled';
  if (scopeEnd?.discarded === true) return 'bound_lost';
  return scopeEnd ? 'settlement_not_observed' : 'running';
}

const TOOL_TERMINATIONS = Object.freeze({
  completed: { icon: '✓', label: 'Completed', tone: 'ok' },
  failed: { icon: '✗', label: 'Failed', tone: 'fail' },
  timeout: { icon: '⏱', label: 'Timeout', tone: 'warn' },
  cancelled: { icon: '⊘', label: 'Cancelled', tone: 'muted' },
});

/** ToolTermination → { icon, label, tone }. The termination is the
 *  invocation's own settlement class; a nonzero exit is not task failure. */
export function toolTerminationInfo(termination) {
  return (
    TOOL_TERMINATIONS[termination] ?? {
      icon: '?',
      label: `Termination: ${String(termination ?? 'unknown')}`,
      tone: 'muted',
    }
  );
}

/** Settled-call state text, shared by the tree, the feed, and the timeline.
 *  Accepts either the wire payload ({ is_completed, is_issued }) or a folded
 *  span record's settled fact ({ isCompleted, isIssued }). */
export function modelCallSettledState(settled) {
  const completed = settled?.is_completed === true || settled?.isCompleted === true;
  const issued = settled?.is_issued === true || settled?.isIssued === true;
  return completed ? 'completed' : issued ? 'issued · failed' : 'not issued (pre-issue refusal)';
}

/** A byte count → "640 B" / "1.8 KiB" / "2.0 MiB"; null when unknown. */
export function formatBytes(bytes) {
  if (typeof bytes !== 'number' || !Number.isFinite(bytes) || bytes < 0) return null;
  if (bytes < 1024) return `${bytes} B`;
  const kib = bytes / 1024;
  if (kib < 1024) return `${kib >= 100 ? Math.round(kib) : kib.toFixed(1).replace(/\.0$/, '')} KiB`;
  return `${(kib / 1024).toFixed(1).replace(/\.0$/, '')} MiB`;
}

/** The snapshot's live-trial summary for one trial key, or null. */
export function trialLiveSummary(snapshotValue, trialKey) {
  for (const summary of snapshotValue?.live_trials ?? []) {
    if (summary.trial && trialEntityKey(summary.trial) === trialKey) return summary;
  }
  return null;
}

/** The snapshot's terminal trial row for the trial ({ classification,
 *  atNs }), or null when the snapshot lists the trial live or not at all.
 *  A live listing wins over every terminal FACT (a finished trial row, a
 *  retained record); only the observed-then-discarded terminal marker still
 *  returns { discarded: true } while the trial is live-listed — see below.
 *  The resync path installs a finished snapshot when a disconnect missed the
 *  terminal; the live summary's presence wins (same precedence as the
 *  workbench header's currentStage). The trial rows are consulted in paging
 *  order — the snapshot's first page, then `fetchedTrialRows` (the store's
 *  trialPaging extraRows): a finished trial beyond the live-row cap AND
 *  the first page carries its terminal only on a fetched row, and a no-seal
 *  native failure (a trajectory-close failure clears the trajectory
 *  reference, so no seal ever projects) leaves every open span falsely
 *  running without it.
 *
 *  `fetchedTrialRows` must be the store's CURRENT-generation fetched rows,
 *  read from the current trialPaging value: the store binds pages to the
 *  snapshot generation at write time (applyTrialPage discards a completion
 *  bound to a superseded generation; applySnapshot resets the row list as
 *  it bumps the generation), so rows read from the current paging state
 *  never carry a stale-generation fact. A row list captured across a
 *  snapshot install is stale and must not be passed. `retainedScopeEnd` is
 *  the store's retained scope-end record for the trial (trialPaging
 *  retainedScopeEnds), consulted after the rows: the minimal terminal fact
 *  preserved when its fetched source row evicted past the page bound, so
 *  the eviction never flips a bounded span back to running.
 *  `discardedScopeBound` is the store's bound-was-discarded marker for the
 *  trial (discardedScopeBounds), consulted last of all: when every bound
 *  source is gone but the terminal proof was observed and then discarded
 *  (retention overflow or a snapshot reset), the result is
 *  { discarded: true } — the trial provably ended but the bound is
 *  unknown — so retained open spans degrade to the explicit unknown state,
 *  never back to running. A live listing does NOT suppress the marker: the
 *  live row is positive authority that the TRIAL is ongoing — the trial
 *  band's restart precedence, which buildTimeline keeps by never letting
 *  the marker close the band while the trial is live-listed — never that
 *  NATIVE execution is. Terminal FACTS stay suppressed while the trial is
 *  live-listed: the live summary's presence wins, the same precedence as
 *  the workbench header's currentStage. */
export function trialSnapshotTerminal(
  snapshotValue,
  trialKey,
  fetchedTrialRows = [],
  retainedScopeEnd = null,
  discardedScopeBound = null,
) {
  if (trialLiveSummary(snapshotValue, trialKey) !== null) {
    // Live/restart precedence keeps terminal FACTS (a finished trial row, a
    // retained record) suppressed while the snapshot lists the trial live
    // — but a live listing is never positive evidence that NATIVE execution
    // is ongoing: the observed-then-discarded terminal marker still closes
    // the native spans it bounded. buildTimeline reads the marker for the
    // spans and keeps the BAND on the live listing's authority.
    return discardedScopeBound?.terminal === true ? { discarded: true } : null;
  }
  for (const trial of [...(snapshotValue?.repetitions ?? []), ...(fetchedTrialRows ?? [])]) {
    const state = trial.state ?? {};
    const t = trial.repetition;
    if (!t || state.state !== 'finished' || typeof state.trial_index !== 'number') continue;
    if (
      `trial:${t.endpoint_profile_id}/${t.task_id}/${t.repetition_index}/${state.trial_index}` ===
      trialKey
    ) {
      return {
        classification: state.classification ?? null,
        atNs: typeof trial.last_activity_at_ns === 'number' ? trial.last_activity_at_ns : null,
      };
    }
  }
  const retained = retainedScopeEnd?.terminal;
  if (retained) {
    return {
      classification: retained.classification ?? null,
      atNs: typeof retained.atNs === 'number' ? retained.atNs : null,
    };
  }
  if (discardedScopeBound?.terminal === true) return { discarded: true };
  return null;
}

/** The snapshot's projected agent-stage seal fact for the trial
 *  ({ atNs }), or null when the snapshot carries none. The seal proves
 *  agent execution ended before verification; a same-epoch reconnect can
 *  install a snapshot whose verify-stage live row covers a seal envelope
 *  this client never saw — the fact bounds open native spans (never a
 *  settlement, never a duration) without closing verification-stage
 *  state. The live row is consulted first (a verifying trial is still
 *  live), then the trial rows' own seal fact: the snapshot's first page,
 *  then `fetchedTrialRows` — the pages fetched beyond it (the store's
 *  trialPaging extraRows). A reconnecting trial beyond the live-row cap
 *  AND the first page carries its seal only on a fetched row.
 *
 *  `fetchedTrialRows` must be the store's CURRENT-generation fetched rows,
 *  read from the current trialPaging value: the store binds pages to the
 *  snapshot generation at write time (applyTrialPage discards a completion
 *  bound to a superseded generation; applySnapshot resets the row list as
 *  it bumps the generation), so rows read from the current paging state
 *  never carry a stale-generation fact. A row list captured across a
 *  snapshot install is stale and must not be passed. `retainedScopeEnd` is
 *  the store's retained scope-end record for the trial (trialPaging
 *  retainedScopeEnds), consulted after the rows: the minimal seal fact
 *  preserved when its fetched source row evicted past the page bound, so
 *  the eviction never reopens a span the seal already bounded.
 *  `discardedScopeBound` is the store's bound-was-discarded marker for the
 *  trial (discardedScopeBounds), consulted last of all: when every bound
 *  source is gone but the seal was observed and then discarded (retention
 *  overflow or a snapshot reset), the result is { discarded: true } — the
 *  agent stage provably ended but the bound is unknown — so retained open
 *  spans degrade to the explicit unknown state, never back to running. A
 *  live listing does NOT suppress the marker: the live row covers
 *  verification too (a verifying trial is still live), so it is positive
 *  authority that the TRIAL is ongoing — the trial band's restart
 *  precedence, which trialSnapshotTerminal keeps — never that NATIVE
 *  execution is. Only a live row's own seal fact (consulted first) bounds
 *  native spans from the projection; without it, an observed-then-lost seal
 *  still closes the native spans it bounded. */
export function trialSnapshotAgentSeal(
  snapshotValue,
  trialKey,
  fetchedTrialRows = [],
  retainedScopeEnd = null,
  discardedScopeBound = null,
) {
  const live = trialLiveSummary(snapshotValue, trialKey);
  if (live && typeof live.agent_stage_sealed_at_ns === 'number') {
    return { atNs: live.agent_stage_sealed_at_ns };
  }
  for (const trial of [...(snapshotValue?.repetitions ?? []), ...(fetchedTrialRows ?? [])]) {
    const state = trial.state ?? {};
    const t = trial.repetition;
    if (!t || typeof state.trial_index !== 'number') continue;
    if (
      `trial:${t.endpoint_profile_id}/${t.task_id}/${t.repetition_index}/${state.trial_index}` ===
        trialKey &&
      typeof trial.agent_stage_sealed_at_ns === 'number'
    ) {
      return { atNs: trial.agent_stage_sealed_at_ns };
    }
  }
  const retained = retainedScopeEnd?.seal;
  if (retained && typeof retained.atNs === 'number') return { atNs: retained.atNs };
  if (discardedScopeBound?.seal === true) return { discarded: true };
  return null;
}

// ---------------------------------------------------------------------------
// Timeline derivation. Spans derived from observation order or receipt time
// are flagged `derived` so the UI labels them; instant observations are
// markers and never acquire invented durations.
// ---------------------------------------------------------------------------

/**
 * Build timeline rows for one trial.
 *
 * @param {object} args
 * @param {string} args.trialKey
 * @param {Array} args.logRows  observation-log rows for the trial
 *   ({ id, key, revision, kind, payload, observedAtNs, journal }), oldest first
 * @param {object|null} args.liveSummary  snapshot LiveTrialSummary, if live
 * @param {object|null} args.snapshotFinished  the loaded projection's
 *   terminal for the trial ({ classification, atNs }) when the projection
 *   lists the trial finished; authoritative for the current execution at
 *   or below the stream boundary even when no terminal observation streamed
 *   to this client (a disconnect can miss it). { discarded: true } instead
 *   when the terminal was observed and then its bound was discarded by
 *   retention — the band's end is then unknown, never ongoing. While the
 *   trial is live-listed the accessor returns ONLY that marker (live
 *   precedence suppresses the terminal facts): it bounds native spans below,
 *   but the band keeps the live listing's ongoing authority.
 * @param {object|null} args.snapshotAgentSeal  the loaded projection's
 *   agent-stage seal fact for the trial ({ atNs }); bounds open native
 *   spans when no seal observation streamed to this client (a same-epoch
 *   reconnect's fresh log keeps the earlier starts but not the seal).
 *   { discarded: true } instead when the seal was observed and then its
 *   bound was discarded by retention — affected spans render the explicit
 *   unknown state, never running.
 * @param {number|null} args.streamBoundary  the installed snapshot's
 *   stream_boundary; rows at or below it are covered by the snapshot's
 *   authoritative state
 * @param {object|null} args.snapshotJournal  the installed snapshot's covered
 *   journal high-water ({ generation, seq }); a committed row at or below it
 *   is covered history the snapshot already projected — even when journal
 *   repair re-delivers it with a fresh transport sequence
 * @param {number|null} args.nowNanos  anchored "now" for ongoing spans; null
 *   freezes the window at the latest observation.
 * @param {object|null} args.spanFold  foldSpanEntities result for the
 *   trial; when null it is folded from logRows alone (the log is the
 *   complete succession while no eviction marker is in play).
 * @returns {{ rows: Array, notes: string[] }}
 */
export function buildTimeline({
  trialKey,
  logRows,
  liveSummary,
  snapshotFinished = null,
  snapshotAgentSeal = null,
  streamBoundary = null,
  snapshotJournal = null,
  nowNanos,
  spanFold = null,
}) {
  const rows = [];
  const notes = [];
  const fold = spanFold ?? foldSpanEntities(logRows, trialKey);
  const hasPerCallSpans = fold.modelCalls.size > 0;
  // The current-execution start/finish are selected by JOURNAL POSITION
  // (generation, seq), never arrival order: the journal-repair path can
  // deliver an older terminal AFTER a newer verify-only start, and that
  // terminal stays labelled marker history rather than closing the current
  // band. Every row still renders as a marker; only the current-execution
  // decision orders by journal position.
  let startSel = null;
  let finishSel = null;

  for (let rowIdx = 0; rowIdx < logRows.length; rowIdx += 1) {
    const row = logRows[rowIdx];
    const payload = row.payload ?? {};
    const at = row.observedAtNs;
    switch (row.kind) {
      case 'trial_started':
        startSel = journalNewerSelection(startSel, row, rowIdx);
        rows.push({
          id: row.id,
          lane: 'lifecycle',
          label: payload.verify_only ? 'Started (verify-only)' : 'Started',
          kind: 'marker',
          atNs: at,
          derived: false,
          entityKey: row.key,
        });
        break;
      case 'trial_stage_changed':
        rows.push({
          id: row.id,
          lane: 'stage',
          label: `→ ${stageLabel(payload.stage)}`,
          kind: 'marker',
          atNs: at,
          derived: false,
          entityKey: row.key,
        });
        break;
      case 'model_call_settled': {
        // Per-call entities are drawn from the span fold below —
        // their rows never double as trial-level feed rows here.
        if (childEntityKind(row.key, trialKey) === 'model_call') break;
        if (hasPerCallSpans) {
          // The trial-level observation is the run-aggregate feed: the same
          // settlements the per-call spans carry with identity and producer
          // timing. It renders as the instant it is, never a second span.
          rows.push({
            id: row.id,
            lane: 'calls',
            label: 'Model call settled (aggregate feed)',
            kind: 'marker',
            atNs: at,
            derived: false,
            entityKey: row.key,
          });
          break;
        }
        // The span is placed by receipt time minus reported latency: honest
        // placement, but not a producer-owned start timestamp.
        const latency = payload.latency_ns;
        const completed = payload.is_completed === true;
        if (completed && typeof latency === 'number' && typeof at === 'number') {
          rows.push({
            id: row.id,
            lane: 'calls',
            label: 'Model call (settled)',
            kind: 'span',
            startNs: at - latency,
            endNs: at,
            derived: true,
            entityKey: row.key,
          });
        } else {
          rows.push({
            id: row.id,
            lane: 'calls',
            label: completed ? 'Model call settled' : 'Model call settled (not completed)',
            kind: 'marker',
            atNs: at,
            derived: false,
            entityKey: row.key,
          });
        }
        break;
      }
      case 'agent_stage_sealed':
        rows.push({
          id: row.id,
          lane: 'lifecycle',
          label: 'Agent stage sealed',
          kind: 'marker',
          atNs: at,
          derived: false,
          entityKey: row.key,
        });
        break;
      case 'trial_retry':
        rows.push({
          id: row.id,
          lane: 'lifecycle',
          label: payload.verify_only ? 'Retry (verify-only)' : 'Infrastructure retry',
          kind: 'marker',
          atNs: at,
          derived: false,
          entityKey: row.key,
        });
        break;
      case 'trial_finished': {
        finishSel = journalNewerSelection(finishSel, row, rowIdx);
        const info = classificationInfo(payload.classification);
        rows.push({
          id: row.id,
          lane: 'lifecycle',
          label: info ? info.label : 'Finished',
          kind: 'marker',
          atNs: at,
          derived: false,
          entityKey: row.key,
        });
        break;
      }
      default:
        if (childEntityKind(row.key, trialKey) === 'verification') {
          rows.push({
            id: row.id,
            lane: 'verification',
            label: 'Verification observation',
            kind: 'marker',
            atNs: at,
            derived: false,
            entityKey: row.key,
          });
        }
        break;
    }
  }

  // -- Span entities -------------------------------------------------
  // Sessions, per-call model spans and tool invocations from started→settled
  // pairs. Endpoint placement never mixes clocks: a producer-owned start pairs
  // with a producer-measured duration (placement 'producer'), a receipt pair
  // stays on the observer clock (placement 'receipt'), and a lone producer
  // start against a receipt end is labelled 'mixed' and shows no duration. An
  // open span runs to "now" while its scope is alive; once its scope ended
  // (session stop, else the agent-stage seal, else the trial terminal)
  // without a settle it renders "settlement not observed" bounded by that
  // scope end — never a fake duration, never silently running. A scope end
  // that was observed and then discarded by retention renders the explicit
  // unknown state ("ended — bound no longer retained") — NEVER a return to
  // running on lost proof.
  const terminalBounds = trialTerminalTimes(logRows, snapshotFinished);
  const sealBounds = agentStageSealTimes(logRows, snapshotAgentSeal);
  let logLatestNs = null;
  for (const row of logRows) {
    if (typeof row.observedAtNs === 'number') {
      logLatestNs = logLatestNs === null ? row.observedAtNs : Math.max(logLatestNs, row.observedAtNs);
    }
  }
  // While follow-time is paused an ongoing span freezes at the latest
  // observation instead of disappearing (the trial band's own semantics).
  const openEndNs = nowNanos ?? logLatestNs;
  let anySpanRows = false;
  let anyUnobservedSpan = false;
  let anyBoundLostSpan = false;

  const pushSpan = (rec, label, lane) => {
    const startWall = rec.startWallNs ?? rec.settled?.wallNs ?? null;
    const startReceipt = rec.startedAtNs;
    const settledAt = rec.kind === 'session' ? rec.stopped?.atNs : rec.settled?.atNs;
    const isSettled = rec.kind === 'session' ? rec.stopped !== null : rec.settled !== null;
    const durationNs = rec.kind === 'session' ? null : (rec.settled?.durationNs ?? rec.settled?.latencyNs ?? null);
    const base = { entityKey: rec.key, selectId: rec.key };
    if (isSettled) {
      if (typeof settledAt !== 'number') return;
      // A span whose computed end precedes its start (reordered receipts
      // across clock domains) degrades to the settlement marker, never a
      // negative-width bar.
      if (typeof startWall === 'number' && typeof durationNs === 'number') {
        rows.push({
          ...base,
          id: `${rec.key}#span`,
          lane,
          label,
          kind: 'span',
          startNs: startWall,
          endNs: startWall + durationNs,
          derived: false,
          placement: 'producer',
        });
        anySpanRows = true;
      } else if (typeof startReceipt === 'number' && settledAt >= startReceipt) {
        rows.push({
          ...base,
          id: `${rec.key}#span`,
          lane,
          label,
          kind: 'span',
          startNs: startReceipt,
          endNs: settledAt,
          derived: false,
          placement: 'receipt',
        });
        anySpanRows = true;
      } else if (
        typeof startReceipt !== 'number' &&
        typeof startWall === 'number' &&
        settledAt >= startWall
      ) {
        rows.push({
          ...base,
          id: `${rec.key}#span`,
          lane,
          label,
          kind: 'span',
          startNs: startWall,
          endNs: settledAt,
          derived: false,
          placement: 'mixed',
        });
        anySpanRows = true;
      } else if (typeof durationNs === 'number' && settledAt - durationNs <= settledAt) {
        rows.push({
          ...base,
          id: `${rec.key}#span`,
          lane,
          label,
          kind: 'span',
          startNs: settledAt - durationNs,
          endNs: settledAt,
          derived: true,
          placement: 'derived',
        });
        anySpanRows = true;
      } else {
        rows.push({ ...base, id: `${rec.key}#settled`, lane, label, kind: 'marker', atNs: settledAt, derived: false });
        anySpanRows = true;
      }
      return;
    }
    const startNs = startWall ?? startReceipt;
    if (typeof startNs !== 'number') return;
    const scopeEnd = spanScopeEnd(rec, fold.sessions, sealBounds, terminalBounds, fold.stopDiscarded);
    if (scopeEnd) {
      anySpanRows = true;
      if (scopeEnd.discarded === true) {
        // The scope provably ended but the bound is no longer retained: the
        // bar draws from the start to the latest observation with the end
        // UNKNOWN — never ongoing, never a duration claim.
        anyBoundLostSpan = true;
        if (typeof openEndNs === 'number' && openEndNs >= startNs) {
          rows.push({
            ...base,
            id: `${rec.key}#span`,
            lane,
            label,
            kind: 'span',
            startNs,
            endNs: openEndNs,
            derived: false,
            boundLost: true,
            boundLabel: scopeEnd.bound,
          });
        }
        return;
      }
      anyUnobservedSpan = true;
      rows.push({
        ...base,
        id: `${rec.key}#span`,
        lane,
        label,
        kind: 'span',
        startNs,
        endNs: scopeEnd.atNs >= startNs ? scopeEnd.atNs : startNs,
        derived: false,
        placement: 'unobserved',
        unobserved: true,
        boundLabel: scopeEnd.bound,
      });
      return;
    }
    if (typeof openEndNs === 'number' && openEndNs >= startNs) {
      anySpanRows = true;
      rows.push({
        ...base,
        id: `${rec.key}#span`,
        lane,
        label,
        kind: 'span',
        startNs,
        endNs: openEndNs,
        derived: false,
        placement: startWall !== null ? 'producer' : 'receipt',
        ongoing: true,
        frozen: nowNanos === null,
      });
    }
  };

  for (const session of fold.sessions.values()) {
    pushSpan(session, sessionSpanLabel(session), 'sessions');
  }
  for (const call of fold.modelCalls.values()) {
    pushSpan(call, `Model call ${call.sessionId}/${call.callIndex}`, 'calls');
    const firstTokenAt = call.firstTokenWallNs ?? call.firstTokenAtNs;
    if (typeof firstTokenAt === 'number') {
      anySpanRows = true;
      rows.push({
        id: `${call.key}#first-token`,
        lane: 'calls',
        label: `Model call ${call.sessionId}/${call.callIndex} · first token`,
        kind: 'marker',
        atNs: firstTokenAt,
        derived: false,
        entityKey: call.key,
        selectId: call.key,
      });
    }
  }
  for (const tool of fold.tools.values()) {
    const termination = tool.settled ? toolTerminationInfo(tool.settled.termination) : null;
    pushSpan(
      tool,
      `Tool ${tool.sessionId}/${tool.invocationId}${tool.tool ? ` (${tool.tool})` : ''}${termination ? ` · ${termination.label}` : ''}`,
      'tools',
    );
  }

  // The trial lifecycle band belongs to the CURRENT execution: the latest
  // streamed start → the terminal that followed it, or → now while live.
  // "Now" is the anchored observer clock, never a browser guess. When
  // follow-time is paused (nowNanos === null) an ongoing span freezes at the
  // pause instant's latest observation — it never disappears. An earlier
  // finished execution renders as its labelled markers only; mid-rerun the
  // band is ongoing, never a false "finished" — when no end is provable the
  // band is suppressed rather than mislabelled.
  let latestObservedNs = null;
  for (const row of rows) {
    const t = row.kind === 'span' ? row.endNs : row.atNs;
    if (typeof t === 'number') latestObservedNs = latestObservedNs === null ? t : Math.max(latestObservedNs, t);
  }
  const liveStart = liveSummary?.started_at_ns ?? null;
  const latestStartNs =
    startSel && typeof startSel.row.observedAtNs === 'number' ? startSel.row.observedAtNs : null;
  const latestFinishNs =
    finishSel && typeof finishSel.row.observedAtNs === 'number' ? finishSel.row.observedAtNs : null;
  // The terminal closes the current execution only when its journal position
  // FOLLOWS the current start's: a repaired older terminal delivered after a
  // verify-only restart's start is retained history, never the current end.
  const finishAfterStart =
    finishSel !== null && (startSel === null || journalSelectionAfter(finishSel, startSel));
  // Pairing within one execution: the terminal that closes the current
  // execution is the JOURNAL-EARLIEST finish strictly after its start. A
  // later finish with no intervening observed start belongs to an execution
  // whose start never streamed (a coverage gap); pairing it with the
  // retained start would merge two executions into one misleading duration,
  // so the band is suppressed with an explanatory note instead.
  let pairedFinishSel = null;
  if (startSel !== null) {
    for (let i = 0; i < logRows.length; i += 1) {
      const row = logRows[i];
      if (row.kind !== 'trial_finished') continue;
      const candidate = { row, index: i };
      if (!journalSelectionAfter(candidate, startSel)) continue;
      if (pairedFinishSel === null || journalSelectionAfter(pairedFinishSel, candidate)) {
        pairedFinishSel = candidate;
      }
    }
  }
  const unpairedTerminal =
    startSel !== null &&
    finishSel !== null &&
    journalSelectionAfter(finishSel, startSel) &&
    pairedFinishSel !== null &&
    journalSelectionAfter(finishSel, pairedFinishSel);
  // The snapshot still lists the trial live with a start ABOVE the
  // retained finish: a regrade/resync re-opened the execution after the
  // finish streamed, and the restart start has not streamed yet — the
  // snapshot's current-execution start owns the band and no terminal closes
  // it. (A finish at/above the snapshot's live start stays the terminal: the
  // stream is then newer than the snapshot.)
  const snapshotReopened =
    finishAfterStart &&
    typeof liveStart === 'number' &&
    typeof latestFinishNs === 'number' &&
    liveStart > latestFinishNs;
  // Snapshot-terminal reconciliation: a resync-installed FINISHED snapshot is
  // authoritative for the current execution at or below its transport
  // boundary — the terminal itself may never stream to this client (a
  // disconnect can miss it), so a retained start the snapshot covers is
  // history and must not open an ongoing band. Only a start ABOVE the
  // boundary (streamed after the snapshot was taken — a verify-only restart)
  // re-opens the execution.
  const coveredJournal =
    snapshotJournal && typeof snapshotJournal.seq === 'number' ? snapshotJournal : null;
  const coveredBySnapshot = (logRow) => {
    if (
      streamBoundary !== null &&
      typeof logRow?.streamSequence === 'number' &&
      logRow.streamSequence <= streamBoundary
    ) {
      return true;
    }
    // Journal repair re-delivers covered history with a FRESH transport
    // sequence: a committed row whose journal position is at or below the
    // snapshot's covered high-water is history the snapshot already
    // projected — transport recency is never authority over the journal.
    const rowJournal =
      logRow?.journal && typeof logRow.journal.seq === 'number' ? logRow.journal : null;
    return (
      rowJournal !== null &&
      coveredJournal !== null &&
      compareJournalPositions(rowJournal, coveredJournal) <= 0
    );
  };
  // The discarded-terminal marker is historical terminal-LOSS proof for
  // NATIVE-span scope closure (terminalBounds, above): a live listing is the
  // trial band's positive ongoing authority — the restart precedence the
  // header's currentStage keeps — so while the trial is live-listed the
  // band reads the snapshot terminal exactly as it did before the marker
  // could survive a live listing: not at all.
  const bandFinished = liveSummary ? null : snapshotFinished;
  const restartSel =
    bandFinished && startSel && !coveredBySnapshot(startSel.row) ? startSel : null;
  let start = null;
  let currentFinishedNs = null;
  let finishFromSnapshot = false;
  let historicalBand = false;
  let finishDiscarded = false;
  let unanchoredCurrentTerminal = false;
  let unpairedCurrentTerminal = false;
  if (restartSel) {
    start = typeof restartSel.row.observedAtNs === 'number' ? restartSel.row.observedAtNs : null;
    if (unpairedTerminal) {
      // The journal-latest finish cannot pair with the restart start within
      // one execution (an intervening start never streamed): no band rather
      // than a duration merged across two executions.
      start = null;
      unpairedCurrentTerminal = true;
    } else if (
      finishSel &&
      !coveredBySnapshot(finishSel.row) &&
      journalSelectionAfter(finishSel, restartSel)
    ) {
      currentFinishedNs = latestFinishNs;
    }
  } else if (bandFinished && bandFinished.discarded !== true) {
    // The snapshot carries the terminal, and endpoints at or below its stream
    // boundary are HISTORY its authoritative state covers — never current
    // state: a same-key regrade can run start-to-finish through a disconnect,
    // and the retained older start/finish then satisfy finishAfterStart while
    // belonging to a superseded execution. A covered finish therefore never
    // closes the band as the current "finished"; the covered pair renders as
    // an explicitly historical band (the endpoints stay visible as markers
    // either way, and the snapshot's trial row carries the current state). A
    // finish ABOVE the boundary is the current terminal, but when the only
    // start on record is covered that start was never observed for the
    // current execution (a gap) — merging covered history in would present
    // the old execution's start as current, so no band is drawn. With no
    // streamed terminal at all the band still closes at the snapshot's
    // last-activity time, labelled snapshot-sourced.
    start = latestStartNs;
    if (unpairedTerminal) {
      // The same pairing failure against retained endpoints: even the
      // covered pair would merge two executions the snapshot's trial row
      // already summarizes — suppress the band, keep the markers.
      start = null;
      unpairedCurrentTerminal = true;
    } else if (finishAfterStart && latestFinishNs !== null) {
      if (coveredBySnapshot(finishSel.row)) {
        currentFinishedNs = latestFinishNs;
        historicalBand = true;
      } else if (startSel && coveredBySnapshot(startSel.row)) {
        start = null;
        unanchoredCurrentTerminal = true;
      } else {
        currentFinishedNs = latestFinishNs;
      }
    } else if (typeof bandFinished.atNs === 'number') {
      currentFinishedNs = bandFinished.atNs;
      finishFromSnapshot = true;
    }
  } else if (bandFinished?.discarded === true) {
    // The trial's terminal was observed and then its bound was discarded
    // by retention or a snapshot reset that omitted the trial: the
    // execution provably ended, but the end is no longer known. A streamed
    // terminal above the boundary still closes the band; otherwise the end
    // is UNKNOWN — drawn to the latest observation, never "ongoing" and
    // never a duration claim.
    start = latestStartNs;
    if (unpairedTerminal) {
      // The same pairing failure against retained endpoints: suppress the
      // band rather than merging two executions into one duration.
      start = null;
      unpairedCurrentTerminal = true;
    } else if (
      finishSel &&
      !coveredBySnapshot(finishSel.row) &&
      (startSel === null || journalSelectionAfter(finishSel, startSel))
    ) {
      currentFinishedNs = latestFinishNs;
    } else {
      finishDiscarded = true;
    }
  } else if (finishAfterStart && !snapshotReopened && unpairedTerminal) {
    start = null;
    unpairedCurrentTerminal = true;
  } else {
    currentFinishedNs = finishAfterStart && !snapshotReopened ? latestFinishNs : null;
    start =
      startSel && !finishAfterStart
        ? latestStartNs
        : snapshotReopened
          ? liveStart
          : (latestStartNs ?? liveStart);
  }
  let bandDrawn = false;
  if (start !== null) {
    const end = currentFinishedNs ?? nowNanos ?? latestObservedNs;
    if (end !== null && end >= start) {
      // A discarded terminal bound is never an ongoing band: the execution
      // provably ended; only the end TIME is unknown.
      const ongoing = currentFinishedNs === null && !finishDiscarded;
      const frozen = ongoing && nowNanos === null;
      rows.unshift({
        id: `${trialKey}#lifespan`,
        lane: 'trial',
        label:
          finishFromSnapshot
            ? 'Trial (finished — terminal from the loaded projection)'
            : historicalBand
              ? 'Trial (finished — retained history covered by the loaded snapshot)'
              : currentFinishedNs !== null
                ? 'Trial (finished)'
                : finishDiscarded
                  ? 'Trial (ended — terminal bound no longer retained)'
                  : frozen
                    ? 'Trial (ongoing — frozen at the latest observation while follow-time is paused)'
                    : 'Trial (ongoing)',
        kind: 'span',
        startNs: start,
        endNs: end,
        derived: false,
        ongoing,
        frozen,
        // The discarded-terminal band carries the same honest visual as a
        // bound-lost span: dotted warn outline, end unknown, no duration.
        ...(finishDiscarded ? { boundLost: true, boundLabel: 'the trial terminal' } : {}),
        entityKey: trialKey,
        // The band selects the trial ENTITY, the same identity the
        // sessions tree's Trial node selects — one selection across tabs.
        selectId: trialKey,
      });
      bandDrawn = true;
    }
  }
  // Provenance notes describe DRAWN bands: a band that was never rendered
  // (no provable start, or an end before the start) gets no note claiming
  // how it was drawn — the suppression notes below explain that absence.
  if (finishFromSnapshot && bandDrawn) {
    notes.push(
      "The trial band closes at the loaded projection's last-activity time (the snapshot, a fetched page, or a retained scope-end record): no terminal observation streamed to this client.",
    );
  }
  if (finishDiscarded && bandDrawn) {
    notes.push(
      "The trial's terminal was observed and then its bound was discarded by retention or a snapshot reset: the band's end is unknown — it is drawn to the latest observation and is never an ongoing claim or a duration.",
    );
  }
  if (historicalBand && bandDrawn) {
    notes.push(
      "The trial band's start and finish are covered by the loaded snapshot (at or below its stream boundary, or journaled at or below its covered journal high-water — repair can re-deliver them with a fresh transport sequence): they are retained history the snapshot covers — possibly an earlier same-key execution — never the snapshot's authoritative current state.",
    );
  }
  if (unanchoredCurrentTerminal) {
    notes.push(
      'A terminal streamed for the current execution but its start was never observed; the only retained start is covered by the loaded snapshot, so no trial band is drawn.',
    );
  }
  if (unpairedCurrentTerminal) {
    notes.push(
      'The latest streamed terminal cannot be paired with the retained start within one execution — an intervening start was never observed (a coverage gap), so no trial band is drawn rather than merging two executions into one misleading duration.',
    );
  }

  if (hasPerCallSpans) {
    notes.push(
      'Per-call spans carry producer-owned timing; trial-level settled-call observations are the run-aggregate feed and render as markers on the model-calls lane.',
    );
  }
  if (anySpanRows) {
    notes.push(
      'Span endpoints use the producer’s reported stamps and durations when the envelope carries them; endpoints without producer timing sit at observation receipt time.',
    );
  }
  if (anyUnobservedSpan) {
    notes.push(
      'A span whose settlement never arrived shows its start and the bound that ended its scope (session stop, the agent-stage seal, or the trial terminal); its duration is unknown, not zero and not the bound’s width.',
    );
  }
  if (anyBoundLostSpan) {
    notes.push(
      'A span whose scope end was observed and then discarded by retention or a snapshot reset shows "ended — bound no longer retained": the scope provably ended but the end time is no longer known — never running, never a fake duration.',
    );
  }
  if (rows.some((r) => r.derived)) {
    notes.push(
      'Some settled-call spans are placed by observer receipt time minus reported latency — no start observation was retained for them.',
    );
  }
  notes.push('Spans may overlap; the sum of spans is work-time, never wall-time.');
  return { rows, notes };
}
