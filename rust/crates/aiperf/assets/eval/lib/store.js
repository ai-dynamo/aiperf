// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Eval observatory state, held in Preact signals.
 *
 * Entities upsert idempotently by stable entity key, with the reducer's
 * revision semantics mirrored exactly: a committed_lifecycle row orders by
 * its JOURNAL POSITION (generation, seq — carried on envelope.journal),
 * while a provisional_observation row orders by the per-entity revision
 * counter of its own fact dimension (stage, budget, settled, admission,
 * summary). Revisions are never compared across authorities or dimensions —
 * a stage revision 1 is newer than a committed start's journal seq 10, and a
 * committed terminal at journal seq 11 is newer than a settled call's
 * revision 100.
 *
 * Selection is stable until the user changes it — a completed trial never
 * auto-switches — and the three follow state machines (transcript follow,
 * time-window follow, update receipt) are independent by design.
 */

import { signal, computed, effect } from '@preact/signals';

/** Canonical string key for an EntityId; stable across frames and reloads. */
export function entityKey(entityId) {
  switch (entityId.kind) {
    case 'run':
      return 'run';
    case 'profile':
      return `profile:${entityId.endpoint_profile_id}`;
    case 'repetition': {
      const t = entityId.repetition;
      return `trial:${t.endpoint_profile_id}/${t.task_id}/${t.repetition_index}`;
    }
    case 'trial': {
      const a = entityId.trial;
      return `trial:${a.repetition.endpoint_profile_id}/${a.repetition.task_id}/${a.repetition.repetition_index}/${a.trial_index}`;
    }
    case 'session':
      return `session:${entityKey({ kind: 'trial', trial: entityId.trial })}/${entityId.session}`;
    case 'model_call':
      return `model_call:${entityKey({ kind: 'trial', trial: entityId.trial })}/${entityId.session}/${entityId.call_index}`;
    case 'tool_invocation':
      return `tool:${entityKey({ kind: 'trial', trial: entityId.trial })}/${entityId.session}/${entityId.invocation}`;
    case 'verification':
      return `verification:${entityKey({ kind: 'trial', trial: entityId.trial })}/${entityId.verification}`;
    default:
      return `unknown:${JSON.stringify(entityId)}`;
  }
}

/** The canonical trial key owning this entity, for trial-scoped kinds;
 *  null for run/profile/trial entities. Paused-follow arrival counting uses
 *  this — child keys are kind-prefixed (`session:…`), so a string prefix
 *  match on the trial key would silently miss them. */
export function trialKeyOf(entityId) {
  const trial =
    entityId.kind === 'trial'
      ? entityId.trial
      : ['session', 'model_call', 'tool_invocation', 'verification'].includes(entityId.kind)
        ? entityId.trial
        : null;
  if (!trial) return null;
  const t = trial.repetition;
  return `trial:${t.endpoint_profile_id}/${t.task_id}/${t.repetition_index}/${trial.trial_index}`;
}

export const connection = signal('connecting');
/** The last accepted snapshot, or null before the first. */
export const snapshot = signal(null);
/** Upserted entity states: key → { revision, epoch, authority, payload,
 *  entityId, streamSequence, producer, observedAtNs, journal, dimension,
 *  appliedSeq }. appliedSeq is the client-side application order: it changes
 *  exactly when a new fact is accepted, so presentation logs dedupe on it
 *  instead of comparing revisions across dimensions. */
export const entities = signal(new Map());
/** Typed gap notices, newest last, bounded for display. Seeded from each
 *  snapshot (the projector's coalesced record: the running dropped total,
 *  the latest window-eviction high-water, retained per-event notices) and
 *  folded with streamed gap_notice frames so a permanently connected viewer
 *  sees coverage loss without a resync. */
export const gaps = signal([]);
/** Per-event gap notices evicted past the display bound, counted so the
 *  overview can say the list was truncated — never silent. The coalesced
 *  loss totals (dropped count, eviction high-water) are never evicted. */
export const gapsEvicted = signal(0);
/** Display bound on retained gap notices. */
export const MAX_GAP_NOTICES = 64;

/** Fold streamed gap notices into the presentation list, mirroring the
 *  projector's snapshot coalescing: an observation_dropped notice carries
 *  THAT drop event's count and accumulates into the one running total; a
 *  window_evicted notice advances the single high-water; per-event kinds
 *  (producer_restarted, coverage_degraded, anything newer) append once —
 *  an identical re-delivery after a reconnect bridge is not a new fact.
 *  Unknown-structured entries (not an object with a string kind) are
 *  skipped, never presented. */
export function applyGapNotices(notices) {
  if (!Array.isArray(notices) || notices.length === 0) return;
  const current = [...gaps.value];
  for (const notice of notices) {
    if (!notice || typeof notice !== 'object' || typeof notice.kind !== 'string') continue;
    if (notice.kind === 'observation_dropped') {
      const i = current.findIndex((g) => g?.kind === 'observation_dropped');
      const prior = i >= 0 && typeof current[i].count === 'number' ? current[i].count : 0;
      const merged = {
        kind: 'observation_dropped',
        count: prior + (typeof notice.count === 'number' ? notice.count : 0),
      };
      if (i >= 0) current[i] = merged;
      else current.push(merged);
      continue;
    }
    if (notice.kind === 'window_evicted' && typeof notice.evicted_before === 'number') {
      const i = current.findIndex((g) => g?.kind === 'window_evicted');
      if (i >= 0) {
        const kept = current[i].evicted_before;
        current[i] = {
          kind: 'window_evicted',
          evicted_before:
            typeof kept === 'number' ? Math.max(kept, notice.evicted_before) : notice.evicted_before,
        };
      } else {
        current.push({ kind: 'window_evicted', evicted_before: notice.evicted_before });
      }
      continue;
    }
    const text = JSON.stringify(notice);
    if (current.some((g) => JSON.stringify(g) === text)) continue;
    current.push(notice);
  }
  // Past the bound, the oldest per-event notices drop into the visible
  // eviction count; the coalesced loss totals never do.
  let evicted = 0;
  while (current.length > MAX_GAP_NOTICES) {
    const i = current.findIndex(
      (g) => g?.kind !== 'observation_dropped' && g?.kind !== 'window_evicted',
    );
    if (i < 0) break;
    current.splice(i, 1);
    evicted += 1;
  }
  gaps.value = current;
  if (evicted > 0) gapsEvicted.value += evicted;
}

/** The seeded trial membership (MembershipSeeded payload), kept apart from
 *  the run entity's single-slot upserts so later run-level envelopes never
 *  overwrite it. */
export const membership = signal(null);

/** The latest admission_paused fact, kept apart from the run entity's
 *  single-slot upserts so a coalesced run-summary envelope never erases the
 *  pause detail the summary axis does not carry. Reset by applySnapshot under
 *  the same three rules as entity rows (cross-run clear, epoch-change drop,
 *  same-epoch resync boundary drop). */
export const admissionEvent = signal(null);

/** The latest streamed run summary (run_summary_observed), or null when no
 *  summary has arrived above the current snapshot. Coalescable by contract:
 *  only the newest is meaningful, and a fresh snapshot supersedes it. Shape:
 *  { aggregates, execution, admission, cancellation, seal, release,
 *    final_report, observedAtNs, appliedSeq }. */
export const runSummary = signal(null);

// -- Final report axis --------------------------------------------------------
//
// report_finalized / report_unavailable are run-scoped validated-artifact
// envelopes; the entities map keeps only the latest run row per key, so a
// dedicated fold carries the axis exactly like admissionEvent does. The fold
// mirrors the reducer's precedence (crates/eval/model/src/observe/reducer.rs
// apply_report_finalized / apply_report_unavailable):
//   - a newer generation supersedes (a regrade's republication);
//   - an equal generation is a duplicate (a different digest is refused
//     server-side as an identity violation — it never reaches the client);
//   - an older generation is stale;
//   - a failed fetch (report_unavailable) NEVER erases an established
//     publication identity — the live rows are retained and labelled, never
//     vanished.
// Staleness (an established publication whose journal coverage lags the
// latest durably closed lineage) is DERIVED server-side and presented in the
// snapshot/summary as { status: 'stale', ... } — never applied as a fact and
// never produced by this fold: the fold only supersedes on a NEWER ordinal,
// which a covering republication carries, resolving the stale presentation.
// A summary/snapshot may lag the receipt-plane publication. Merge its axis
// monotonically with the established same-run identity; only a newer report
// ordinal can resolve an already-presented stale publication.

/** The reducer-precedence fold of report_* rows streamed since the last
 *  snapshot install / summary, or null when neither moved the axis. */
const streamedReportFold = signal(null);

/** One report_* payload folded onto the current axis with reducer
 *  precedence. Malformed shapes keep the current state — never invent. */
function foldReportAxis(current, payload) {
  if (payload?.kind === 'report_finalized') {
    const generation = payload.generation;
    const sha256 = payload.sha256;
    const covered = payload.covered_journal_generation;
    if (typeof generation !== 'number' || typeof sha256 !== 'string') return current;
    if (typeof covered !== 'number') return current; // never invent coverage
    // A presented-stale axis holds the established identity: only a NEWER
    // ordinal supersedes it (a covering republication); equal or older is a
    // duplicate/stale fact, and corruption is refused server-side.
    if (
      (current?.status === 'available' || current?.status === 'stale') &&
      generation <= current.generation
    ) {
      return current;
    }
    return { status: 'available', generation, sha256, covered_journal_generation: covered };
  }
  if (payload?.kind === 'report_unavailable') {
    // A failed final fetch never erases an established publication identity —
    // available or presented-stale alike.
    if (current?.status === 'available' || current?.status === 'stale') return current;
    return { status: 'unavailable', reason: payload.reason ?? null };
  }
  return current;
}

/** Receipt-plane snapshots can outrun a producer summary. Never regress an
 * established same-run publication, even across reconnects/producer epochs. */
function mergeReportStatus(current, incoming) {
  const established = (axis) => axis?.status === 'available' || axis?.status === 'stale';
  if (!established(current)) return incoming ?? current;
  if (!established(incoming) || incoming.generation < current.generation) return current;
  if (incoming.generation === current.generation) {
    if (incoming.sha256 !== current.sha256) return current;
    if (current.status === 'stale') {
      if (incoming.status !== 'stale') return current;
      return {
        ...current,
        latest_journal_generation: Math.max(
          current.latest_journal_generation,
          incoming.latest_journal_generation,
        ),
      };
    }
  }
  return incoming;
}

/** The final report axis: the snapshot baseline folded with streamed
 *  report_* rows and the latest run summary, under the reducer's
 *  precedence. Always a ReportStatus-shaped object ({ status: 'pending' } |
 *  { status: 'available', generation, sha256, covered_journal_generation } |
 *  { status: 'stale', generation, sha256, covered_journal_generation,
 *    latest_journal_generation } | { status: 'unavailable', reason }); the
 *  snapshot's field defaults to pending when absent. 'stale' is derived
 *  server-side (the established publication lags the latest durably closed
 *  journal lineage) and arrives via snapshot/summary; the fold's own rows
 *  only supersede it on a newer ordinal. */
export const finalReport = computed(() => {
  const base = snapshot.value?.final_report ?? null;
  const summary = runSummary.value?.final_report ?? null;
  // Precedence order: snapshot < summary (projector state) < streamed fold
  // (rows applied after the summary was emitted). The streamed fold already
  // carries reducer precedence against the state it folded onto.
  return streamedReportFold.value ?? summary ?? base ?? { status: 'pending' };
});

// -- Evidence references and paged reads --------------------------------------
//
// Opaque evidence references (`ev1.…`) are minted server-side against the
// admitted run's bound identity — the frontend can never construct one (the
// scope's plan binding and content digests are server-side facts). The
// publication seam: a trial-scoped payload MAY carry `evidence_refs`
// (an additive field with serde defaults that clients may ignore; a
// projection that never publishes it leaves the map empty, which the UI
// renders as the honest "reference not published" availability state). The
// serving edge publishes through the `trial_evidence_published` payload —
// a pure carrier that folds here and never displaces the trial's latest
// entity row.
// Shape: { trajectory?, patch?, records?, raw_capture?, verification?: {
//   <generation>: ref }, verify_stdout?: {…}, verify_stderr?: {…},
//   trajectory_payloads?: { "<seq>:<role>": ref }, external_transcript? } —
//  string values only; anything else is ignored, never trusted. The last is
//  phase-end capture: an external agent's retained transcript finalized after
//  the agent phase (a validated artifact, never live telemetry).

/** trialKey → published evidence references (per-target latest wins). */
export const evidenceRefs = signal(new Map());

/** Fold one payload's published evidence references into the trial's map.
 *  Non-object fields and non-string values are ignored closed. The
 *  phase-end capture key (external_transcript) is an external agent's
 *  retained transcript finalized after the agent phase — a validated
 *  artifact, never live telemetry. */
function foldEvidenceRefs(trialKey, refs) {
  if (trialKey === null || !refs || typeof refs !== 'object' || Array.isArray(refs)) return;
  const current = evidenceRefs.value.get(trialKey) ?? {};
  const next = { ...current };
  let changed = false;
  for (const key of [
    'trajectory',
    'patch',
    'records',
    'raw_capture',
    'external_transcript',
  ]) {
    if (typeof refs[key] === 'string') {
      next[key] = refs[key];
      changed = true;
    }
  }
  for (const key of ['verification', 'verify_stdout', 'verify_stderr', 'trajectory_payloads']) {
    const group = refs[key];
    if (!group || typeof group !== 'object' || Array.isArray(group)) continue;
    const merged = { ...(current[key] ?? {}) };
    for (const [inner, value] of Object.entries(group)) {
      if (typeof value === 'string') {
        merged[inner] = value;
        changed = true;
      }
    }
    next[key] = merged;
  }
  if (!changed) return;
  const map = new Map(evidenceRefs.value);
  map.set(trialKey, next);
  evidenceRefs.value = map;
}

/** The published reference for one evidence target of a trial, or null.
 *  `target` is one of 'trajectory' | 'patch' | 'records' | 'raw_capture' |
 *  { group: 'verification'|'verify_stdout'|'verify_stderr', generation } |
 *  { group: 'trajectory_payloads', inner: '<seq>:<role>' }. */
export function evidenceRefFor(trialKey, target) {
  const refs = evidenceRefs.value.get(trialKey);
  if (!refs) return null;
  if (typeof target === 'string') return refs[target] ?? null;
  return refs[target.group]?.[String(target.generation ?? target.inner)] ?? null;
}

/** Per-reference paged-read state: reference → { status, pages, nextOffset,
 *  errorKind, errorStatus, truncatedPages, droppedPages }. The reference is
 *  content-bound (its digest rides inside), so a read survives resyncs; a
 *  cross-run replace clears it, and a collapse or refetch-from-start starts
 *  a new read generation whose completions supersede — never merge with —
 *  any request still in flight from the old lifetime. Pages append only on
 *  explicit user action ("Load more") — never a speculative fetch. Retention
 *  is bounded per reference: past the bound the OLDEST retained pages evict
 *  as newer ones land — the eviction is counted in droppedPages and surfaced
 *  as an explicit omission marker with a working refetch-from-the-start,
 *  never a silent drop and never a dead end. */
export const evidenceReads = signal(new Map());
/** Pages retained per reference (each ≤ the contract's 64 KiB default
 *  window). */
export const MAX_EVIDENCE_PAGES = 64;
/** Per-reference read generations: a collapse or refetch-from-start
 *  (resetEvidenceRead) starts a NEW read lifetime for that reference. A
 *  completion captured under an earlier generation is discarded, so a stale
 *  in-flight page never merges into the fresh read (bytes between the fresh
 *  prefix and the stale tail would be silently omitted) and never resurrects
 *  a collapsed read. */
const evidenceReadGenerations = new Map();
/** Session-monotonic read-lifetime epoch: bumped on every cross-run replace
 *  and NEVER reset within the session. Opaque references carry no run id
 *  (their identity is plan binding + trial + target + digest), so the same
 *  reference string is valid across runs — the epoch keeps a previous run's
 *  in-flight entry (and its finally) disjoint from the new run's reads. */
let evidenceReadEpoch = 0;
/** In-flight (epoch, reference, generation, offset) tuples — an expansion
 *  double-click or a retried "load more" never double-fetches the same page,
 *  a refetch under a new generation is never suppressed by the stale
 *  lifetime's outstanding request at the same offset, and a previous run's
 *  outstanding request never suppresses — nor its finally clobbers — the new
 *  run's identical key. */
const evidenceInFlight = new Set();

/** Set by the pane layer: (reference, { offset, limit }) =>
 *  Promise<pageBody>, rejecting with an { evidenceKind, status } error. The
 *  store stays transport-free, exactly like trialPageLoader. */
export const evidencePageLoader = signal(null);

/** Request one evidence page: the first page (offset 0, on expansion) or the
 *  recorded next offset (an explicit "load more"). State transitions are
 *  idle → loading → ready|error; an error retains every fetched page and
 *  offers retry only where the kind is transient (the pane decides from the
 *  client's kind vocabulary). Past the retention bound the oldest pages
 *  evict as the new one lands, counted in droppedPages. */
export async function requestEvidencePage(reference, { offset = 0, limit = null } = {}) {
  if (typeof reference !== 'string' || reference.length === 0) return;
  const loader = evidencePageLoader.value;
  if (!loader) return;
  const epoch = evidenceReadEpoch;
  const generation = evidenceReadGenerations.get(reference) ?? 0;
  const flightKey = `${epoch}:${reference}#${generation}@${offset}`;
  if (evidenceInFlight.has(flightKey)) return;
  const current = evidenceReads.value.get(reference);
  if (current?.status === 'ready' && offset === 0 && current.pages.length > 0) return;
  evidenceInFlight.add(flightKey);
  // Stale-completion guards: a fetch started under one read lifetime never
  // writes its completion into the next — a cross-run replace bumps the
  // epoch, a collapse or refetch bumps the reference's generation, and the
  // run-identity guard covers both (the references are run-scoped
  // capabilities whose text carries no run id).
  const runAtStart = snapshot.value?.run?.run_id ?? null;
  const base = current ?? {
    status: 'idle',
    pages: [],
    nextOffset: null,
    truncatedPages: 0,
    droppedPages: 0,
  };
  const setState = (patch) => {
    if (evidenceReadEpoch !== epoch) return;
    if ((evidenceReadGenerations.get(reference) ?? 0) !== generation) return;
    if ((snapshot.value?.run?.run_id ?? null) !== runAtStart) return;
    const map = new Map(evidenceReads.value);
    map.set(reference, { ...base, ...map.get(reference), ...patch });
    evidenceReads.value = map;
  };
  setState({ status: 'loading', errorKind: null, errorStatus: null });
  try {
    const body = await loader(reference, { offset, limit });
    const prior = evidenceReads.value.get(reference) ?? base;
    const page = {
      offset,
      nextOffset: typeof body?.next_offset === 'number' ? body.next_offset : null,
      truncated: body?.truncated === true,
      body,
    };
    const appended = offset === 0 ? [page] : [...prior.pages, page];
    const overflow = Math.max(0, appended.length - MAX_EVIDENCE_PAGES);
    setState({
      status: 'ready',
      pages: overflow > 0 ? appended.slice(overflow) : appended,
      nextOffset: page.nextOffset,
      truncatedPages: (prior.truncatedPages ?? 0) + (page.truncated ? 1 : 0),
      droppedPages: (prior.droppedPages ?? 0) + overflow,
    });
  } catch (error) {
    setState({
      status: 'error',
      errorKind: typeof error?.evidenceKind === 'string' ? error.evidenceKind : 'http_error',
      errorStatus: typeof error?.status === 'number' ? error.status : null,
    });
  } finally {
    evidenceInFlight.delete(flightKey);
  }
}

/** Collapse one evidence read: drop its retained pages (a later re-expansion
 *  refetches from offset 0) and start a new read lifetime — the generation
 *  bump lands even when no state is present, so a request already in flight
 *  is discarded on completion rather than resurrecting the read. The
 *  reference itself stays published. */
export function resetEvidenceRead(reference) {
  evidenceReadGenerations.set(reference, (evidenceReadGenerations.get(reference) ?? 0) + 1);
  if (!evidenceReads.value.has(reference)) return;
  const map = new Map(evidenceReads.value);
  map.delete(reference);
  evidenceReads.value = map;
}

/** Bounded run-wide entity retention. The map holds latest-per-key rows;
 *  past the cap the least-recently-applied trial-scoped rows are evicted
 *  (the selected trial's rows are evicted only when nothing else remains)
 *  and the eviction is counted here for a visible marker — never silent. */
export const MAX_ENTITY_ROWS = 4096;
/** Count of entity rows evicted from the bounded store since the run loaded. */
export const entityEvictions = signal(0);
/** Count of per-dimension revision guards evicted past their retention
 *  bound. Guards outlive their rows as dedupe tombstones but never grow
 *  without bound; eviction is counted here — visible, never silent. */
export const guardEvictions = signal(0);

/** Trial pagination beyond the snapshot's first page: the snapshot's
 *  next_cursor, any explicitly fetched extra trial rows, and the last paging
 *  failure. The UI labels a paged table partial and never claims
 *  completeness. */
export const trialPaging = signal({
  nextCursor: null,
  extraRows: [],
  failed: null,
  /** Fetched page rows evicted past the retention bound — counted for a
   *  visible marker, never silent. Resets with each snapshot. */
  evictedRows: 0,
  /** Per-trial scope-ending facts (agent-stage seal / finished terminal)
   *  retained when their fetched source row evicts past the page bound:
   *  trialKey → { seal: { atNs } | null, terminal: { classification,
   *  atNs } | null }. An evicted row is often the ONLY proof bounding that
   *  trial's open spans; losing it would flip them back to running. A
   *  record that is itself discarded (retention overflow or a snapshot
   *  reset) folds into `discardedScopeBounds` first: the loss degrades the
   *  trial's retained open spans to an explicit unknown state, never back
   *  to running. The records carry no journal or stream position of their
   *  own — the paged rows project none — and are generation-bound exactly
   *  like the rows they came from: the map resets with each snapshot
   *  install, so a retained fact can never survive into a superseded
   *  generation. */
  retainedScopeEnds: new Map(),
  /** Retained scope-end records dropped past their own retention bound —
   *  counted for a visible marker, never silent. Resets with each
   *  snapshot. */
  evictedScopeEnds: 0,
  /** The snapshot generation pages are bound to. A snapshot install bumps
   *  it; a late completion bound to a superseded snapshot is discarded,
   *  never appended after the reset. */
  generation: 0,
  /** The cursor of the one in-flight page fetch, or null — concurrent
   *  "load next page" requests dedupe onto it, never append twice. */
  inFlightCursor: null,
  /** True while a typed paging failure (resync_required / cursor_invalid)
   *  is being recovered by a snapshot refetch: the table presents its
   *  refreshing state, never an error dead-end. Cleared by the refetched
   *  snapshot's paging re-anchor. */
  refreshing: false,
});
/** Set by the shell once the observe client exists:
 *  (cursor) => Promise<{ repetitions, next_cursor }>. */
export const trialPageLoader = signal(null);
/** Set by the shell with the loader: invoked with the typed reason when a
 *  page fetch fails with resync_required/cursor_invalid — the client
 *  refetches the snapshot, which re-anchors trial paging. */
export const trialPageResyncHandler = signal(null);
/** Bound on fetched trial rows retained client-side; past it the oldest
 *  fetched rows drop into the visible eviction count. The snapshot's own
 *  first page is never evicted here. */
export const MAX_TRIAL_PAGE_ROWS = 2000;
/** Bound on retained per-trial scope-end records, aligned with the fetched
 *  row bound: the records exist only because rows evicted, so they never
 *  need to outnumber the live row window. Eviction past the bound is FIFO
 *  and counted in `evictedScopeEnds` — visible, never silent; the selected
 *  trial's record is protected while any other record remains (the
 *  entity-row eviction rule), and a record whose trial still has resident
 *  span observations NEVER evicts: proof lives at least as long as the
 *  spans it bounds (the same lifetime rule as the discarded-bound markers;
 *  the map may hold the numeric bound's worth of pinned records, which is
 *  itself bounded by the entity/log retention). A discarded record folds
 *  into the `discardedScopeBounds` marker first: losing the proof degrades
 *  the trial's retained open spans to the explicit unknown state ("ended —
 *  bound no longer retained"), NEVER back to running. */
export const MAX_RETAINED_SCOPE_ENDS = MAX_TRIAL_PAGE_ROWS;

/** Per-scope "scope-end bound discarded" markers: scopeKey → { seal:
 *  boolean, terminal: boolean, stop: boolean } — the kinds of scope-ending
 *  proof that were OBSERVED for the scope and then discarded by a retention
 *  bound or a snapshot reset. The scope is an TRIAL key for the
 *  agent-stage seal / finished terminal, a SESSION key for an observed
 *  session stop (the per-session stop class: a lost stop must never reopen
 *  the session's own span or a surviving open child). The marker carries
 *  the invariant that losing presentation data never reads as renewed
 *  execution: while the scope has retained open spans and no bound source
 *  survives (log, snapshot, fetched pages, retained record), the spans
 *  degrade to the explicit unknown state, NEVER back to running. Markers
 *  survive same-epoch resyncs and epoch changes (they ARE the across-reset
 *  memory of the loss) and are cleared only by a cross-run replace — they
 *  belong to the run's identity space. */
export const discardedScopeBounds = signal(new Map());
/** Discarded-bound markers evicted past their own retention bound — counted
 *  for a visible marker, never silent. A marker evicts ONLY once no span
 *  observation of its scope survives anywhere (the entity rows and the
 *  bounded observation log): nothing renders for the scope any more, so the
 *  eviction can never reopen a span — the count still says the last memory
 *  of the loss is gone until a reconnect re-fetches the proof. */
export const discardedScopeBoundEvictions = signal(0);
/** Bound on retained discarded-bound markers, aligned with the retained
 *  record bound. Eviction past the bound is FIFO and counted in
 *  `discardedScopeBoundEvictions`, but a marker whose scope still has
 *  resident span observations NEVER evicts: proof lives at least as long as
 *  the spans it bounds — aligned with the observation-log/entity retention,
 *  not an independently-expiring layer. When every remaining marker is
 *  pinned by a surviving span the map simply holds them (the pinned count
 *  is bounded by the entity/log retention itself); the conservative
 *  explicit-unknown state is what a span reads while its proof's marker
 *  survives, so losing proof while spans survive is impossible by
 *  construction. */
const MAX_DISCARDED_SCOPE_BOUNDS = MAX_RETAINED_SCOPE_ENDS;

/** Set by the observation-log module at install: () => Iterable of scope
 *  keys (trial keys and session keys) whose span observations survive in
 *  the bounded per-trial logs. The store cannot import the log back (the
 *  log imports the store), so the log's half of span residency arrives
 *  through this hook; the entity-row half is store-local. */
export const spanResidencyProbe = signal(null);

/** The scope keys (trial keys AND session keys) with at least one
 *  resident span observation: the store's session/model-call/tool entity
 *  rows, plus whatever the observation log still holds (via
 *  `spanResidencyProbe`). Computed once per eviction pass. */
function residentSpanScopes() {
  const scopes = new Set();
  for (const [key, row] of entities.value) {
    const entity = row?.entityId;
    const kind = entity?.kind;
    if (kind !== 'session' && kind !== 'model_call' && kind !== 'tool_invocation') continue;
    const trialKey = trialKeyOf(entity);
    if (trialKey !== null) scopes.add(trialKey);
    if (kind === 'session') scopes.add(key);
    else if (trialKey !== null) scopes.add(`session:${trialKey}/${entity.session}`);
  }
  const fromLog = spanResidencyProbe.value?.();
  if (fromLog) {
    for (const key of fromLog) scopes.add(key);
  }
  return scopes;
}

/** Record that a scope-ending proof for `scopeKey` (a trial key, or a
 *  session key for the stop kind) was observed and then discarded (`kinds`:
 *  { seal, terminal, stop } — the proof kinds the discarded source
 *  carried). Merges with any prior marker; the newest loss refreshes the
 *  marker's FIFO position. Every retention path that drops a scope-end
 *  bound source — retained-record overflow, snapshot reset (including the
 *  still-resident fetched rows and the prior snapshot's own rows),
 *  observation-log eviction, entity-row eviction — notes the marker here,
 *  so the loss never reads as renewed execution for the scope's retained
 *  open spans. */
export function noteScopeBoundDiscarded(scopeKey, kinds = {}) {
  if (typeof scopeKey !== 'string' || scopeKey.length === 0) return;
  const seal = kinds?.seal === true;
  const terminal = kinds?.terminal === true;
  const stop = kinds?.stop === true;
  if (!seal && !terminal && !stop) return;
  const current = discardedScopeBounds.value;
  const prior = current.get(scopeKey);
  const merged = {
    seal: prior?.seal === true || seal,
    terminal: prior?.terminal === true || terminal,
    stop: prior?.stop === true || stop,
  };
  if (
    prior !== undefined &&
    merged.seal === prior.seal &&
    merged.terminal === prior.terminal &&
    merged.stop === prior.stop
  ) {
    return; // no new information: keep the marker's FIFO position
  }
  const next = new Map(current);
  // delete-then-set: the newest loss is the youngest FIFO entry.
  next.delete(scopeKey);
  next.set(scopeKey, merged);
  const selectedTrial = selection.value.trialKey;
  // Proof lives at least as long as the spans it bounds: a marker evicts
  // only when NO span observation of its scope survives (neither in the
  // entity rows nor in the bounded log). When every remaining marker is
  // pinned by a surviving span the bound holds them — bounded by the
  // entity/log retention itself, never an independently-expiring layer.
  const resident = next.size > MAX_DISCARDED_SCOPE_BOUNDS ? residentSpanScopes() : null;
  while (next.size > MAX_DISCARDED_SCOPE_BOUNDS) {
    let victim = null;
    for (const key of next.keys()) {
      if (key === selectedTrial && next.size > 1) continue;
      if (resident?.has(key) === true) continue;
      victim = key;
      break;
    }
    if (victim === null) break; // every remaining marker still bounds a surviving span
    next.delete(victim);
    discardedScopeBoundEvictions.value += 1;
  }
  discardedScopeBounds.value = next;
}

/** The scope-ending facts one fetched trial row carries for its trial, or
 *  null: the agent-stage seal and the finished terminal are the only
 *  per-trial scope ends the paged rows project. */
function scopeEndFactsOf(row) {
  const state = row?.state ?? {};
  const t = row?.repetition;
  if (!t || typeof state.trial_index !== 'number') return null;
  const seal =
    typeof row.agent_stage_sealed_at_ns === 'number'
      ? { atNs: row.agent_stage_sealed_at_ns }
      : null;
  const terminal =
    state.state === 'finished'
      ? {
          classification: state.classification ?? null,
          atNs: typeof row.last_activity_at_ns === 'number' ? row.last_activity_at_ns : null,
        }
      : null;
  if (seal === null && terminal === null) return null;
  return {
    key: entityKey({ kind: 'trial', trial: { repetition: t, trial_index: state.trial_index } }),
    seal,
    terminal,
  };
}

/** The scope-ending fact one LIVE-trial summary carries for its trial
 *  (the agent-stage seal; a live row is never terminal), or null. The live
 *  row's seal fact is a bound source like any other: a snapshot replacement
 *  that drops the live listing discards it. */
function scopeEndFactsOfLiveSummary(summary) {
  const trial = summary?.trial;
  if (!trial?.repetition || typeof trial.trial_index !== 'number') return null;
  if (typeof summary.agent_stage_sealed_at_ns !== 'number') return null;
  return {
    key: entityKey({ kind: 'trial', trial: trial }),
    seal: { atNs: summary.agent_stage_sealed_at_ns },
    terminal: null,
  };
}

/** Note the discarded-bound marker for one discarded row-shaped source (a
 *  fetched page row or a replaced snapshot trial row): its scope-ending
 *  facts were observed and their source is gone. */
function noteDiscardedRowScopeEnds(row) {
  const facts = scopeEndFactsOf(row);
  if (facts === null) return;
  noteScopeBoundDiscarded(facts.key, {
    seal: facts.seal !== null,
    terminal: facts.terminal !== null,
  });
}

/** Fold the scope-ending facts of evicted fetched rows into the retained
 *  per-trial records. The facts are immutable within the snapshot
 *  generation the pages are pinned to, so a retained kind is never
 *  overwritten. Records past MAX_RETAINED_SCOPE_ENDS drop oldest-first into
 *  the visible eviction count — except a record whose trial still has
 *  resident span observations NEVER evicts: proof lives at least as long as
 *  the spans it bounds. Returns the input map untouched (and evicts
 *  nothing) when no dropped row carried a scope end. */
function foldEvictedScopeEnds(dropped, retainedScopeEnds) {
  let map = retainedScopeEnds;
  let evicted = 0;
  for (const row of dropped) {
    const facts = scopeEndFactsOf(row);
    if (facts === null) continue;
    if (map === retainedScopeEnds) map = new Map(retainedScopeEnds);
    const prior = map.get(facts.key);
    map.set(facts.key, {
      seal: prior?.seal ?? facts.seal,
      terminal: prior?.terminal ?? facts.terminal,
    });
  }
  if (map !== retainedScopeEnds) {
    const selectedTrial = selection.value.trialKey;
    const resident = map.size > MAX_RETAINED_SCOPE_ENDS ? residentSpanScopes() : null;
    while (map.size > MAX_RETAINED_SCOPE_ENDS) {
      // The selected trial's proof is protected while any other record
      // remains (the entity-row eviction rule): it is often the only bound
      // for the trial on screen. A record whose trial has resident span
      // observations is protected absolutely — its eviction could reopen a
      // surviving span. When nothing unpinned remains the bound simply
      // holds the pinned records (bounded by the entity/log retention).
      let victim = null;
      for (const key of map.keys()) {
        if (key === selectedTrial && map.size > 1) continue;
        if (resident?.has(key) === true) continue;
        victim = key;
        break;
      }
      if (victim === null) break;
      const record = map.get(victim);
      map.delete(victim);
      evicted += 1;
      // Discarding the proof must never read as renewed execution: the
      // bound-was-discarded marker degrades the trial's retained open
      // spans to the explicit unknown state, never back to running.
      noteScopeBoundDiscarded(victim, {
        seal: record?.seal !== null && record?.seal !== undefined,
        terminal: record?.terminal !== null && record?.terminal !== undefined,
      });
    }
  }
  return { map, evicted };
}

/** Append one fetched repetition page (the `/repetitions?cursor=` route). A page
 *  bound to a superseded snapshot generation or a stale in-flight cursor is
 *  discarded, never appended after a reset. Rows evicted past the retention
 *  bound first fold their scope-ending facts into `retainedScopeEnds`: the
 *  seal or terminal a row carried is often the ONLY proof bounding that
 *  trial's open spans, and the eviction must never flip a bounded span
 *  back to running. */
export function applyTrialPage(page, generation, cursor) {
  const current = trialPaging.value;
  if (typeof generation === 'number' && generation !== current.generation) return;
  if (cursor !== undefined && current.inFlightCursor !== cursor) return;
  let extraRows = [...current.extraRows, ...(page?.repetitions ?? [])];
  let evictedRows = current.evictedRows;
  let retainedScopeEnds = current.retainedScopeEnds;
  let evictedScopeEnds = current.evictedScopeEnds;
  if (extraRows.length > MAX_TRIAL_PAGE_ROWS) {
    const over = extraRows.length - MAX_TRIAL_PAGE_ROWS;
    const folded = foldEvictedScopeEnds(extraRows.slice(0, over), retainedScopeEnds);
    retainedScopeEnds = folded.map;
    evictedScopeEnds += folded.evicted;
    extraRows = extraRows.slice(over);
    evictedRows += over;
  }
  trialPaging.value = {
    ...current,
    nextCursor: page?.next_cursor ?? null,
    extraRows,
    evictedRows,
    retainedScopeEnds,
    evictedScopeEnds,
    failed: null,
    inFlightCursor: null,
  };
}

/** Record a trial-paging failure; the table keeps its first page visible. A
 *  failure bound to a superseded snapshot generation is discarded. A TYPED
 *  failure (the client's TrialPageResyncError brand: resync_required or
 *  cursor_invalid) is never recorded as an error — the cursor belongs to a
 *  snapshot the server no longer serves, so the same retry would fail
 *  forever. Paging resets (fetched rows are pinned to the obsolete
 *  snapshot) and the shell's resync handler refetches the snapshot, which
 *  re-anchors paging from the fresh first page. */
export function noteTrialPageFailure(error, generation, cursor) {
  const current = trialPaging.value;
  if (typeof generation === 'number' && generation !== current.generation) return;
  if (cursor !== undefined && current.inFlightCursor !== cursor) return;
  const resyncReason =
    error && typeof error.trialPageResync === 'string' ? error.trialPageResync : null;
  if (resyncReason !== null) {
    // The retained facts are pinned to the same obsolete snapshot as the
    // rows they came from: they reset with them — and EVERY discarded bound
    // source folds into the discarded-bound markers first, so the loss
    // never reads as renewed execution for a trial with retained open
    // spans. That includes the still-resident fetched rows themselves: a
    // row discarded by the reset carries the same scope-ending facts as an
    // evicted one.
    for (const [key, record] of current.retainedScopeEnds) {
      noteScopeBoundDiscarded(key, {
        seal: record?.seal !== null && record?.seal !== undefined,
        terminal: record?.terminal !== null && record?.terminal !== undefined,
      });
    }
    for (const row of current.extraRows) {
      noteDiscardedRowScopeEnds(row);
    }
    trialPaging.value = {
      nextCursor: null,
      extraRows: [],
      failed: null,
      evictedRows: 0,
      retainedScopeEnds: new Map(),
      evictedScopeEnds: 0,
      // The refetched snapshot bumps the generation when it re-anchors;
      // until it lands, page fetches stay disabled (nextCursor is null).
      generation: current.generation,
      inFlightCursor: null,
      refreshing: true,
    };
    trialPageResyncHandler.value?.(resyncReason);
    return;
  }
  trialPaging.value = { ...current, inFlightCursor: null, failed: String(error) };
}

/** The user's stable selection (deep-linked; never auto-advanced). */
export const selection = signal({
  trialKey: null, // entityKey() of a trial entity
  eventId: null,
  view: 'overview', // overview | tasks | trial
});

/** Transcript follow: off | following | paused (paused by reading). */
export const followTranscript = signal('off');
/** Time-window follow: whether the timeline tracks "now". */
export const followTime = signal(true);
/** The observer-clock instant follow-time paused at, or null while
 *  following. Held in the store (not component state) so a remounted
 *  timeline or ribbon freezes ongoing spans at the SAME instant — a paused
 *  view never re-anchors across a remount. */
export const followFrozenNs = signal(null);

/** Pause follow-time, freezing ongoing spans at the given observer-clock
 *  instant. The first freeze wins while paused: a later pause never moves
 *  already-frozen spans. */
export function pauseTimeFollow(frozenNs) {
  if (followFrozenNs.value === null && typeof frozenNs === 'number') {
    followFrozenNs.value = frozenNs;
  }
  followTime.value = false;
}

/** Resume follow-time: the frozen instant clears and ongoing spans track
 *  the observer clock again. */
export function resumeTimeFollow() {
  followFrozenNs.value = null;
  followTime.value = true;
}
/** Events arrived for the selected trial while transcript follow was
 *  paused. Resets on resume AND on selection change: the count belongs to
 *  the trial it was counted against. */
export const newEventsWhilePaused = signal(0);

let lastWatchedTrialKey = selection.value.trialKey;
effect(() => {
  const key = selection.value.trialKey;
  if (key !== lastWatchedTrialKey) {
    lastWatchedTrialKey = key;
    newEventsWhilePaused.value = 0;
  }
});

/** Aggregate state: the latest of (streamed run summary, snapshot). The
 *  summary is coalescable and always newer than the snapshot it follows. */
export const aggregates = computed(
  () => runSummary.value?.aggregates ?? snapshot.value?.aggregates ?? null,
);
export const capabilities = computed(() => snapshot.value?.capabilities ?? {});

// -- Revision guards ---------------------------------------------------------
//
// One guard per (entity key, fact dimension), mirroring the reducer:
// committed lifecycle facts order by journal position (generation, seq);
// provisional facts order by the per-entity revision counter of their own
// dimension; settled calls are an append-set deduped exactly by revision.
// Nothing compares a journal position against a provisional counter.

/** The fact dimension of a payload kind. Provisional kinds share the
 *  reducer's dimension names; committed kinds each keep their own. */
export function factDimensionOf(payload) {
  switch (payload?.kind) {
    case 'trial_stage_changed':
      return 'stage';
    case 'trial_budget_known':
      return 'budget';
    case 'model_call_settled':
      return 'settled';
    case 'admission_paused':
      return 'admission';
    case 'run_summary_observed':
      return 'summary';
    default:
      return payload?.kind ?? 'unknown';
  }
}

/** entity key → (dimension → guard). Committed guard: { generation, seq,
 *  seen } — the journal-newest accepted position plus a bounded set of every
 *  accepted position key: committed lifecycle facts are never latest-wins,
 *  because journal repair can deliver an EARLIER position after a later one
 *  and the reducer's journal-ordered history keeps both (a distinct earlier
 *  retry is a fact, not a stale duplicate). Provisional guard: last accepted
 *  revision. Settled guard: { max, below } — max plus a bounded trailing set
 *  of accepted out-of-order revisions below it, so duplicates never
 *  double-apply and distinct late calls still count. */
const dimensionGuards = new Map();
/** Bounded trailing set for the settled append-set dimension. */
const SETTLED_TRAILING_WINDOW = 256;
/** Bound on each committed dimension's accepted-position set; eviction past
 *  it re-accepts an ancient replay as new (the transport boundary keeps that
 *  rare), never grows the set without bound. */
const COMMITTED_SEEN_BOUND = 256;
/** Guard-key retention bound, aligned with the entity-row cap with
 *  headroom: guards outlive their entity rows as dedupe tombstones but
 *  never grow without bound. Eviction past the bound is FIFO and counted
 *  in `guardEvictions` — visible, never silent. A replayed fact whose
 *  guard was evicted re-applies as new; the transport boundary keeps that
 *  rare (post-resync replays dedupe against `stream_boundary` first). */
const MAX_DIMENSION_GUARD_KEYS = MAX_ENTITY_ROWS * 2;

function enforceDimensionGuardBounds() {
  while (dimensionGuards.size > MAX_DIMENSION_GUARD_KEYS) {
    const oldest = dimensionGuards.keys().next();
    if (oldest.done) break;
    dimensionGuards.delete(oldest.value);
    guardEvictions.value += 1;
  }
}

function journalNewer(journal, prior) {
  if (!prior) return true;
  if (journal.generation !== prior.generation) return journal.generation > prior.generation;
  return journal.seq > prior.seq;
}

/** Whether the envelope is a fresh fact in its dimension; refreshes the
 *  guard when it is. Duplicates and stale facts return false. */
function acceptByDimension(key, envelope) {
  let byDimension = dimensionGuards.get(key);
  if (!byDimension) {
    byDimension = new Map();
    dimensionGuards.set(key, byDimension);
    enforceDimensionGuardBounds();
  }
  const dimension = factDimensionOf(envelope);
  if (envelope.authority === 'committed_lifecycle') {
    const journal = envelope.journal;
    if (!journal || typeof journal.seq !== 'number') {
      // A committed observation without a journal position violates the
      // wire contract; accept it as its own fact rather than guess an order,
      // but it can never displace a journaled guard.
      return !byDimension.has(`${dimension}:unjournaled:${envelope.entity_revision}`)
        ? (byDimension.set(`${dimension}:unjournaled:${envelope.entity_revision}`, true), true)
        : false;
    }
    const generation = typeof journal.generation === 'number' ? journal.generation : 0;
    const positionKey = `${generation}:${journal.seq}`;
    const guard = byDimension.get(dimension);
    if (!guard) {
      byDimension.set(dimension, { generation, seq: journal.seq, seen: new Set([positionKey]) });
      return true;
    }
    if (guard.seen.has(positionKey)) return false; // exact redelivery: dedupe
    // Any unseen journal position is a distinct committed fact: set
    // semantics, not latest-wins — a repair-restored EARLIER position still
    // applies once (journal-ordered consumers keep it as history).
    guard.seen.add(positionKey);
    if (guard.seen.size > COMMITTED_SEEN_BOUND) {
      const oldest = guard.seen.keys().next();
      if (!oldest.done) guard.seen.delete(oldest.value);
    }
    if (journalNewer(journal, guard)) {
      guard.generation = generation;
      guard.seq = journal.seq;
    }
    return true;
  }
  const revision = envelope.entity_revision;
  if (dimension === 'settled') {
    let guard = byDimension.get('settled');
    if (!guard) {
      guard = { max: -1, below: new Set() };
      byDimension.set('settled', guard);
    }
    if (revision === guard.max || guard.below.has(revision)) return false;
    if (revision > guard.max) {
      guard.max = revision;
      for (const r of guard.below) {
        if (r < revision - SETTLED_TRAILING_WINDOW) guard.below.delete(r);
      }
    } else {
      guard.below.add(revision);
    }
    return true;
  }
  const prior = byDimension.get(dimension);
  if (prior !== undefined && revision <= prior) return false;
  byDimension.set(dimension, revision);
  return true;
}

/** A stable, collision-free row id for presentation logs and deep links:
 *  committed facts key on their journal position, provisional facts on their
 *  dimension's revision. Stable across reloads for replayed streams. */
export function rowStableId(key, envelope) {
  const dimension = factDimensionOf(envelope);
  if (envelope.authority === 'committed_lifecycle' && envelope.journal) {
    return `${key}#j${envelope.journal.generation}:${envelope.journal.seq}:${dimension}`;
  }
  return `${key}#${dimension}:${envelope.entity_revision}`;
}

/** Monotonic application order of accepted envelopes; rows carry it so
 *  consumers dedupe facts (not revisions) and overview axes pick the newest
 *  applied source. */
let applyCounter = 0;

/** Evict the least-recently-applied trial-scoped rows past the retention
 *  bound, counting every eviction for the visible marker. The selected
 *  trial's rows are evicted only when nothing else remains. */
function enforceEntityBounds(next) {
  if (next.size <= MAX_ENTITY_ROWS) return;
  const selectedTrial = selection.value.trialKey;
  const candidates = [];
  let nonSelected = 0;
  for (const [key, row] of next) {
    const isSelected = trialKeyOf(row.entityId) === selectedTrial;
    if (!isSelected) nonSelected += 1;
    candidates.push([key, row.appliedSeq ?? 0, isSelected]);
  }
  candidates.sort((a, b) => a[1] - b[1] || Number(a[2]) - Number(b[2]));
  let evicted = 0;
  for (const [key, , isSelected] of candidates) {
    if (next.size <= MAX_ENTITY_ROWS) break;
    // The selected trial's rows are protected while any other candidate
    // remains; when EVERY candidate is selected the bound wins and the
    // oldest evict anyway (the marker counts them — never grow without
    // bound, never evict silently).
    if (isSelected && nonSelected > 0) continue;
    if (!isSelected) nonSelected -= 1;
    // Evicting the trial's own latest row when it carries a scope-ending
    // fact is a bound source lost: note the discarded-bound marker so the
    // trial's retained open spans degrade to the explicit unknown state
    // once no other bound source survives — never back to running.
    const row = next.get(key);
    const evictedKind = row?.entityId?.kind === 'trial' ? row?.payload?.kind : null;
    if (evictedKind === 'agent_stage_sealed' || evictedKind === 'trial_finished') {
      noteScopeBoundDiscarded(key, {
        seal: evictedKind === 'agent_stage_sealed',
        terminal: evictedKind === 'trial_finished',
      });
    } else if (row?.entityId?.kind === 'session' && row?.payload?.kind === 'session_stopped') {
      // The per-session stop class: a session's stop bounds its own span
      // and its children's. The stop also lives in the bounded observation
      // log; when BOTH copies are gone an open child would otherwise read
      // running again — the marker under the SESSION's key carries the
      // loss, never renewed execution.
      noteScopeBoundDiscarded(key, { stop: true });
    }
    next.delete(key);
    evicted += 1;
  }
  if (evicted > 0) entityEvictions.value += evicted;
}

/** Apply one envelope: per-dimension idempotent upsert, paused-follow
 *  accounting. A run_summary_observed additionally updates the coalescable
 *  runSummary signal the shell/overview read ahead of the snapshot. */
export function applyEnvelope(envelope) {
  const key = entityKey(envelope.entity_id);
  if (!acceptByDimension(key, envelope)) {
    return; // Duplicate or stale within its fact dimension: never double-apply.
  }
  // The payload is flattened onto the wire envelope: the payload fields are
  // everything that is not envelope bookkeeping, with `kind` as its tag.
  const {
    schema: _schema,
    run_id: _runId,
    observation_epoch: _epoch,
    stream_sequence: _seq,
    entity_id: _entity,
    entity_revision: _revision,
    authority: _authority,
    observed_at_ns: _observed,
    producer: _producer,
    journal: _journalField,
    ...payload
  } = envelope;
  const appliedSeq = ++applyCounter;
  if (payload.kind === 'membership_seeded') {
    membership.value = { repetitions: payload.repetitions ?? [], concurrency: payload.concurrency ?? null };
  }
  if (payload.kind === 'admission_paused') {
    admissionEvent.value = { payload, appliedSeq, streamSequence: envelope.stream_sequence };
  }
  if (payload.kind === 'run_summary_observed') {
    const report = mergeReportStatus(finalReport.value, payload.final_report);
    runSummary.value = {
      aggregates: payload.aggregates ?? null,
      execution: payload.execution ?? null,
      admission: payload.admission ?? null,
      cancellation: payload.cancellation ?? null,
      seal: payload.seal ?? null,
      release: payload.release ?? null,
      final_report: payload.final_report ?? null,
      observedAtNs: envelope.observed_at_ns,
      appliedSeq,
    };
    // Merge the projector summary monotonically with the effective report:
    // newer same-run receipt-plane state survives an older summary baseline.
    // Continue the streamed fold from that merged state.
    streamedReportFold.value = report;
  }
  if (payload.kind === 'report_finalized' || payload.kind === 'report_unavailable') {
    // Fold onto the CURRENT effective axis: the snapshot/summary baseline is
    // projector state older than this row; reducer precedence applies.
    streamedReportFold.value = foldReportAxis(
      streamedReportFold.value ?? runSummary.value?.final_report ?? snapshot.value?.final_report ?? null,
      payload,
    );
  }
  if (payload.evidence_refs !== undefined) {
    // The serving side's reference-publication seam (see evidenceRefs). Only
    // trial-scoped rows carry per-trial references.
    foldEvidenceRefs(trialKeyOf(envelope.entity_id), payload.evidence_refs);
  }
  if (payload.kind === 'trial_evidence_published') {
    // A pure reference publication: the references fold above; the carrier
    // itself is not a presentation fact — it must never displace the
    // trial's substantive latest row (terminal/seal/stage) in the entities
    // map or append to the observation log.
    return;
  }
  const next = new Map(entities.value);
  next.set(key, {
    revision: envelope.entity_revision,
    epoch: envelope.observation_epoch,
    authority: envelope.authority,
    payload,
    entityId: envelope.entity_id,
    streamSequence: envelope.stream_sequence,
    producer: envelope.producer ?? null,
    observedAtNs: envelope.observed_at_ns,
    journal: envelope.journal ?? null,
    dimension: factDimensionOf(payload),
    appliedSeq,
  });
  enforceEntityBounds(next);
  entities.value = next;
  if (
    followTranscript.value === 'paused' &&
    selection.value.trialKey &&
    trialKeyOf(envelope.entity_id) === selection.value.trialKey
  ) {
    newEventsWhilePaused.value += 1;
  }
}

/** Install a snapshot, preserving selection by stable identity. A cross-run
 *  replace is never a merge: streamed entity state from another run is
 *  cleared, and the paused-arrival counter resets. A producer restart (new
 *  observation epoch) drops old PROVISIONAL rows and their revision guards —
 *  explicitly incomplete, never reconstructed — while committed journal
 *  guards survive (the journal is durable across epochs). A same-epoch
 *  resync SUPERSEDES retained streamed state at or below the snapshot's
 *  transport boundary (stream_boundary): those facts are inside the
 *  snapshot's authoritative rows, and a retained row must not linger to
 *  fight them (an earlier-streamed Agent stage row would otherwise override
 *  the snapshot's newer Verify state). The fresh snapshot supersedes any
 *  streamed run summary, re-seeds the gap-notice presentation from its
 *  coalesced record, and re-anchors trial paging (superseding every
 *  in-flight page fetch). */
export function applySnapshot(next) {
  const prior = snapshot.value;
  const crossRun = prior !== null && prior.run.run_id !== next.run.run_id;
  const report = crossRun ? next.final_report : mergeReportStatus(finalReport.value, next.final_report);
  if (crossRun) {
    entities.value = new Map();
    membership.value = null;
    admissionEvent.value = null;
    newEventsWhilePaused.value = 0;
    dimensionGuards.clear();
    applyCounter = 0;
    entityEvictions.value = 0;
    guardEvictions.value = 0;
    // The report axis and evidence references/reads belong to the old run's
    // identity space: a cross-run replace clears them (a fresh snapshot
    // re-establishes the report axis; references are run-scoped
    // capabilities that revalidate server-side, so same-run resyncs and
    // epoch changes KEEP them — the projector re-reads the publication for
    // the snapshot it serves).
    streamedReportFold.value = null;
    evidenceRefs.value = new Map();
    evidenceReads.value = new Map();
    // A cross-run replace starts a new read-lifetime EPOCH (never reset) so
    // the old run's in-flight requests neither suppress nor clobber — via
    // their finally — the new run's identical (epoch, reference, generation,
    // offset) keys; the per-reference generation space resets with it.
    evidenceReadEpoch += 1;
    evidenceReadGenerations.clear();
    // Discarded-bound markers belong to the old run's identity space: a
    // cross-run replace clears them rather than folding.
    discardedScopeBounds.value = new Map();
    discardedScopeBoundEvictions.value = 0;
  } else if (prior && prior.observation_epoch !== next.observation_epoch) {
    // Producer restart: replayed committed state replaces itself under the
    // same identity; old PROVISIONAL rows are explicitly incomplete and are
    // dropped, never reconstructed as known calls or tokens.
    const kept = new Map();
    for (const [key, row] of entities.value) {
      if (row.authority !== 'provisional_observation') kept.set(key, row);
    }
    entities.value = kept;
    for (const [key, byDimension] of dimensionGuards) {
      for (const [dimension, guard] of byDimension) {
        const isCommitted = typeof guard === 'object' && guard !== null && 'seq' in guard;
        if (!isCommitted) byDimension.delete(dimension);
      }
      if (byDimension.size === 0) dimensionGuards.delete(key);
    }
    admissionEvent.value = null; // provisional: explicitly incomplete across the restart
  } else if (prior) {
    // Same run, same epoch: drop retained rows at or below the snapshot's
    // transport boundary — the snapshot's authoritative rows supersede
    // them. Rows ABOVE the boundary are facts the snapshot cannot include
    // and stay. Guards are NOT trimmed against the boundary: the client's
    // transport dedupe already refuses every redelivery at or below it, and
    // a post-resync provisional fact carries a revision from the producer's
    // epoch-monotone counter (newer than anything the covered guard saw),
    // so retained guards never over-block. Committed journal guards are
    // durable across resyncs as before. Guard memory stays bounded by
    // MAX_DIMENSION_GUARD_KEYS.
    const boundary = next.stream_boundary ?? null;
    if (boundary !== null) {
      const kept = new Map();
      for (const [key, row] of entities.value) {
        if (typeof row.streamSequence === 'number' && row.streamSequence <= boundary) continue;
        kept.set(key, row);
      }
      entities.value = kept;
      const admission = admissionEvent.value;
      if (
        admission !== null &&
        typeof admission.streamSequence === 'number' &&
        admission.streamSequence <= boundary
      ) {
        admissionEvent.value = null;
      }
    }
  }
  snapshot.value = next;
  runSummary.value = null;
  streamedReportFold.value = report ?? null;
  // The snapshot carries the projector's recorded gaps coalesced; it
  // re-seeds the presentation, and streamed gap notices fold in above it.
  // A re-seed replaces rather than merges, so notices already folded in
  // from gap_notice frames are never double-counted after a resync.
  gaps.value = [...(next.gaps ?? [])];
  gapsEvicted.value = 0;
  // The retained scope-end facts are generation-bound like the rows they
  // came from and reset with them — but on a same-run install every
  // discarded bound source folds into the discarded-bound markers FIRST: a
  // reset (including a same-epoch resync) that omits the trial from the
  // replacement snapshot must degrade its retained open spans to the
  // explicit unknown state, never back to running. The sources: the
  // retained records; the still-resident fetched rows (a row discarded by
  // the reset carries the same scope-ending facts as an evicted one —
  // fold-before-discard); and the PRIOR snapshot's own rows, whose trial
  // rows carry the seal/terminal and whose live rows carry the seal. A
  // cross-run replace instead cleared the markers above.
  if (!crossRun) {
    for (const [key, record] of trialPaging.value.retainedScopeEnds) {
      noteScopeBoundDiscarded(key, {
        seal: record?.seal !== null && record?.seal !== undefined,
        terminal: record?.terminal !== null && record?.terminal !== undefined,
      });
    }
    for (const row of trialPaging.value.extraRows) {
      noteDiscardedRowScopeEnds(row);
    }
    for (const trial of prior?.repetitions ?? []) {
      noteDiscardedRowScopeEnds(trial);
    }
    for (const summary of prior?.live_trials ?? []) {
      const facts = scopeEndFactsOfLiveSummary(summary);
      if (facts !== null) noteScopeBoundDiscarded(facts.key, { seal: true });
    }
  }
  trialPaging.value = {
    nextCursor: next.next_cursor ?? null,
    extraRows: [],
    failed: null,
    evictedRows: 0,
    // The fresh snapshot's own rows are the authority now; a
    // stale-generation fact must never bound a span.
    retainedScopeEnds: new Map(),
    evictedScopeEnds: 0,
    // A snapshot install supersedes every page fetch bound to the prior
    // snapshot: late completions for an older generation are discarded.
    generation: trialPaging.value.generation + 1,
    inFlightCursor: null,
    // The fresh first page is the recovery the refreshing marker announced.
    refreshing: false,
  };
}

/** Pause transcript following (scroll-away, old-content selection, deep link). */
export function pauseTranscriptFollow() {
  if (followTranscript.value === 'following') followTranscript.value = 'paused';
}

/** Jump to latest: resume following and clear the arrival counter. */
export function resumeTranscriptFollow() {
  followTranscript.value = 'following';
  newEventsWhilePaused.value = 0;
}
