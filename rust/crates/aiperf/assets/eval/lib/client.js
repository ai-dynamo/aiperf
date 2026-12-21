// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Eval observation protocol client (`aiperf.eval.observe/1`).
 *
 * Same-origin HTTP snapshot + WebSocket subscription. The client owns the
 * connection state machine (connecting → catching_up → live, with
 * reconnecting/disconnected/offline_artifact) and the snapshot-to-delta
 * bridge; it never merges across runs or observation epochs, and a
 * `resync_required` always refetches a snapshot rather than guessing.
 *
 * A snapshot whose execution axis has already closed (finished with a
 * durable close record, or unresolved without one) is an offline artifact
 * view — an `eval view` of a retained run. The socket stays open and
 * heartbeats keep arriving (the retained-delta bridge and freshness
 * accounting still work), but the connection label reads Offline artifact,
 * never Live: nothing will execute again.
 *
 * Dedupe compares TRANSPORT sequences against TRANSPORT boundaries only:
 * an envelope's `stream_sequence` is deduped against the snapshot's
 * `stream_boundary`, never against `snapshot_revision` (the projection
 * revision — a dense count of applied envelopes, which diverges from the
 * transport sequence whenever an envelope reduces to duplicate/stale).
 *
 * Every async continuation is guarded by a connection generation: `stop()`
 * and terminal schema mismatches invalidate it, `resync()` supersedes
 * it, and a socket's close handler only schedules recovery for its own
 * generation — a resync-driven close never spawns an overlapping socket.
 *
 * WebSocket frame wrapper (the serving layer wraps every frame; envelope
 * `kind` fields stay unambiguous because they nest one level down):
 *   {"frame": "event",           "envelope": {ObservationEnvelope}}
 *   {"frame": "resync_required", "reason": "window_evicted"|"epoch_changed"|"run_mismatch"|"query_changed"|"journal_repaired"}
 *   {"frame": "heartbeat",       "at_ns": <i64>}
 *   {"frame": "gap_notice",      "notices": [{GapNotice}…]}
 *
 * `gap_notice` delivers projector-recorded coverage loss live, so a
 * permanently connected viewer sees it without waiting for a resync. Its
 * absence is normal: a serving layer without the frame kind records gaps on
 * the projection, and the next snapshot carries them coalesced.
 */

import { evalRunRefFromLocation, evalWsUrl } from './base.js';

export const ConnectionState = Object.freeze({
  CONNECTING: 'connecting',
  CATCHING_UP: 'catching_up',
  LIVE: 'live',
  RECONNECTING: 'reconnecting',
  DISCONNECTED: 'disconnected',
  OFFLINE_ARTIFACT: 'offline_artifact',
});

const BACKOFF_BASE_MS = 1000;
const BACKOFF_CAP_MS = 30000;
/** Server heartbeats every 5s; freshness display derives from this, not from
 *  socket health alone. */
export const HEARTBEAT_EXPECT_MS = 5000;

/** Finalization poll cadence (ms): the receipt plane's terminal axes
 *  (sealed report, release) resolve outside the push stream, so after the
 *  projected execution reaches a terminal state the client re-reads its
 *  authorized snapshot on this bounded cadence until both axes resolve. */
export const FINALIZATION_POLL_MS = 5000;
/** The only schema this client applies; anything else fails closed. */
export const OBSERVE_SCHEMA = 'aiperf.eval.observe/1';

/** Typed repetition-paging failure: the `/repetitions?cursor=` route's typed error
 *  bodies — HTTP 409 `{"error":{"kind":"resync_required","reason":…}}` and
 *  HTTP 400 `{"error":{"kind":"cursor_invalid"}}` — both mean the cursor is
 *  bound to a snapshot the server no longer serves, so retrying it repeats
 *  the failure forever. Recovery is a snapshot refetch + paging reset (the
 *  store's noteTrialPageFailure drives it off the `trialPageResync` brand),
 *  never a same-cursor retry and never a dead-end error row. */
export class TrialPageResyncError extends Error {
  constructor(reason, status) {
    super(`trials page → ${reason} (HTTP ${status})`);
    this.name = 'TrialPageResyncError';
    /** Brand for structural recognition across module boundaries (the store
     *  never imports the client): the resync reason string. */
    this.trialPageResync = reason;
    this.status = status;
  }
}

/** Typed evidence-fetch failure for the permissioned
 *  `/evidence/{opaque_reference}` route. The route's errors are the
 *  serving side's content-free vocabulary — 400 page_invalid, 403
 *  out_of_scope, 404 not_found, 409 unsealed_evidence / digest_mismatch,
 *  413 oversize, 503 unavailable — each a fixed `kind` token with no
 *  protected paths or record content. The kind drives the UI's honest
 *  message; retrying a 403/404/409 repeats the refusal by design (the
 *  reference is stale, foreign, or its evidence failed validation), so the
 *  UI offers retry only for transient kinds. */
export class EvidenceFetchError extends Error {
  constructor(kind, status) {
    super(`evidence → ${kind} (HTTP ${status})`);
    this.name = 'EvidenceFetchError';
    /** The typed kind token (brand for structural recognition across module
     *  boundaries — the store never imports the client). */
    this.evidenceKind = kind;
    this.status = status;
  }
}

/** The status→kind mapping when the error body carries no parseable kind
 *  (a proxy or a truncated body): still content-free, still typed. */
function evidenceKindForStatus(status) {
  switch (status) {
    case 400:
      return 'page_invalid';
    case 401:
    case 403:
      return 'reauthentication_required';
    case 404:
      return 'not_found';
    case 409:
      return 'digest_mismatch';
    case 413:
      return 'oversize';
    case 503:
      return 'unavailable';
    default:
      return 'http_error';
  }
}

/** Whether the kind is a transient failure worth an explicit user retry. */
export function evidenceKindIsTransient(kind) {
  return kind === 'unavailable' || kind === 'http_error';
}

/**
 * Fetch one page of permissioned evidence. `reference` is the opaque
 * server-minted `ev1.` string — the capability itself; the client never
 * constructs one (the scope's plan binding and content digests are
 * server-side facts). `page.offset` is the row offset for a trajectory page
 * or the byte offset for a payload/artifact window; `page.limit` selects
 * the serving side's documented default when null (it clamps to the
 * contract bounds). The caller renders the body as text, always.
 */
export async function fetchEvidencePage(apiBase, reference, { offset = 0, limit = null } = {}) {
  const params = new URLSearchParams();
  params.set('offset', String(offset));
  if (limit !== null) params.set('limit', String(limit));
  const resp = await fetch(
    `${apiBase}/evidence/${encodeURIComponent(reference)}?${params.toString()}`,
    { headers: { accept: 'application/json' } },
  );
  if (!resp.ok) {
    let kind = null;
    try {
      const body = await resp.json();
      kind = typeof body?.error?.kind === 'string' ? body.error.kind : null;
    } catch {
      // Content-free or unparseable body: the status-driven kind below.
    }
    throw new EvidenceFetchError(
      resp.status === 401 || resp.status === 403
        ? 'reauthentication_required'
        : kind ?? evidenceKindForStatus(resp.status),
      resp.status,
    );
  }
  return resp.json();
}

/** A snapshot whose execution axis already closed — finished with a durable
 *  close record, or unresolved without one — presents an offline artifact
 *  (an `eval view` retained run). A live run still executing at snapshot
 *  time never matches, and a later snapshot with a re-opened axis (a
 *  regrade) returns the connection to the live path. */
function isOfflineArtifactSnapshot(snapshot) {
  const status = snapshot?.execution?.status;
  return status === 'finished' || status === 'unresolved';
}

export class ObserveClient {
  /**
   * @param {object} opts
   * @param {string} opts.apiBase  a serving-base-resolved path, e.g.
   *   `<prefix>/api/v1/eval-observe/runs/<opaque>` (see `lib/base.js`)
   * @param {(snapshot: object) => void} opts.onSnapshot
   * @param {(envelopes: object[]) => void} opts.onEvents
   * @param {(state: string, detail?: object) => void} opts.onState
   * @param {(notices: object[]) => void} [opts.onGaps]  live gap_notice
   *   deliveries; optional — the next snapshot always carries the gaps a
   *   server without the frame kind recorded.
   */
  constructor({ apiBase, onSnapshot, onEvents, onState, onGaps }) {
    this.apiBase = apiBase;
    this.onSnapshot = onSnapshot;
    this.onEvents = onEvents;
    this.onState = onState;
    this.onGaps = onGaps ?? null;
    this.state = ConnectionState.CONNECTING;
    this.snapshotRevision = null;
    /** Transport boundary of the installed snapshot: envelope dedupe
     *  compares stream_sequence against this, never against the projection
     *  revision. */
    this.streamBoundary = null;
    this.observationEpoch = null;
    this.runId = null;
    this.lastMessageAt = null;
    this.lastHeartbeatAt = null;
    this.retryTrial = 0;
    this.socket = null;
    this.stopped = false;
    this.retryTimer = null;
    /** The pending finalization poll, when armed (see
     *  maybeScheduleFinalizationPoll). */
    this.finalizationTimer = null;
    /** Whether the terminal axes are still unresolved past terminal
     *  execution — the poll's re-arm condition. */
    this.finalizationPending = false;
    this.finalizationRequest = 0;
    /** Schema mismatches are terminal (never retried); transient failures
     *  get bounded backoff recovery. */
    this.schemaMismatch = false;
    /** Connection generation: stop() and terminal schema mismatches
     *  invalidate, resync() supersedes, and every async continuation (fetch
     *  resolution, socket handlers, retry timers) checks it before touching
     *  shared state. */
    this.generation = 0;
  }

  /** Whether this generation is still the live one. */
  isCurrent(generation) {
    return !this.stopped && generation === this.generation;
  }

  /** Fetch the snapshot, then subscribe from its boundary. */
  async start() {
    this.clearFinalizationPoll();
    const generation = this.generation;
    this.setState(ConnectionState.CONNECTING);
    try {
      const snapshot = await this.fetchSnapshot();
      if (!this.isCurrent(generation)) return;
      this.acceptSnapshot(snapshot);
      this.openSocket(generation);
      if (isOfflineArtifactSnapshot(snapshot)) {
        // Offline artifact: heartbeats and the retained-delta bridge stay
        // live, but the connection never presents as a live run.
        this.setState(ConnectionState.OFFLINE_ARTIFACT);
      }
    } catch (error) {
      if (!this.isCurrent(generation)) return;
      if (this.refuseSnapshotFailure(error)) return;
      this.setState(ConnectionState.DISCONNECTED, { error: String(error) });
      // A transient failure of the INITIAL snapshot fetch gets the same
      // bounded recovery as a dropped socket — never a dead end. A schema
      // mismatch is terminal: retrying re-fetches the same refused schema.
      if (!this.schemaMismatch) this.scheduleReconnect();
    }
  }

  async fetchSnapshot() {
    const resp = await fetch(`${this.apiBase}/snapshot`, {
      headers: { accept: 'application/json' },
    });
    if (!resp.ok) {
      const error = new Error(`snapshot → HTTP ${resp.status}`);
      error.status = resp.status;
      throw error;
    }
    return resp.json();
  }

  /** Fetch the next trial page pinned to an opaque cursor (the
   *  `/repetitions?cursor=` route). The route's typed failures — 409
   *  resync_required and 400 cursor_invalid — reject with a
   *  TrialPageResyncError so the caller refetches a snapshot and resets
   *  paging instead of retrying a cursor the server can never serve again. */
  async fetchTrialPage(cursor) {
    const resp = await fetch(
      `${this.apiBase}/repetitions?cursor=${encodeURIComponent(cursor)}`,
      { headers: { accept: 'application/json' } },
    );
    if (!resp.ok) {
      let kind = null;
      let reason = null;
      try {
        const body = await resp.json();
        kind = body?.error?.kind ?? null;
        reason = body?.error?.reason ?? null;
      } catch {
        // Content-free or unparseable body: the generic failure below.
      }
      if (resp.status === 409 && kind === 'resync_required') {
        throw new TrialPageResyncError(reason ?? 'resync_required', resp.status);
      }
      if (resp.status === 400 && kind === 'cursor_invalid') {
        throw new TrialPageResyncError('cursor_invalid', resp.status);
      }
      throw new Error(`trials page → HTTP ${resp.status}`);
    }
    return resp.json();
  }

  /** Authorization failures require an explicit login/access decision, not backoff. */
  refuseSnapshotFailure(error) {
    if (error instanceof SyntaxError) {
      this.failSchemaMismatch('malformed observation JSON rejected');
      return true;
    }
    if (error?.status !== 401 && error?.status !== 403) return false;
    this.failSchemaMismatch('Observation access refused — sign in again or request access.');
    return true;
  }

  /** Fail closed on an unsupported snapshot or event schema. Only an
   *  explicit reconnectNow() clears this terminal refusal. */
  failSchemaMismatch(error) {
    this.schemaMismatch = true;
    this.clearFinalizationPoll();
    this.generation += 1;
    if (this.retryTimer) {
      clearTimeout(this.retryTimer);
      this.retryTimer = null;
    }
    if (this.finalizationTimer) {
      clearTimeout(this.finalizationTimer);
      this.finalizationTimer = null;
    }
    this.finalizationPending = false;
    if (this.socket) {
      const old = this.socket;
      this.socket = null;
      old.close();
    }
    this.setState(ConnectionState.DISCONNECTED, { error });
  }

  /** Install a snapshot: identity, epoch, projection revision and transport
   *  boundary — the two are never interchanged. */
  acceptSnapshot(snapshot) {
    if (snapshot?.schema !== OBSERVE_SCHEMA) {
      // Unknown schema versions fail closed: the last clearly-labelled view
      // is preserved and nothing is applied.
      this.failSchemaMismatch(
        `unsupported observation schema ${JSON.stringify(snapshot?.schema)}`,
      );
      throw new Error('observation schema mismatch');
    }
    if (typeof snapshot.run?.run_id !== 'string' ||
        !Number.isSafeInteger(snapshot.observation_epoch) ||
        !Number.isSafeInteger(snapshot.snapshot_revision)) {
      this.failSchemaMismatch('malformed observation snapshot rejected');
      throw new Error('observation snapshot rejected');
    }
    if (this.runId !== null && snapshot.run.run_id !== this.runId) {
      // A cross-run replace is never a merge: reset everything through the
      // snapshot path only.
      this.snapshotRevision = null;
      this.streamBoundary = null;
    }
    this.clearFinalizationPoll();
    this.runId = snapshot.run.run_id;
    this.observationEpoch = snapshot.observation_epoch;
    this.snapshotRevision = snapshot.snapshot_revision;
    this.streamBoundary = snapshot.stream_boundary ?? null;
    this.onSnapshot(snapshot);
    this.maybeScheduleFinalizationPoll(snapshot);
  }

  /** Supersede timers AND outstanding reads, not only their timer handles. */
  clearFinalizationPoll() {
    this.finalizationRequest += 1;
    if (this.finalizationTimer) clearTimeout(this.finalizationTimer);
    this.finalizationTimer = null;
  }

  retryFinalization(generation) {
    if (!this.isCurrent(generation) || this.schemaMismatch || !this.finalizationPending) return;
    this.finalizationTimer = setTimeout(() => {
      this.finalizationTimer = null;
      this.finalizationPoll(generation);
    }, FINALIZATION_POLL_MS);
  }

  /** The receipt plane's terminal axes (sealed report, release) resolve
   *  outside the push stream — the results server overlays them on the
   *  snapshot at read time, and no pushed frame can carry the transition.
   *  Once the projected execution is terminal, re-read the authorized
   *  snapshot on a bounded cadence until both axes resolve, so a connected
   *  browser sees the sealed report and the release without a manual
   *  refresh. Nothing here opens sockets or touches projection state; each
   *  application re-arms or settles the poll. */
  maybeScheduleFinalizationPoll(snapshot) {
    if (this.finalizationTimer) {
      clearTimeout(this.finalizationTimer);
      this.finalizationTimer = null;
    }
    const status = snapshot?.execution?.status;
    const terminal = status === 'finished' || status === 'unresolved';
    const resolved =
      snapshot?.final_report?.status === 'available' && snapshot?.release === 'released';
    this.finalizationPending = terminal && !resolved;
    if (!this.finalizationPending || this.stopped) return;
    const generation = this.generation;
    this.finalizationTimer = setTimeout(() => {
      this.finalizationTimer = null;
      this.finalizationPoll(generation);
    }, FINALIZATION_POLL_MS);
  }

  /** A terminal lifecycle envelope over the live channel is when the
   *  receipt plane can seal: refresh the authorized snapshot immediately
   *  (its application re-evaluates the finalization poll), superseding any
   *  pending poll timer. No reconnect, no new socket. */
  finalizationRefresh() {
    if (this.stopped || this.schemaMismatch) return;
    if (this.finalizationTimer) {
      clearTimeout(this.finalizationTimer);
      this.finalizationTimer = null;
    }
    this.finalizationPending = true;
    this.finalizationPoll(this.generation);
  }

  async finalizationPoll(generation) {
    if (this.schemaMismatch || !this.isCurrent(generation)) return;
    const request = ++this.finalizationRequest;
    let snapshot;
    try {
      snapshot = await this.fetchSnapshot();
    } catch (error) {
      if (!this.isCurrent(generation) || request !== this.finalizationRequest) return;
      if (this.refuseSnapshotFailure(error)) return;
      // Only the latest read may re-arm recovery; obsolete failures do nothing.
      if (request === this.finalizationRequest) this.retryFinalization(generation);
      return;
    }
    if (this.schemaMismatch || !this.isCurrent(generation) || request !== this.finalizationRequest) return;
    if (snapshot?.schema === OBSERVE_SCHEMA && (
      snapshot?.run?.run_id !== this.runId ||
      snapshot.observation_epoch !== this.observationEpoch ||
      snapshot.snapshot_revision < this.snapshotRevision ||
      (this.streamBoundary !== null && snapshot.stream_boundary < this.streamBoundary)
    )) {
      this.setState(this.state, { rejected: 'stale_finalization_snapshot' });
      this.retryFinalization(generation);
      return;
    }
    try {
      this.acceptSnapshot(snapshot);
    } catch (error) {
      // Schema refusal already completed the terminal transition. Timer and
      // event callers must not surface it as an unhandled rejection.
      if (this.schemaMismatch) return;
      throw error;
    }
  }

  openSocket(generation = this.generation) {
    if (!this.isCurrent(generation)) return;
    const wsUrl = evalWsUrl(this.apiBase, window.location.href);
    wsUrl.searchParams.set('epoch', String(this.observationEpoch));
    wsUrl.searchParams.set('revision', String(this.snapshotRevision));
    this.setState(ConnectionState.CATCHING_UP);
    const socket = new WebSocket(wsUrl);
    this.socket = socket;

    socket.onmessage = (message) => {
      if (!this.isCurrent(generation)) return;
      this.lastMessageAt = Date.now();
      let frame;
      try {
        frame = JSON.parse(message.data);
      } catch {
        this.failSchemaMismatch('malformed observation JSON rejected');
        return;
      }
      this.handleFrame(frame, generation);
    };
    socket.onclose = () => {
      if (this.socket === socket) this.socket = null;
      // Only this generation's own unexpected close schedules recovery; a
      // resync-superseded or stopped socket closes quietly.
      if (this.isCurrent(generation)) this.scheduleReconnect();
    };
    socket.onerror = () => {
      socket.close();
    };
  }

  handleFrame(frame, generation = this.generation) {
    if (!frame || typeof frame !== 'object') {
      this.failSchemaMismatch('malformed observation frame rejected');
      return;
    }
    switch (frame.frame) {
      case 'event': {
        const envelope = frame.envelope;
        if (envelope?.schema !== OBSERVE_SCHEMA) {
          this.failSchemaMismatch('observation schema mismatch');
          return;
        }
        if (
          envelope.run_id !== this.runId ||
          envelope.observation_epoch !== this.observationEpoch
        ) {
          // Cross-run/cross-epoch frames are refused, never merged.
          return;
        }
        if (
          this.streamBoundary !== null &&
          envelope.stream_sequence <= this.streamBoundary
        ) {
          // A STATIC run's subscription bridge replays the whole retained
          // window from the projection's origin, so a fresh client receives
          // the admission-time evidence publications the snapshot cannot
          // carry (they are window-only server-side). The pure publication
          // carrier folds through the store's own path — idempotent
          // (content-bound references, per-target latest wins) and never an
          // entity row. Every other replayed envelope is a duplicate of the
          // snapshot boundary: idempotent skip, exactly as before (its
          // dimension guards may legitimately have evicted, so it must not
          // re-enter the fold).
          if (envelope.kind === 'trial_evidence_published') {
            this.onEvents([envelope]);
          }
          return;
        }
        this.streamBoundary = envelope.stream_sequence;
        this.onEvents([envelope]);
        if (this.state === ConnectionState.CATCHING_UP) {
          this.setState(ConnectionState.LIVE);
        }
        // A terminal lifecycle event is when the receipt plane can seal the
        // run — and the push stream never carries that transition. Refresh
        // the authorized snapshot now; its application (re)evaluates the
        // finalization poll.
        if (envelope.kind === 'generation_closed') {
          this.finalizationRefresh();
        }
        return;
      }
      case 'heartbeat':
        this.lastHeartbeatAt = Date.now();
        if (this.state === ConnectionState.CATCHING_UP) {
          // A heartbeat after subscribe means the bridge caught us up with no
          // intervening events.
          this.setState(ConnectionState.LIVE);
        }
        return;
      case 'resync_required':
        this.resync(frame.reason);
        return;
      case 'gap_notice':
        // Live-delivered coverage loss. The frame is informational: it never
        // changes the connection state and never triggers a resync. A
        // malformed one fails closed like any unknown frame — the refetched
        // snapshot carries the recorded gaps.
        if (!Array.isArray(frame.notices)) {
          this.resync('unknown_frame');
          return;
        }
        this.onGaps?.(frame.notices);
        return;
      default:
        // Unknown frame kinds fail closed: resync rather than drift.
        this.resync('unknown_frame');
    }
  }

  /** Snapshot refetch preserving nothing but identity selection (store-side).
   *  Supersedes the current connection generation: the old socket's close
   *  handler and any outstanding fetch belong to a dead generation and never
   *  schedule overlapping recovery. */
  async resync(reason) {
    if (this.stopped || this.schemaMismatch) return;
    const generation = ++this.generation;
    this.clearFinalizationPoll();
    if (this.socket) {
      const old = this.socket;
      this.socket = null;
      old.close();
    }
    if (this.stopped) return;
    this.setState(ConnectionState.CATCHING_UP, { resync: reason });
    try {
      const snapshot = await this.fetchSnapshot();
      if (this.schemaMismatch || !this.isCurrent(generation)) return;
      this.acceptSnapshot(snapshot);
      this.openSocket(generation);
      if (isOfflineArtifactSnapshot(snapshot)) {
        this.setState(ConnectionState.OFFLINE_ARTIFACT);
      }
    } catch (error) {
      if (!this.isCurrent(generation)) return;
      if (this.refuseSnapshotFailure(error)) return;
      this.setState(ConnectionState.DISCONNECTED, { error: String(error) });
      if (!this.schemaMismatch) this.scheduleReconnect();
    }
  }

  scheduleReconnect() {
    if (this.stopped || this.schemaMismatch) return;
    if (this.retryTimer) clearTimeout(this.retryTimer);
    this.setState(ConnectionState.RECONNECTING);
    const trial = Math.min(this.retryTrial++, 5);
    const backoff = Math.min(BACKOFF_BASE_MS * 2 ** trial, BACKOFF_CAP_MS);
    // Jitter fills at most 25% of the remaining headroom: the total wait
    // never exceeds the documented 30s cap.
    const jitter = Math.floor(Math.random() * (BACKOFF_CAP_MS - backoff) * 0.25);
    const generation = this.generation;
    this.retryTimer = setTimeout(() => {
      this.retryTimer = null;
      if (this.isCurrent(generation)) this.start();
    }, backoff + jitter);
  }

  /** Explicit user reconnect from a disconnected state. Supersedes any
   *  outstanding fetch or socket the way resync() does: an explicit
   *  reconnect never doubles up a connection. Clearing the terminal mismatch
   *  here also lets a transient failure of the explicit attempt back off. */
  reconnectNow() {
    this.clearFinalizationPoll();
    this.retryTrial = 0;
    this.schemaMismatch = false;
    if (this.retryTimer) {
      clearTimeout(this.retryTimer);
      this.retryTimer = null;
    }
    this.generation += 1;
    if (this.socket) {
      const old = this.socket;
      this.socket = null;
      old.close();
    }
    this.start();
  }

  stop() {
    this.clearFinalizationPoll();
    this.stopped = true;
    // Invalidate every outstanding continuation: fetches resolve into a dead
    // generation and open no socket.
    this.generation += 1;
    if (this.retryTimer) {
      clearTimeout(this.retryTimer);
      this.retryTimer = null; // a non-null timer handle means a LIVE pending retry
    }
    if (this.finalizationTimer) {
      clearTimeout(this.finalizationTimer);
      this.finalizationTimer = null;
    }
    if (this.socket) this.socket.close();
  }

  setState(state, detail) {
    this.state = state;
    this.onState(state, detail);
  }

  /** Milliseconds since the last frame of any kind, for the freshness
   *  label: a socket that never delivers a heartbeat still ages on
   *  any-frame silence, so it never shows Live forever. */
  lastObservationAgeMs() {
    return this.lastMessageAt === null ? null : Date.now() - this.lastMessageAt;
  }

  /** Milliseconds since the last heartbeat frame, when one has arrived. */
  heartbeatAgeMs() {
    return this.lastHeartbeatAt === null ? null : Date.now() - this.lastHeartbeatAt;
  }

  /** Whether the transport has gone quiet past twice the heartbeat
   *  interval while the socket claims to be open. The basis is the last
   *  heartbeat when one has arrived, else the last frame of ANY kind — a
   *  silently-dead socket whose heartbeat never arrives still goes stale,
   *  never confused with a quiet-but-live run. */
  isHeartbeatStale(nowMs = Date.now()) {
    const basis = this.lastHeartbeatAt ?? this.lastMessageAt;
    return basis !== null && nowMs - basis > HEARTBEAT_EXPECT_MS * 2;
  }
}

/** The run reference the page was opened on (path-embedded opaque id). */
export function runRefFromLocation(pathname = window.location.pathname) {
  return evalRunRefFromLocation(pathname);
}
