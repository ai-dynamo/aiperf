// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Endpoints and contract constants for the live-view projection.
 *
 * The browser is a projection *client*, not a reducer. It opens one WebSocket,
 * selects the `aiperf.live.view.v1` subprotocol, and installs the snapshot the
 * server pushes; there is no subscribe frame, because a fresh connection is
 * the whole request. No unscoped root route (`/ws`, `/api/config`,
 * `/api/progress`, `/api/server-metrics`) is contacted, and no raw
 * protocol-v2 event is interpreted here.
 *
 * The observed subject is the opaque host-owned id embedded in the page path
 * (`/runs/<id>` or `/sweeps/<id>`), mirroring how the eval observatory client
 * reads `/eval/<id>`. A page that names no subject is refused rather than
 * guessed at — the corrected client must not fall back to a root endpoint.
 */

/** The only projection schema this client applies. */
export const LIVE_VIEW_SCHEMA = 'aiperf.live.view/1';

/** The WebSocket subprotocol carrying reduced view state. */
export const LIVE_VIEW_SUBPROTOCOL = 'aiperf.live.view.v1';

/** Maximum parts one paged snapshot may declare (`MAX_SNAPSHOT_PARTS`). */
export const MAX_SNAPSHOT_PARTS = 64;

/** Maximum keyed operations one diff frame may carry (`MAX_DIFF_OPS`). */
export const MAX_DIFF_OPS = 4096;

/** Maximum bytes in one encoded frame (`MAX_DIFF_FRAME_BYTES`). The client
 *  refuses a larger frame before parsing it, so an oversized payload cannot
 *  become a parse cost or a partial interpretation. */
export const MAX_DIFF_FRAME_BYTES = 256 * 1024;

/** A decimal-string integer, the wire encoding for cursors, revisions and
 *  nanosecond timestamps. `JSON.parse` would round these past 2^53, so they
 *  are never converted to numbers on the way into state. */
export function isDecimalString(value) {
  return typeof value === 'string' && /^-?\d+$/.test(value);
}

/**
 * Page location → the subject this page observes, or null when it names none.
 *
 * Two deployments serve the same page, and the route shape follows the
 * deployment: locally the page is `/runs/<id>` and the server owns
 * `/api/live/...`; in-cluster the page is served from the dashboard prefix and
 * the run routes are the operator's own
 * `/api/v1/jobs/{namespace}/{name}`, whose identity cannot be guessed from a
 * path — it arrives as an explicit query, and a page that cannot name its run
 * refuses to connect rather than subscribing to whatever is first.
 */
export function subjectFromLocation(pathname, search) {
  // Defaults are read lazily: this module is also loaded outside a browser
  // (the projection tests run it in Node), where `window` does not exist.
  const location = typeof window !== 'undefined' ? window.location : null;
  const path = pathname ?? location?.pathname ?? '';
  const queryString = search ?? location?.search ?? '';
  const match = /^\/(runs|sweeps)\/([^/]+)/.exec(String(path ?? ''));
  if (match) {
    return {
      kind: 'local',
      subject: match[1] === 'runs' ? 'run' : 'sweep',
      id: decodeURIComponent(match[2]),
    };
  }
  const query = new URLSearchParams(String(queryString ?? ''));
  const namespace = query.get('ns');
  const name = query.get('name');
  if (!namespace || !name) return null;
  const epoch = query.get('epoch');
  return {
    kind: 'cluster',
    subject: query.get('subject') === 'sweep' ? 'sweep' : 'run',
    namespace,
    name,
    epoch: epoch ?? null,
  };
}

/**
 * Resolve a dashboard route against the page URL, keeping a serving prefix.
 *
 * The dashboard is served at ``<prefix>/dashboard/``, so a route written as
 * ``../api/v1/...`` climbs to the prefix root: ``/api/v1/...`` at origin root,
 * ``/aiperf/api/v1/...`` behind a gateway that serves the dashboard under
 * ``/aiperf``. A root-absolute route would drop that prefix and hit the
 * gateway itself.
 *
 * Defaults are read lazily: this module is also loaded outside a browser (the
 * projection tests run it in Node), where `document` does not exist. Without a
 * page location the route degrades to its origin-root form.
 */
export function resolveApiRoute(relative) {
  if (typeof document !== 'undefined' && document.baseURI) {
    return new URL(relative, document.baseURI).pathname;
  }
  return `/${relative.replace(/^\.\.\//, '')}`;
}

/**
 * The route base this subject's projection lives at.
 *
 * In-cluster the routes are resolved against the page's own location so the
 * dashboard keeps working when a gateway serves it under a path prefix
 * (e.g. ``https://gw/aiperf/dashboard/``). A root-absolute ``/api/v1`` would
 * drop that prefix and hit the gateway itself. The page is served at
 * ``<prefix>/dashboard/``, so ``../api/v1/...`` climbs to the prefix root and
 * yields ``/api/v1/...`` at origin root. Local mode keeps its root-absolute
 * ``/api/live/...`` route: the page is served at the origin root there.
 */
export function liveViewBasePath(subject) {
  if (subject.kind === 'cluster') {
    const collection = subject.subject === 'sweep' ? 'sweeps' : 'jobs';
    return resolveApiRoute(
      `../api/v1/${collection}/${encodeURIComponent(subject.namespace)}/${encodeURIComponent(subject.name)}`,
    );
  }
  const collection = subject.subject === 'run' ? 'runs' : 'sweeps';
  return `/api/live/${collection}/${encodeURIComponent(subject.id)}`;
}

/** The projection WebSocket URL for `subject` on `location`. */
export function liveViewWsUrl(subject, location = window.location) {
  const suffix = subject.kind === 'cluster' && subject.epoch
    ? `/ws?epoch=${encodeURIComponent(subject.epoch)}`
    : '/ws';
  const url = new URL(`${liveViewBasePath(subject)}${suffix}`, location.href);
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
  return url.toString();
}

/**
 * Auxiliary, non-projection config surface for the run-scoped page.
 *
 * The projection carries observed run facts only: the benchmark's authored
 * configuration (models, endpoint, phases, declared SLOs) is not part of it,
 * and configuration stays on a separate REST surface with
 * its own freshness. This route is owned by the serving component and is
 * optional — a server that does not serve it degrades to "no config bar" and
 * "no declared SLOs", never to a fabricated one.
 */
export function liveViewConfigUrl(subject) {
  return `${liveViewBasePath(subject)}/config`;
}

/** The versioned snapshot route for `subject`. */
export function liveViewSnapshotUrl(subject) {
  const suffix = subject.kind === 'cluster' ? '/live-view' : '/snapshot';
  const epoch = subject.kind === 'cluster' && subject.epoch
    ? `?epoch=${encodeURIComponent(subject.epoch)}`
    : '';
  return `${liveViewBasePath(subject)}${suffix}${epoch}`;
}

/** Fetch the run-scoped config, or throw. Callers treat failure as "absent". */
export async function fetchConfig(subject, signal) {
  const resp = await fetch(liveViewConfigUrl(subject), {
    signal,
    headers: { accept: 'application/json' },
  });
  if (!resp.ok) throw new Error(`config → HTTP ${resp.status}`);
  return resp.json();
}
