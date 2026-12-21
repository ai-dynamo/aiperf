// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Serving-base resolution for the eval observatory.
 *
 * The page is served at `<prefix>/eval/<run_id>/`, where `<prefix>` is empty
 * at the origin root and e.g. `/aiperf` behind a gateway that strips the
 * prefix before proxying. Every API, navigation and WebSocket route must be
 * resolved against the page's own location so the prefix survives: a
 * root-absolute `/api/v1/...` escapes it and hits the gateway itself.
 * `../../` climbs from the run page to the serving root, the eval analogue of
 * the dashboard's `../` from `<prefix>/dashboard/`.
 *
 * Defaults are read lazily: this module is also loaded outside a browser (the
 * Node URL tests), where `document` does not exist. Without a page location
 * the route degrades to its origin-root form.
 */
export function resolveEvalRoute(relative) {
  if (typeof document !== 'undefined' && document.baseURI) {
    return new URL(relative, document.baseURI).pathname;
  }
  return `/${relative.replace(/^(?:\.\.\/)+/, '')}`;
}

/**
 * The run reference the page was opened on: the final segment of the serving
 * base, `<prefix>/eval/<run_id>/`. The id is read from the END of the path,
 * not from the first `/eval/` segment: a gateway prefix that itself contains
 * `eval` (`/eval/eval/<id>/`, `/team/eval/obs/eval/<id>/`) would otherwise be
 * mistaken for the run. Returns null when the path is not a run page.
 */
export function evalRunRefFromLocation(
  pathname = typeof window !== 'undefined' ? window.location.pathname : '',
) {
  const segments = pathname.split('/').filter(Boolean);
  if (segments.length < 2 || segments[segments.length - 2] !== 'eval') {
    return null;
  }
  return decodeURIComponent(segments[segments.length - 1]);
}

/** The read-API base for one run: `<prefix>/api/v1/eval-observe/runs/<id>`. */
export function evalApiBase(runId) {
  return resolveEvalRoute(
    `../../api/v1/eval-observe/runs/${encodeURIComponent(runId)}`,
  );
}

/** The session-mint route: `<prefix>/api/v1/evals/session`. */
export function evalSessionRoute() {
  return resolveEvalRoute('../../api/v1/evals/session');
}

/** The canonical run page: `<prefix>/eval/<runRef>/`. */
export function evalPageRoute(runRef) {
  return resolveEvalRoute(`../../eval/${encodeURIComponent(runRef)}/`);
}

/**
 * The projection WebSocket URL for an API base and page location. A resolved
 * (possibly prefixed) `apiBase` is a path, so `new URL` keeps the page's
 * origin and prefix; the scheme follows the page's own.
 */
export function evalWsUrl(apiBase, locationHref) {
  const url = new URL(`${apiBase}/ws`, locationHref);
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
  return url;
}
