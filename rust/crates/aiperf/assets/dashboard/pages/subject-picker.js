// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Bare-`/dashboard/` landing page: a subject picker.
 *
 * The dashboard is a projection client for exactly one subject, named by the
 * page's `?ns=&name=[&subject=sweep]` query (or a `/runs|/sweeps/<id>` path).
 * A bare `/dashboard/` names none, and the client deliberately refuses to
 * guess one rather than subscribing to whatever the controller observes first.
 *
 * Rather than dead-ending that refusal in an error state, this page lists the
 * subjects the results API already exposes and links to each one's page. It
 * reuses the existing read-only REST routes (`/api/v1/jobs`, `/api/v1/sweeps`)
 * — it invents no data plane, opens no WebSocket, and subscribes to nothing.
 *
 * When neither route can be read (for example the dashboard sidecar is reached
 * directly instead of through the results server, which owns the API), the
 * page explains the two ways to reach a subject instead of showing a broken
 * list.
 */

import { html } from 'htm/preact';
import { useEffect, useState } from 'preact/hooks';

import { resolveApiRoute } from '../lib/api.js';

/** The page URL for one listed subject, in the query form `subjectFromLocation` reads. */
export function subjectHref(entry, kind) {
  const namespace = encodeURIComponent(entry?.namespace ?? '');
  const name = encodeURIComponent(entry?.name ?? entry?.job_id ?? '');
  const sweep = kind === 'sweep' ? '&subject=sweep' : '';
  return `?ns=${namespace}&name=${name}${sweep}`;
}

/** Read one collection route, or throw. The caller treats failure as "absent". */
async function loadCollection(url, signal) {
  const resp = await fetch(url, { signal, headers: { accept: 'application/json' } });
  if (!resp.ok) throw new Error(`${url} → HTTP ${resp.status}`);
  return resp.json();
}

function SubjectList({ title, kind, entries }) {
  if (!entries.length) return null;
  return html`
    <div class="card" style="margin-bottom: var(--space-4)">
      <div class="card-title">${title}</div>
      <ul style="list-style: none; display: flex; flex-direction: column; gap: var(--space-2)">
        ${entries.map((entry) => html`
          <li key=${`${entry?.namespace}/${entry?.name ?? entry?.job_id}`}>
            <a href=${subjectHref(entry, kind)}>
              ${entry?.namespace}/${entry?.name ?? entry?.job_id}
            </a>
            ${entry?.phase
              ? html`<span style="color: var(--muted); font-size: var(--font-xs); margin-left: var(--space-2)">${entry.phase}</span>`
              : null}
          </li>
        `)}
      </ul>
    </div>
  `;
}

export function SubjectPicker() {
  const [state, setState] = useState({
    status: 'loading',
    jobs: [],
    sweeps: [],
    degraded: false,
  });

  useEffect(() => {
    const ac = new AbortController();
    Promise.allSettled([
      // Resolved against the page URL so a gateway's serving prefix survives;
      // a root-absolute `/api/v1/...` would drop it and hit the gateway.
      loadCollection(resolveApiRoute('../api/v1/jobs'), ac.signal),
      loadCollection(resolveApiRoute('../api/v1/sweeps'), ac.signal),
    ]).then(([jobs, sweeps]) => {
      if (ac.signal.aborted) return;
      setState({
        status: 'ready',
        jobs: jobs.status === 'fulfilled' ? jobs.value?.jobs ?? [] : [],
        sweeps: sweeps.status === 'fulfilled' ? sweeps.value?.sweeps ?? [] : [],
        // Either collection failing means the list below is incomplete, and
        // saying "nothing is available" would then be a lie.
        degraded: jobs.status === 'rejected' || sweeps.status === 'rejected',
      });
    });
    return () => ac.abort();
  }, []);

  const { status, jobs, sweeps, degraded } = state;
  const empty = !jobs.length && !sweeps.length;

  return html`
    <div class="card">
      <div class="card-title">Select a run or sweep</div>
      ${status === 'loading'
        ? html`<div style="color: var(--muted)">Loading runs and sweeps…</div>`
        : html`
            <${SubjectList} title="Runs" kind="run" entries=${jobs} />
            <${SubjectList} title="Sweeps" kind="sweep" entries=${sweeps} />
            ${empty
              ? html`
                  <div style="color: var(--muted); line-height: 1.6">
                    ${degraded
                      ? html`
                          <p>The results API could not be read from this page, so no subjects can be listed.</p>
                          <p style="margin-top: var(--space-2)">
                            Open a run or sweep directly with
                            <code>?ns=&lt;namespace&gt;&amp;name=&lt;name&gt;</code>
                            (add <code>&amp;subject=sweep</code> for a sweep), or reach the
                            dashboard through the results server, which serves this page and the
                            API on one origin.
                          </p>
                        `
                      : html`<p>No runs or sweeps are available yet.</p>`}
                  </div>
                `
              : degraded
              ? html`
                  <div style="color: var(--muted); font-size: var(--font-xs)">
                    Some subjects could not be listed: the results API is not fully reachable
                    from this page.
                  </div>
                `
              : null}
          `}
    </div>
  `;
}
