// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Eval observatory shell: persistent run identity, connection label with
 * freshness, and the view tabs. Overview, Tasks, the trial workbench, and
 * the run-level Evidence/Compare surfaces mount as components; Performance
 * stays disabled with its typed reason — a capability gap is labelled, never
 * faked.
 *
 * The connection label derives freshness from the client's heartbeat
 * accounting, driven by a 1s timer: a socket that stops receiving frames
 * without closing shows "Live · quiet Ns" and then a stale marking — never
 * "Live" forever.
 */

import { render } from 'preact';
import { html } from 'htm/preact';
import { signal } from '@preact/signals';
import {
  connection,
  runSummary,
  selection,
  snapshot,
  trialPageLoader,
  trialPageResyncHandler,
} from './lib/store.js';
import { HEARTBEAT_EXPECT_MS, ObserveClient, runRefFromLocation } from './lib/client.js';
import { evalApiBase } from './lib/base.js';
import { CompareView, EvidenceView, fixtureState, Overview } from './components/overview.js';
import { Workbench } from './components/workbench.js';

/** The live client, when the page is bound to a run; freshness reads go
 *  through it. */
let client = null;
/** Milliseconds since the last frame of ANY kind; a 1s timer drives the
 *  freshness label so it degrades without waiting for a frame. Any-frame
 *  age (not heartbeat-only age) is the basis: a socket whose heartbeat
 *  never arrives still goes quiet and then stale. */
const heartbeatQuietMs = signal(null);

setInterval(() => {
  heartbeatQuietMs.value = client && !client.stopped ? client.lastObservationAgeMs() : null;
}, 1000);

function connectionLabel(state) {
  switch (state) {
    case 'connecting':
      return 'Connecting';
    case 'catching_up':
      return 'Catching up';
    case 'live': {
      const quietMs = heartbeatQuietMs.value;
      if (quietMs === null) return 'Live';
      const quietS = Math.floor(quietMs / 1000);
      if (client?.isHeartbeatStale()) {
        return `Live · quiet ${quietS}s — stale (no heartbeat)`;
      }
      if (quietMs > HEARTBEAT_EXPECT_MS) return `Live · quiet ${quietS}s`;
      return 'Live';
    }
    case 'reconnecting':
      return 'Reconnecting';
    case 'disconnected':
      return 'Disconnected';
    case 'offline_artifact':
      return 'Offline artifact';
    default:
      return state;
  }
}

/** The persisted theme choice, or null. Storage can be denied outright —
 *  touching `localStorage` at all (even the typeof probe) throws
 *  SecurityError — so the whole read is guarded exactly like the toggle's
 *  write path; a denied store falls through to the OS preference and never
 *  aborts the module (and with it boot()). Only the two real themes are
 *  accepted; anything else stored is ignored. */
function persistedTheme() {
  try {
    const stored =
      typeof localStorage !== 'undefined' ? localStorage.getItem('eval-theme') : null;
    return stored === 'dark' || stored === 'light' ? stored : null;
  } catch {
    return null;
  }
}

/** Theme: dark-first — an explicit OS light preference is honored, but the
 *  no-preference default is dark (the product family's primary surface). The
 *  toggle overrides either explicitly and the choice persists per origin. */
const theme = signal(
  persistedTheme() ??
    (typeof matchMedia !== 'undefined' && matchMedia('(prefers-color-scheme: light)').matches
      ? 'light'
      : 'dark'),
);
function applyTheme() {
  document.documentElement.dataset.theme = theme.value;
}

function Shell() {
  const snap = snapshot.value;
  const state = connection.value;
  const view = selection.value.view;
  const run = snap?.run;
  const summary = runSummary.value;
  const stale =
    state === 'live' && client && !client.stopped && client.isHeartbeatStale();
  applyTheme();
  return html`
    <header class="shell-header">
      <div class="shell-top">
        <span class="brand" aria-hidden="true">
          <svg class="brand-mark" viewBox="0 0 24 24" fill="none">
            <path d="M3 7h8M3 12h14M3 17h18" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" />
            <circle cx="16" cy="7" r="2" fill="currentColor" />
          </svg>
          AIPerf <span class="brand-sub">Eval observatory</span>
        </span>
        <span class="shell-sep" aria-hidden="true"></span>
        <span class="run-title mono" title=${run ? run.run_id : 'Eval run'}>${run ? run.run_id : 'Eval run'}</span>
        ${snap
          ? html`
              <span class="run-meta">
                ${(summary?.execution ?? snap.execution).status} · admission ${(summary?.admission ?? snap.admission).status} · results ${summary?.seal ?? snap.seal}
              </span>
            `
          : null}
        <span class="shell-spacer"></span>
        <span class=${`connection-pill state-${state}${stale ? ' tone-warn' : ''}`} role="status">
          ${connectionLabel(state)}
        </span>
        <button
          class="theme-toggle"
          aria-pressed=${theme.value === 'dark'}
          title="Toggle light/dark theme"
          onClick=${() => {
            theme.value = theme.value === 'dark' ? 'light' : 'dark';
            try {
              localStorage.setItem('eval-theme', theme.value);
            } catch {
              /* private mode: the in-memory choice still applies */
            }
          }}
        >
          ${theme.value === 'dark' ? 'Dark' : 'Light'}
        </button>
      </div>
    </header>
    ${fixtureState.value === 'loaded'
      ? html`<p class="fixture-banner" role="note">Viewing the bundled sample fixture — not a live run.</p>`
      : null}
    <nav class="tab-bar" role="tablist">
      <button role="tab" aria-selected=${view === 'overview'}
        onClick=${() => { selection.value = { ...selection.value, view: 'overview' }; }}>
        Overview
      </button>
      <button role="tab" aria-selected=${view === 'tasks'}
        onClick=${() => { selection.value = { ...selection.value, view: 'tasks' }; }}>
        Tasks
      </button>
      <button role="tab" disabled title="Not available in this view">
        Performance
      </button>
      <button role="tab" aria-selected=${view === 'evidence'}
        onClick=${() => { selection.value = { ...selection.value, view: 'evidence' }; }}>
        Evidence
      </button>
      <button role="tab" aria-selected=${view === 'compare'}
        onClick=${() => { selection.value = { ...selection.value, view: 'compare' }; }}>
        Compare
      </button>
    </nav>
    <main>
      ${view === 'trial' && selection.value.trialKey
        ? html`<${Workbench} trialKey=${selection.value.trialKey} />`
        : view === 'evidence'
          ? html`<${EvidenceView} />`
          : view === 'compare'
            ? html`<${CompareView} />`
            : html`<${Overview} showTasks=${view === 'tasks'} />`}
    </main>
    <div class="sr-only" aria-live="polite" id="live-status"></div>
  `;
}

function boot() {
  render(html`<${Shell} />`, document.getElementById('app'));

  const runRef = runRefFromLocation();
  if (!runRef) {
    connection.value = 'disconnected';
    return;
  }
  client = new ObserveClient({
    apiBase: evalApiBase(runRef),
    onSnapshot: (snap) => {
      import('./lib/store.js').then((store) => store.applySnapshot(snap));
    },
    onEvents: (envelopes) => {
      import('./lib/store.js').then((store) => {
        for (const envelope of envelopes) store.applyEnvelope(envelope);
      });
    },
    onGaps: (notices) => {
      import('./lib/store.js').then((store) => store.applyGapNotices(notices));
    },
    onState: (state) => {
      connection.value = state;
    },
  });
  trialPageLoader.value = (cursor) => client.fetchTrialPage(cursor);
  // A typed paging failure (resync_required / cursor_invalid) means the
  // page cursors' snapshot is gone server-side: recover through the client's
  // normal resync — snapshot refetch, paging re-anchor, socket re-subscribe.
  trialPageResyncHandler.value = (reason) => client.resync(reason);
  client.start();
  window.evalObserveClient = client; // console/debug handle; no secrets.
}

boot();
