// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Workbench deep-link state: run, trial, selected event and view survive
 * reloads and back/forward. Parameters live in the query string
 * (`?trial=<entityKey>&tab=<tab>&event=<rowId>`, or `?view=tasks|evidence|
 * compare` for the non-trial views); they never carry credentials or
 * absolute paths, only the store's opaque identity strings.
 *
 * Semantics per the live-follow contract: applying a deep link that names an
 * event pauses transcript following (a deep link wins over a saved follow),
 * and selection is otherwise stable until the user changes it. The shell owns
 * no routing today, so this module installs itself at import: it applies a
 * cold-load `trial` link, keeps the URL in sync (replace) with store
 * selection while the workbench is active, and re-applies on popstate.
 */

import { effect } from '@preact/signals';
import { selection, pauseTranscriptFollow } from '../../lib/store.js';
import { WORKBENCH_TABS, parseTrialKey } from './derive.js';

const VALID_TABS = new Set(WORKBENCH_TABS);

/** Parsed workbench params, or null when the URL names no trial. */
export function workbenchParamsFromUrl(search = window.location.search) {
  const params = new URLSearchParams(search);
  const trial = params.get('trial');
  if (!trial || !parseTrialKey(trial)) return null;
  const tab = params.get('tab');
  const event = params.get('event');
  return {
    trial,
    tab: tab && VALID_TABS.has(tab) ? tab : 'transcript',
    event: event || null,
  };
}

/** The non-trial views the URL restores: `?view=tasks|evidence|compare`;
 *  anything else (or absent) is the overview. */
const NON_TRIAL_VIEWS = new Set(['tasks', 'evidence', 'compare']);

function nonTrialViewFromUrl(search = window.location.search) {
  const view = new URLSearchParams(search).get('view');
  return view && NON_TRIAL_VIEWS.has(view) ? view : 'overview';
}

/** Apply URL params to the store selection (cold load and back/forward). A
 *  URL without a trial restores the URL's named non-trial view (tasks
 *  or overview): the trial view must not survive the navigation that
 *  removed its identity, and Back from a trial opened out of the Tasks
 *  tab returns to Tasks. */
export function applyWorkbenchParams(search) {
  const params = workbenchParamsFromUrl(search);
  if (!params) {
    const view = nonTrialViewFromUrl(search);
    if (selection.value.view === 'trial' || selection.value.view !== view) {
      selection.value = {
        ...selection.value,
        view,
        trialKey: null,
        eventId: null,
      };
    }
    return false;
  }
  selection.value = {
    ...selection.value,
    view: 'trial',
    trialKey: params.trial,
    eventId: params.event,
    tab: params.tab,
  };
  if (params.event) {
    // Deep-link navigation wins over saved follow (Inspect precedent):
    // landing on a specific event is reading, not following.
    pauseTranscriptFollow();
  }
  return true;
}

let writing = false;

function workbenchUrl() {
  const s = selection.value;
  const url = new URL(window.location.href);
  if (s.view !== 'trial' || !s.trialKey) {
    // Non-trial views carry no trial params; strip any stale ones. The
    // named views keep their identity in the URL so back/forward (and a
    // bookmark) restores them instead of falling back to the overview.
    url.searchParams.delete('trial');
    url.searchParams.delete('tab');
    url.searchParams.delete('event');
    if (NON_TRIAL_VIEWS.has(s.view)) url.searchParams.set('view', s.view);
    else url.searchParams.delete('view');
    return url;
  }
  url.searchParams.delete('view'); // the trial view supersedes it
  url.searchParams.set('trial', s.trialKey);
  if (s.tab && s.tab !== 'transcript') url.searchParams.set('tab', s.tab);
  else url.searchParams.delete('tab');
  if (s.eventId) url.searchParams.set('event', s.eventId);
  else url.searchParams.delete('event');
  return url;
}

function writeUrl(mode) {
  const url = workbenchUrl();
  if (url.href === window.location.href) return; // already in sync
  writing = true;
  try {
    window.history[`${mode}State`]({}, '', url);
  } finally {
    writing = false;
  }
}

/** Record an explicit user navigation (tab switch, event select, prev/next).
 *  The mirror effect defers to a microtask so an explicit push lands first
 *  and the same destination is never replace-then-pushed (which would pin
 *  Back in place). */
export function pushWorkbenchUrl() {
  writeUrl('push');
}

let installed = false;

/**
 * Install deep-linking. Idempotent. Applies cold-load params immediately so
 * a bookmarked trial link opens the workbench even though the shell itself
 * has no router, then mirrors selection → URL (replace) and URL → selection
 * (popstate).
 */
export function installDeepLinking() {
  if (installed || typeof window === 'undefined') return;
  installed = true;
  applyWorkbenchParams();
  window.addEventListener('popstate', () => applyWorkbenchParams());
  effect(() => {
    // Read the fields the URL mirrors so the effect tracks them.
    const s = selection.value;
    void s.trialKey;
    void s.eventId;
    void s.tab;
    void s.view;
    if (writing) return;
    // Defer past the current task: an explicit navigation's pushState runs
    // first, and the mirror then sees the URL already in sync and skips the
    // replace. Selection changes with no explicit navigation (lane clicks)
    // still mirror through.
    queueMicrotask(() => {
      if (!writing) writeUrl('replace');
    });
  });
}
