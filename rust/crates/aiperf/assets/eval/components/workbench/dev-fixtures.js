// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Development-only fixture loader (opt-in).
 *
 * Loaded dynamically by the workbench only when the page URL carries
 * `?dev=fixtures`. It reads the checked-in sample snapshot and event stream
 * from this same static asset directory (same-origin, no external network)
 * and feeds them through the store's own applySnapshot/applyEnvelope path —
 * the identical code path a live client uses — then marks the connection as
 * an offline artifact and selects the fixture's first live trial.
 *
 * The production render path never imports this module and never fetches;
 * components read the signals store only.
 */

import { applyEnvelope, applySnapshot, connection, selection } from '../../lib/store.js';
import { fixtureState } from '../overview.js';
import { trialEntityKey } from './derive.js';

/** Load the bundled sample fixtures into the store. */
export async function loadSampleFixtures() {
  const snapshotUrl = new URL('../../fixtures/sample-snapshot.json', import.meta.url);
  const eventsUrl = new URL('../../fixtures/sample-events.jsonl', import.meta.url);
  const [snapshotResp, eventsResp] = await Promise.all([
    fetch(snapshotUrl, { headers: { accept: 'application/json' } }),
    fetch(eventsUrl, { headers: { accept: 'application/jsonl, text/plain' } }),
  ]);
  if (!snapshotResp.ok) throw new Error(`fixture snapshot → HTTP ${snapshotResp.status}`);
  if (!eventsResp.ok) throw new Error(`fixture events → HTTP ${eventsResp.status}`);
  const snap = await snapshotResp.json();
  const text = await eventsResp.text();

  applySnapshot(snap);
  let applied = 0;
  for (const line of text.split('\n')) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    applyEnvelope(JSON.parse(trimmed));
    applied += 1;
  }
  connection.value = 'offline_artifact';
  // The shell renders its fixture disclosure banner off this signal — the
  // ?dev=fixtures path is sample data and says so for the whole session.
  fixtureState.value = 'loaded';

  if (!selection.value.trialKey) {
    const first = snap.live_trials?.[0]?.trial ?? null;
    if (first) {
      selection.value = {
        ...selection.value,
        view: 'trial',
        trialKey: trialEntityKey(first),
      };
    }
  }
  return { snapshot: snap, eventsApplied: applied };
}
