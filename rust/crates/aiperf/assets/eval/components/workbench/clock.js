// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Observer-clock anchor.
 *
 * Envelope and snapshot timestamps (`observed_at_ns`, `started_at_ns`,
 * `generated_at_ns`) come from the producer edge's clock; the browser's
 * `Date.now()` is a different clock and the two are never subtracted.
 * Instead the snapshot's `generated_at_ns` anchors the observer clock to the
 * browser's monotonic passage of time: `observerNow ≈ Date.now() - offset`
 * where `offset` is sampled once per snapshot install (a resync re-anchors).
 * Without a snapshot there is no anchor and the browser clock is used
 * directly (offline-fixture rendering only).
 */

import { effect, signal } from '@preact/signals';
import { snapshot } from '../../lib/store.js';

const anchorOffsetMs = signal(null);

let installed = false;

/** Install the anchor effect. Idempotent. */
export function installClockAnchor() {
  if (installed) return;
  installed = true;
  effect(() => {
    const snap = snapshot.value;
    if (snap && typeof snap.generated_at_ns === 'number') {
      anchorOffsetMs.value = Date.now() - snap.generated_at_ns / 1e6;
    }
  });
}

/** Current time on the observer clock, in ns. Never throws. */
export function observerNowNs() {
  const offset = anchorOffsetMs.value;
  const nowMs = Date.now();
  const anchoredMs = offset === null ? nowMs : nowMs - offset;
  return Math.trunc(anchoredMs * 1e6);
}
