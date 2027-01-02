// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Verbatim port of `crates/kube/operator/ui/assets/operator-ui/components/kpi-card-tone.js`.
 *
 * Tone-driven color helpers for KPI tiles. Lives in its own module (no
 * htm/preact import) so the mapping can be unit-tested under plain Node
 * without a preact runtime.
 */

/**
 * Map a tile `tone` to sparkline stroke/fill so the live trend tracks the
 * same color signal the value number already carries.
 *
 * @param {('accent'|'warn'|'bad'|'ok'|'neutral'|null|undefined|string)} tone
 * @returns {{ stroke: string, fill: string }}
 */
// Mirrors the `.metric-val--<tone>` rules in style.css exactly, which is
// what "tracks the same color signal the value number already carries" means.
// A fallback must never assert a direction: unknown tones fall to the neutral
// sub colour, because a fallback should make no claim.
const _SPARK_BY_TONE = {
  ok: { stroke: 'var(--green)', fill: 'var(--green-dim)' },
  warn: { stroke: 'var(--amber)', fill: 'rgba(255,193,7,0.15)' },
  gold: { stroke: 'var(--amber)', fill: 'rgba(255,193,7,0.15)' },
  bad: { stroke: 'var(--red)', fill: 'rgba(239,83,80,0.15)' },
  accent: { stroke: 'var(--accent)', fill: 'var(--accent-dim)' },
  live: { stroke: 'var(--accent)', fill: 'var(--accent-dim)' },
};

const _SPARK_NEUTRAL = { stroke: 'var(--sub)', fill: 'rgba(167,167,167,0.10)' };

export function sparkColors(tone) {
  return _SPARK_BY_TONE[tone] ?? _SPARK_NEUTRAL;
}
