// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Connection status bar (green dot = projection live, amber = connecting,
 * red = down). Shows phase count and record count at a glance, and flags a
 * projection that is known to be missing facts.
 */

import { html } from 'htm/preact';
import { connection, coverageIsPartial, isPhaseActive, phases, records } from '../lib/state.js';
import { fmtInt } from '../lib/format.js';

export function StatusBar() {
  const conn = connection.value;
  const phaseRows = Object.values(phases.value);
  const rec = records.value;
  const partial = coverageIsPartial();

  const phaseCount = phaseRows.length;
  const activePhase = phaseRows.find(isPhaseActive);
  const statusText = conn === 'connected'
    ? 'Connected'
    : conn === 'connecting'
      ? 'Connecting...'
      : conn === 'error'
        ? 'Error'
        : 'Disconnected';

  return html`
    <div class="status-bar" role="status">
      <div class="status-item">
        <span class=${'status-dot ' + conn}></span>
        <span>${statusText}</span>
      </div>
      <span class="status-sep">|</span>
      <div class="status-item">
        <span>Phases</span>
        <span class="status-val">${phaseCount}</span>
      </div>
      ${activePhase && html`
        <span class="status-sep">|</span>
        <div class="status-item">
          <span>Active</span>
          <span class="status-val">${activePhase.name}</span>
        </div>
      `}
      <span class="status-sep">|</span>
      <div class="status-item">
        <span>Records</span>
        <span class="status-val">${fmtInt(rec.success_records + rec.error_records)}</span>
      </div>
      ${rec.complete && html`
        <span class="status-sep">|</span>
        <span class="text-accent">complete</span>
      `}
      ${partial && html`
        <span class="status-sep">|</span>
        <span class="text-dim" title="The projection reported missing or truncated facts; this view is not complete.">partial</span>
      `}
    </div>
  `;
}
