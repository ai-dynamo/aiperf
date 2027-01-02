// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Server-side metrics panel.
 *
 * The live-view projection carries no server-metrics section: protocol-v2 has
 * no corresponding event, and server metrics stay on a
 * separate REST/archive surface with its own freshness. This page therefore
 * reports the capability as unavailable instead of rendering an empty table
 * that would read as "the server reported nothing".
 *
 * A read-only viewer shows what the run actually publishes; it never enables
 * server-metrics collection or infers it from another metric.
 */

import { html } from 'htm/preact';

export function ServerMetrics() {
  return html`
    <div class="card server-metrics-card">
      <div class="card-title">Server Metrics</div>
      <div class="empty">
        Not published for this run. Server-side metrics are not part of the live
        view projection; use the results surface for this run if it collected them.
      </div>
    </div>
  `;
}
