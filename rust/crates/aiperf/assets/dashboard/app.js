// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * AIPerf Dashboard entrypoint.
 *
 * Preact + htm + @preact/signals, same stack as crates/kube/operator/ui/assets/operator-ui.
 * Single-page (no router): the dashboard is one live view of the run or sweep
 * named by the page path.
 *
 * The page is a projection client. It opens one `aiperf.live.view.v1`
 * WebSocket and renders whatever the server-side reducer installed; it does
 * not fetch unscoped root routes (`/api/config`, `/api/progress`,
 * `/api/server-metrics`) and does not reduce protocol-v2 events itself.
 *
 * A sweep subject renders the sweep page, which is the operator's sweep view
 * driven by the same projection; a run subject renders the run dashboard.
 * Both share this one connection and the one subject the path names.
 */

import { html, render } from 'htm/preact';
import { useEffect } from 'preact/hooks';

import {
  config,
  connection,
  gpus,
  log,
  metrics,
} from './lib/state.js';
import { fetchConfig, subjectFromLocation } from './lib/api.js';
import { connectWebSocket, teardownWebSocket } from './lib/ws.js';

import { ConfigBar } from './components/config-bar.js';
import { StatusBar } from './components/status-bar.js';
import { HeroStrip } from './components/hero-strip.js';
import { PhaseCards } from './components/phase-cards.js';
import { RealtimeMetricsCard } from './components/realtime-metrics.js';
import { ThroughputLatencyChart } from './components/throughput-latency-chart.js';
import { GpuTelemetryCard } from './components/gpu-telemetry.js';
import { WorkerTable } from './components/worker-table.js';
import { LogPane } from './components/log-pane.js';
import { ServerMetrics } from './components/server-metrics.js';
import {
  FullMetricsTable,
  rowsFromGpus,
  rowsFromMetrics,
} from './components/full-metrics-table.js';
import { SweepDetail } from './pages/sweep-detail.js';
import { SubjectPicker } from './pages/subject-picker.js';

function Dashboard() {
  useEffect(() => {
    const ac = new AbortController();
    const subject = subjectFromLocation();

    // A page that names no subject is a bare `/dashboard/`: it renders the
    // picker and opens no connection, because there is nothing to observe and
    // guessing would subscribe to the wrong run.
    if (subject) {
      // Authored configuration is not part of the projection. It is fetched
      // once, best-effort, from its own surface: absence degrades to "no config
      // bar" and "no declared SLOs" rather than blocking the live view.
      fetchConfig(subject, ac.signal)
        .then((data) => { if (data) config.value = data; })
        .catch((error) => {
          if (error?.name === 'AbortError') return;
          log({ severity: 'info', category: 'config', message: `config unavailable: ${error.message}` });
        });

      connectWebSocket({ subject });
    }

    const onBeforeUnload = () => teardownWebSocket();
    window.addEventListener('beforeunload', onBeforeUnload);

    return () => {
      window.removeEventListener('beforeunload', onBeforeUnload);
      ac.abort();
      teardownWebSocket();
    };
  }, []);

  // Force re-render on every signal change via .value reads:
  connection.value;
  config.value;

  const subject = subjectFromLocation();
  const isSweep = subject?.subject === 'sweep';

  return html`
    <div class="app">
      <div class="topbar">
        <div class="logo">
          <span class="logo-badge">AI</span>
          <span>AIPerf Dashboard</span>
        </div>
        <div style="font-size: 11px; color: var(--dim); font-family: var(--font-mono)">
          v2
        </div>
      </div>
      <div class="content">
        ${!subject
          ? html`<${SubjectPicker} />`
          : isSweep
          ? html`<${SweepDetail} />`
          : html`
              <${StatusBar} />
              <${HeroStrip} />
              <${ConfigBar} />
              <${RealtimeMetricsCard} />
              <${ThroughputLatencyChart} />
              <${FullMetricsTable} title="Full Benchmark Metrics" rows=${rowsFromMetrics(metrics.value)} />
              <${PhaseCards} />
              <${GpuTelemetryCard} />
              <${FullMetricsTable} title="Full GPU Telemetry Metrics" rows=${rowsFromGpus(gpus.value)} />
              <${WorkerTable} />
              <${ServerMetrics} />
              <${LogPane} />
            `}
      </div>
    </div>
  `;
}

render(html`<${Dashboard} />`, document.getElementById('app'));
