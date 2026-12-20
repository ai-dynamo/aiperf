// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Hero strip — the focal point of the live dashboard.
 *
 * Answers three questions at a glance:
 *   1. Is my run healthy right now?  (SLO-compliance traffic light)
 *   2. How much longer?               (elapsed + ETA)
 *   3. What's it doing?               (active-phase big progress bar)
 *
 * Everything shown here is read from the installed projection. Elapsed is the
 * difference between the run's observed start and the reducer's host clock
 * sample; ETA is the producer's own `requests_eta_sec`. The browser derives no
 * rate from receipt time.
 */

import { html } from 'htm/preact';
import {
  config,
  connection,
  elapsedSeconds,
  isPhaseActive,
  metrics,
  phases,
  records,
  run,
} from '../lib/state.js';
import { fmtInt, fmtDuration, fmtPercent } from '../lib/format.js';
import { secondsBetween } from '../lib/timeseries.js';

function finiteNumber(value) {
  return typeof value === 'number' && isFinite(value) ? value : null;
}

function firstFiniteMetricStat(metric, stats) {
  for (const stat of stats) {
    const value = finiteNumber(metric?.[stat]);
    if (value != null) return value;
  }
  return null;
}

/** Classify overall run health.
 *
 *  Three signals, ranked:
 *   1. SLO p99 violation (value > user threshold)   → 'error' + 'slo'
 *   2. Goodput < 100% (some requests missed SLO)    → bump to warn + 'goodput'
 *   3. Any request errors                            → bump to warn + 'errors'
 *
 *  Errors alone do not trip 'error' state — they're a different reliability
 *  dimension from the latency SLO. Only an actual SLO p99 miss is 'error'.
 *  Labels are driven by which category fired so the headline matches the
 *  reason text underneath.
 *
 *  `byT` is the projection's metric map (keyed by catalog tag). The projection
 *  reports observed statistics only — `avg`/`p99`/…, never a synthesized
 *  instantaneous `current` — so the probes read what was actually observed.
 */
function classifyHealth(cfg, byT, recs) {
  const slos = cfg?.slos ?? null;

  if (Object.keys(byT).length === 0 && recs.success_records === 0 && recs.error_records === 0) {
    return { status: 'idle', category: null, reasons: [] };
  }

  let status = 'ok';
  let category = null;
  const reasons = [];

  // SLO p99 violations — the strongest signal.
  if (slos) {
    for (const [key, thr] of Object.entries(slos)) {
      const metric = byT[key];
      if (!metric) continue;
      const probe = firstFiniteMetricStat(metric, ['p99', 'avg']);
      if (probe != null && probe > thr) {
        status = 'error';
        category = 'slo';
        reasons.push(`${key} p99 ${probe.toFixed(0)} > ${thr}`);
      }
    }
  }

  // Goodput violations → warn (unless already error).
  const goodCount = firstFiniteMetricStat(byT['good_request_count'], ['avg']);
  const reqCount = firstFiniteMetricStat(byT['request_count'], ['avg']);
  if (goodCount != null && reqCount != null && goodCount < reqCount) {
    const failed = Math.round(reqCount - goodCount);
    if (status !== 'error') { status = 'warn'; category = category ?? 'goodput'; }
    reasons.push(`${fmtInt(failed)} requests missed SLO`);
  }

  // Request errors → warn (unless already error).
  const errorCount = firstFiniteMetricStat(byT['error_request_count'], ['avg'])
    ?? recs.error_records ?? 0;
  if (errorCount > 0) {
    if (status !== 'error') { status = 'warn'; category = category ?? 'errors'; }
    // Errors reason after goodput so the SLO-centric reason comes first.
    reasons.push(`${fmtInt(errorCount)} request errors`);
  }

  return { status, category, reasons };
}

/** Big active-phase bar. If multiple phases are running simultaneously (rare)
 *  we pick the one with the most completed requests as the focal point. */
function pickActivePhase(phaseMap) {
  const running = Object.values(phaseMap).filter(isPhaseActive);
  if (running.length === 0) return null;
  running.sort((a, b) => {
    const ac = a?.stats?.requests_completed ?? 0;
    const bc = b?.stats?.requests_completed ?? 0;
    return bc - ac;
  });
  return running[0];
}

/** Progress fraction for the active phase: a ratio of two observed counters,
 *  or elapsed/expected_duration for a duration-controlled phase. */
function activePct(row) {
  const stats = row?.stats ?? {};
  const total = stats.total_expected_requests ?? null;
  const completed = stats.final_requests_completed ?? stats.requests_completed ?? 0;
  if (total && total > 0) return Math.min(100, (completed / total) * 100);

  const expectedDur = stats.expected_duration_sec ?? null;
  const elapsed = secondsBetween(stats.start_ns, run.value?.host_clock_ns);
  if (expectedDur && expectedDur > 0 && elapsed != null) {
    return Math.min(100, (elapsed / expectedDur) * 100);
  }
  return null;
}

export function HeroStrip() {
  // Touch signals so Preact re-renders when they change.
  const conn = connection.value;
  const cfg = config.value;
  const phaseMap = phases.value;
  const byT = metrics.value;
  const recs = records.value;

  // Show nothing before the projection has installed anything.
  if (conn !== 'connected' && Object.keys(byT).length === 0 && Object.keys(phaseMap).length === 0) {
    return null;
  }

  const health = classifyHealth(cfg, byT, recs);
  const active = pickActivePhase(phaseMap);
  const pct = active ? activePct(active) : null;
  // Producer-observed ETA; absent stays absent.
  const eta = active ? (active.stats?.requests_eta_sec ?? null) : null;
  const elapsed = elapsedSeconds();

  // Primary health label — driven by the category that actually fired so
  // the headline matches the reasons list underneath instead of saying
  // "SLO violated" when what actually happened is request errors.
  const healthLabel = (() => {
    if (health.status === 'idle') return 'Waiting for data';
    if (health.status === 'ok')   return 'On target';
    switch (health.category) {
      case 'slo':     return 'SLO violated';
      case 'goodput': return 'SLO slipping';
      case 'errors':  return 'Errors reported';
      default:        return 'Attention needed';
    }
  })();

  return html`
    <div class=${'hero hero--' + health.status}>
      <div class="hero-health">
        <div class=${'hero-health-dot hero-health-dot--' + health.status}></div>
        <div class="hero-health-text">
          <div class="hero-health-label">${healthLabel}</div>
          <div class="hero-health-reasons">
            ${health.reasons.length > 0
              ? health.reasons.slice(0, 2).join(' · ')
              : (health.status === 'ok' ? 'all declared SLOs passing' : 'no judgment — no SLOs declared')}
          </div>
        </div>
      </div>

      <div class="hero-clock">
        <div class="hero-clock-line">
          <span class="hero-clock-label">elapsed</span>
          <span class="hero-clock-val">${elapsed != null ? fmtDuration(elapsed) : '--'}</span>
        </div>
        <div class="hero-clock-line">
          <span class="hero-clock-label">eta</span>
          <span class=${'hero-clock-val' + (eta != null ? '' : ' hero-clock-val--dim')}>
            ${eta != null ? fmtDuration(eta) : '—'}
          </span>
        </div>
      </div>

      <div class="hero-phase">
        ${active
          ? html`
            <div class="hero-phase-head">
              <span class="hero-phase-name">${active.name}</span>
              <span class="hero-phase-pct">${pct != null ? fmtPercent(pct, 1) : '—'}</span>
            </div>
            <div class="hero-phase-track">
              <div class="hero-phase-fill" style=${'width: ' + (pct ?? 0) + '%'}></div>
            </div>
            <div class="hero-phase-sub">
              ${fmtInt(active.stats?.requests_completed ?? 0)}
              ${active.stats?.total_expected_requests ? ' / ' + fmtInt(active.stats.total_expected_requests) : ''}
              completed
            </div>
          `
          : recs.complete
          ? html`
            <div class="hero-phase-head">
              <span class="hero-phase-name">benchmark complete</span>
              <span class="hero-phase-pct">${fmtPercent(100)}</span>
            </div>
            <div class="hero-phase-track"><div class="hero-phase-fill hero-phase-fill--done" style="width: 100%"></div></div>
            <div class="hero-phase-sub">${fmtInt(recs.success_records + recs.error_records)} records processed</div>
          `
          : html`
            <div class="hero-phase-head">
              <span class="hero-phase-name hero-phase-name--idle">no active phase</span>
            </div>
            <div class="hero-phase-track"></div>
            <div class="hero-phase-sub">waiting for first phase to start</div>
          `}
      </div>
    </div>
  `;
}
