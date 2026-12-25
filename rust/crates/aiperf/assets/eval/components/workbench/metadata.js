// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Artifacts and Metadata tabs.
 *
 * Artifacts: evidence references name their artifact by identity (a
 * run-relative record path, a digest, a persisted-patch fact) and render as
 * inert text — artifact names never become filesystem paths or URLs. Full
 * content is the permissioned evidence route's paged reads: a reference row
 * gains the paged reader (explicit expansion, bounded windows, text-only
 * rendering) when the serving side has published the target's opaque
 * `ev1.` reference, and says why not otherwise — a minted reference is a
 * server-side capability, never constructed client-side.
 *
 * Metadata: observation epoch, journal positions, budget policy, event
 * window and freshness. Producer observation freshness and transport
 * heartbeat freshness are shown independently — a healthy socket does not
 * prove a task is alive.
 */

import { html } from 'htm/preact';
import { capabilities, evidenceRefFor, snapshot } from '../../lib/store.js';
import { trialLog } from './observation-log.js';
import { formatClockNs, formatDurationNs, journalLatestRow, summarizeValue } from './derive.js';
import { EvidencePane, parseVerifyGeneration } from './verification.js';

/** Collect the artifact references a trial's payloads mention, each with
 *  the evidence target it maps to (for the published-reference lookup).
 *  Phase-end capture artifacts (an external agent's captured model
 *  evidence) are mentioned by no payload: they list exactly when the
 *  serving side has published the target's reference, labelled as
 *  phase-end capture — validated evidence finalized after the agent
 *  phase, never live telemetry. */
function artifactReferences(logRows, trialKey) {
  const refs = [];
  for (const row of logRows) {
    const payload = row.payload ?? {};
    if (row.kind === 'trial_finished') {
      if (typeof payload.record === 'string') {
        const generation = parseVerifyGeneration(payload.record);
        refs.push({
          id: `${row.id}:record`,
          label: 'Execution record (verification.json)',
          ref: payload.record,
          target: generation === null ? null : { group: 'verification', generation },
        });
      }
      if (typeof payload.trajectory_sha256 === 'string') {
        refs.push({
          id: `${row.id}:trajectory`,
          label: 'Trajectory (digest-identified)',
          ref: `sha256:${payload.trajectory_sha256}`,
          target: 'trajectory',
        });
      }
      if (payload.frozen_patch === true) {
        refs.push({
          id: `${row.id}:patch`,
          label: 'Frozen patch',
          ref: 'frozen patch (persisted by the harness)',
          target: 'patch',
        });
      }
    }
    if (row.kind === 'agent_stage_sealed' && typeof payload.trajectory_sha256 === 'string') {
      refs.push({
        id: `${row.id}:sealed-trajectory`,
        label: 'Sealed agent-stage trajectory',
        ref: `sha256:${payload.trajectory_sha256}`,
        target: 'trajectory',
      });
    }
  }
  // Phase-end capture rows: present exactly when the serving side has
  // published the target's reference (the publication is the observed
  // fact), each labelled as phase-end capture rather than live telemetry.
  for (const [target, name, label] of [
    ['external_transcript', 'agent/stdout.txt', 'External agent transcript'],
  ]) {
    if (typeof evidenceRefFor(trialKey, target) === 'string') {
      refs.push({
        id: `phase-end:${target}`,
        label: `${label} (phase-end capture)`,
        ref: name,
        target,
      });
    }
  }
  // Dedupe identical references, keeping the first mention.
  const seen = new Set();
  return refs.filter((r) => {
    const key = `${r.label}${r.ref}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

/** One artifact reference: inert identity text, plus the permissioned paged
 *  reader when the serving side has published the target's reference. */
function ArtifactRef({ artifact, trialKey }) {
  const published = artifact.target === null ? null : evidenceRefFor(trialKey, artifact.target);
  return html`
    <li class="artifact-ref">
      <span class="artifact-label">${artifact.label}</span>
      <code class="mono artifact-value">${artifact.ref}</code>
      ${typeof published === 'string'
        ? html`<${EvidencePane} reference=${published} label=${artifact.label} />`
        : html`<div class="muted evidence-no-ref">
            ${artifact.target === null
              ? 'This reference names no paged evidence target.'
              : 'Paged reads activate when the serving side publishes this target’s opaque evidence reference.'}
          </div>`}
    </li>
  `;
}

/** The artifacts tab. */
export function ArtifactsTab({ trialKey }) {
  const { rows } = trialLog(trialKey);
  const caps = capabilities.value;
  const refs = artifactReferences(rows, trialKey);
  const trajectoryCap = caps?.final_trajectory;
  return html`
    <div class="artifacts-tab">
      ${refs.length === 0
        ? html`<p class="muted">No artifact references observed for this trial yet.</p>`
        : html`<ul class="artifact-list">
            ${refs.map(
              (ref) => html`<${ArtifactRef}
                key=${ref.id}
                artifact=${ref}
                trialKey=${trialKey}
              />`,
            )}
          </ul>`}
      <p class="muted">
        Evidence access: ${trajectoryCap?.status ?? 'unknown'}${trajectoryCap?.reason?.code ? ` (${trajectoryCap.reason.code})` : ''}.
        References are identity text; sensitive content pages through the permissioned evidence
        route on explicit expansion, under the run's evidence permission.
      </p>
    </div>
  `;
}

/** The metadata tab. */
export function MetadataTab({ trialKey }) {
  const snap = snapshot.value;
  const { rows } = trialLog(trialKey);
  const latestBudget = [...rows].reverse().find((r) => r.kind === 'trial_budget_known');
  const budget = latestBudget?.payload ?? null;
  // Journal order, not arrival order: journal repair can deliver an older
  // position after a newer one, and the older one is retained history.
  const journaled = rows.filter((r) => r.journal && typeof r.journal.seq === 'number');
  const latestJournal = journalLatestRow(journaled)?.journal ?? null;
  const freshness = snap?.freshness ?? null;

  return html`
    <div class="metadata-tab">
      <dl class="fact-list">
        <div><dt>Run</dt><dd class="mono">${snap?.run?.run_id ?? 'unknown'}</dd></div>
        <div><dt>Observation epoch</dt><dd class="num">${snap?.observation_epoch ?? 'unknown'}</dd></div>
        <div>
          <dt>Snapshot revision</dt>
          <dd class="num">${snap?.snapshot_revision ?? 'unknown'}</dd>
        </div>
        <div>
          <dt>Snapshot journal</dt>
          <dd class="num">
            ${snap?.journal ? `generation ${snap.journal.generation} · seq ${snap.journal.seq}` : 'none committed yet'}
          </dd>
        </div>
        <div>
          <dt>Trial journal</dt>
          <dd class="num">
            ${latestJournal ? `generation ${latestJournal.generation} · seq ${latestJournal.seq}` : 'no committed record observed'}
          </dd>
        </div>
        <div>
          <dt>Budget policy</dt>
          <dd>
            ${budget
              ? 'Observed ceilings (policy name is not carried by this projection)'
              : 'Not reported by this projection'}
          </dd>
        </div>
        ${budget
          ? html`
              <div>
                <dt>Model-call ceiling</dt>
                <dd class="num">${typeof budget.model_calls === 'number' ? budget.model_calls : 'none'}</dd>
              </div>
              <div>
                <dt>Wall-time ceiling</dt>
                <dd class="num">${formatDurationNs(budget.wall_time_ns) ?? 'none'}</dd>
              </div>
            `
          : null}
        <div>
          <dt>Event window</dt>
          <dd class="num">
            ${snap?.event_window
              ? `retained ${snap.event_window.earliest ?? '—'} … ${snap.event_window.latest ?? '—'}`
              : 'unknown'}
          </dd>
        </div>
        <div>
          <dt>Producer freshness</dt>
          <dd class="num">
            ${freshness?.last_producer_observation_at_ns
              ? `last producer observation ${formatClockNs(freshness.last_producer_observation_at_ns)}`
              : 'no producer observation yet'}
          </dd>
        </div>
        <div>
          <dt>Transport freshness</dt>
          <dd class="num">
            ${freshness?.last_transport_heartbeat_at_ns
              ? `last transport heartbeat ${formatClockNs(freshness.last_transport_heartbeat_at_ns)}`
              : 'no heartbeat observed'}
          </dd>
        </div>
      </dl>
      <p class="muted">
        A healthy transport does not prove the task is alive; producer and heartbeat freshness are independent facts.
        Charged agent budget is producer-owned and never derived from trial age.
      </p>
    </div>
  `;
}
