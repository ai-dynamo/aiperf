// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Verification tab: the trial's terminal verification facts from
 * `trial_finished` payloads (latest first), any per-generation verification
 * entities, and the trial's evidence surface.
 *
 * These distinctions are explicit here: a missing or invalid
 * reward is never rendered as "score 0"; a genuine 0.0 reward says "failed
 * with score 0"; a partial reward is a retained score, not a pass; and when
 * no terminal evidence has been observed the tab says so instead of implying
 * a result. The original agent trial is distinguished from verify-only
 * generations, and the reward's VALUE renders with the honesty that this
 * projection does not carry the reward's key name.
 *
 * The evidence section is the progressive-disclosure surface: the
 * report identity (generation/digest/authority) under the finalization
 * handoff rules — a completed live row stays until the authoritative final
 * row replaces it under the same run identity, a failed final fetch reads
 * "Final evidence unavailable" and nothing vanishes — plus per-target
 * availability states derived from observed facts, and permissioned paged
 * payload reads via the evidence route. Opaque references are minted
 * server-side; a target expands only when the serving side has published its
 * reference, and every other state says why instead of faking access.
 * Content renders as text, always; truncated previews state the original
 * byte length and full content pages in bounded windows.
 */

import { html } from 'htm/preact';
import { useSignal } from '@preact/signals';
import {
  capabilities,
  entities,
  evidencePageLoader,
  evidenceReads,
  evidenceRefFor,
  evidenceRefs,
  finalReport,
  requestEvidencePage,
  resetEvidenceRead,
  snapshot,
} from '../../lib/store.js';
import { evidenceKindIsTransient, fetchEvidencePage } from '../../lib/client.js';
import { evalApiBase } from '../../lib/base.js';
import { trialLog } from './observation-log.js';
import {
  trialSnapshotAgentSeal,
  classificationInfo,
  collectTrialEntities,
  compareRowsByJournalPosition,
  formatBytes,
  formatClockNs,
  formatDurationNs,
  journalLatestRow,
  sanitizeText,
  stopInfo,
  summarizeValue,
} from './derive.js';

function Fact({ label, children }) {
  return html`<div><dt>${label}</dt><dd>${children}</dd></div>`;
}

/** Reward display: missing/invalid is never conflated with a real 0. The
 *  projection carries the reward VALUE only — the selected reward's key name
 *  is not on this wire, and the display says so rather than inventing one. */
function rewardFact(classification, reward) {
  const keyNote = 'reward key not carried by this projection';
  if (!classification || classification.kind !== 'scored') {
    return { text: 'No reward — the classification carries no score', tone: 'muted', keyNote: null };
  }
  if (reward === null || reward === undefined) {
    return {
      text: 'Reward missing or invalid in the terminal record — this is not a score of 0',
      tone: 'warning',
      keyNote: null,
    };
  }
  if (typeof reward !== 'number' || !Number.isFinite(reward)) {
    return { text: `Reward invalid (${summarizeValue(reward)}) — not a score of 0`, tone: 'warning', keyNote: null };
  }
  if (reward === 0 && classification.passed === false) {
    return { text: '0 — failed with score 0', tone: 'plain', keyNote };
  }
  if (reward === 1 && classification.passed === true) {
    return { text: '1 — passed', tone: 'plain', keyNote };
  }
  return {
    text: `${reward} — partial reward: a retained score, ${classification.passed ? 'counted as passed' : 'not a pass'}`,
    tone: 'plain',
    keyNote,
  };
}

/** The grading mode of one terminal record: a verify-only start journaled
 *  after the previous terminal makes this sheet a re-verification generation,
 *  distinct from the original agent trial — never an extra repetition. */
function gradingMode(rows, latestFinished) {
  if (!latestFinished) return null;
  const starts = rows.filter((r) => r.kind === 'trial_started');
  // The start that opened THIS execution: journaled before the terminal,
  // after any earlier terminal.
  const before = starts.filter(
    (s) => compareRowsByJournalPosition(s, 0, latestFinished, 0) <= 0,
  );
  const opening = journalLatestRow(before);
  if (!opening) return 'execution kind not observed';
  if (opening.payload?.verify_only === true) {
    return 'verify-only re-verification (regrade or frozen-patch re-verification) — not the original agent trial';
  }
  return 'original agent execution';
}

/** One trial_finished payload rendered as a fact sheet. */
function FinishedSheet({ row, logRows }) {
  const payload = row.payload ?? {};
  const info = classificationInfo(payload.classification);
  const stop = stopInfo(payload.stop);
  const reward = rewardFact(payload.classification, payload.reward);
  const grading = gradingMode(logRows ?? [], row);
  return html`
    <section class="verify-sheet" aria-label="Verification result">
      ${info?.integrityWarning
        ? html`<p class="integrity-warning" role="alert">
            Harness fault: a harness invariant broke. This trial's evidence is not model-attributable.
          </p>`
        : null}
      <dl class="fact-list">
        <${Fact} label="Classification">${info ? info.label : 'unknown'}<//>
        ${info?.authority
          ? html`<${Fact} label="Score authority">${info.authority}<//>`
          : null}
        <${Fact} label="Reward">
          <span class=${reward.tone === 'warning' ? 'reward-warning' : ''}>${reward.text}</span>
          ${reward.keyNote ? html` <span class="muted">(${reward.keyNote})</span>` : null}
        <//>
        ${grading
          ? html`<${Fact} label="Grading mode">${grading}<//>`
          : null}
        <${Fact} label="Observation authority">${row.authority ?? 'unknown'}<//>
        ${row.journal
          ? html`<${Fact} label="Journal position">
              <span class="num">generation ${row.journal.generation} · seq ${row.journal.seq}</span>
            <//>`
          : null}
        <${Fact} label="Observed at">${formatClockNs(row.observedAtNs) ?? 'unknown'}<//>
        ${stop
          ? html`<${Fact} label="Agent stop">
              ${stop.label}${stop.detail ? html` <span class="muted">(${stop.detail})</span>` : null}
            <//>`
          : html`<${Fact} label="Agent stop">Not recorded (oracle or unreported)<//>`}
        <${Fact} label="Frozen patch">${payload.frozen_patch === true ? 'Persisted' : 'None persisted'}<//>
        <${Fact} label="Session retire errors">
          <span class="num">${payload.session_retire_errors ?? 0}</span>
        <//>
        <${Fact} label="Execution record">
          <code class="mono">${summarizeValue(payload.record, 200)}</code>
        <//>
        ${payload.trajectory_sha256
          ? html`<${Fact} label="Trajectory SHA-256">
              <code class="mono">${String(payload.trajectory_sha256)}</code>
            <//>`
          : html`<${Fact} label="Trajectory">No trajectory digest recorded<//>`}
      </dl>
    </section>
  `;
}

/** The verify generation named by an execution-record path
 *  (`…/verify-<g>/verification.json`), or null. Exported for the artifacts
 *  tab's reference mapping. */
export function parseVerifyGeneration(recordPath) {
  if (typeof recordPath !== 'string') return null;
  const match = recordPath.match(/verify-(\d+)\/verification\.json$/);
  return match ? Number(match[1]) : null;
}

/** The evidence targets one trial's observed facts advertise. Every state
 *  is derived from observation facts — seal rows, terminal payloads, the
 *  snapshot's seal/terminal facts — never assumed from the layout. */
export function evidenceTargets(trialKey, logRows, snap) {
  const finishedRows = (logRows ?? []).filter((r) => r.kind === 'trial_finished');
  const sealRow = journalLatestRow(
    (logRows ?? []).filter((r) => r.kind === 'agent_stage_sealed'),
  );
  const snapSeal = trialSnapshotAgentSeal(snap, trialKey);
  const targets = [];

  // Validated trajectory: the digest rides the terminal (or the seal row);
  // the seal fact is its own observation. A published reference is itself
  // an observed fact — it activates the read even when no digest streamed.
  const latestFinished = journalLatestRow(finishedRows);
  const trajectoryDigest =
    latestFinished?.payload?.trajectory_sha256 ?? sealRow?.payload?.trajectory_sha256 ?? null;
  const trajectoryRef = evidenceRefFor(trialKey, 'trajectory');
  if (trajectoryDigest || sealRow || snapSeal) {
    targets.push({
      id: 'trajectory',
      label: 'Validated trajectory (trajectory.jsonl)',
      state:
        sealRow || snapSeal
          ? 'agent stage sealed — the trajectory is durable'
          : 'digest recorded by the terminal; the seal was not observed',
      digest: trajectoryDigest,
      ref: trajectoryRef,
    });
  } else {
    targets.push({
      id: 'trajectory',
      label: 'Validated trajectory (trajectory.jsonl)',
      state:
        typeof trajectoryRef === 'string'
          ? 'reference published by the serving side; no digest has streamed to this client'
          : 'not observed — no seal or terminal has carried a trajectory digest',
      digest: null,
      ref: trajectoryRef,
    });
  }

  // Verification records: one per terminal record's verify generation.
  const seenGenerations = new Set();
  for (const row of finishedRows) {
    const record = row.payload?.record;
    const generation = parseVerifyGeneration(record);
    if (generation === null || seenGenerations.has(generation)) continue;
    seenGenerations.add(generation);
    targets.push({
      id: `verification:${generation}`,
      label: `Verification record (verify-${generation}/verification.json)`,
      state: 'recorded by the terminal',
      digest: null,
      ref: evidenceRefFor(trialKey, { group: 'verification', generation }),
    });
  }

  // Frozen patch.
  if (finishedRows.some((r) => r.payload?.frozen_patch === true)) {
    targets.push({
      id: 'patch',
      label: 'Frozen patch (patch.diff)',
      state: 'persisted by the harness',
      digest: null,
      ref: evidenceRefFor(trialKey, 'patch'),
    });
  }

  // Records, the raw-capture lane, and verify stdout/stderr carry no
  // projection fact of their own; they advertise exactly when the serving
  // side has published the target's reference — the publication is the
  // observed fact, and the row says so rather than implying content was
  // already read.
  const published = evidenceRefs.value.get(trialKey) ?? {};
  if (typeof published.records === 'string') {
    targets.push({
      id: 'records',
      label: 'Standard records (records.jsonl)',
      state: 'reference published by the serving side',
      digest: null,
      ref: published.records,
    });
  }
  if (typeof published.raw_capture === 'string') {
    targets.push({
      id: 'raw_capture',
      label: 'Raw capture (raw.jsonl)',
      state: 'reference published by the serving side',
      digest: null,
      ref: published.raw_capture,
    });
  }
  // Phase-end capture (an external agent's captured model evidence):
  // finalized after the agent phase and published as validated artifacts —
  // never live telemetry. Each row advertises exactly when the serving side
  // published the target's reference; absence stays the honest unpublished
  // state (the capability map's not_configured reason
  // carries the run-level expectation).
  for (const [key, label] of [
    ['external_transcript', 'External agent transcript (agent/stdout.txt)'],
  ]) {
    if (typeof published[key] === 'string') {
      targets.push({
        id: key,
        label,
        state:
          'phase-end capture — finalized after the agent phase as validated evidence, never live telemetry; reference published by the serving side',
        digest: null,
        ref: published[key],
      });
    }
  }
  for (const [group, noun] of [
    ['verify_stdout', 'stdout'],
    ['verify_stderr', 'stderr'],
  ]) {
    for (const generation of Object.keys(published[group] ?? {}).sort()) {
      targets.push({
        id: `${group}:${generation}`,
        label: `Verify ${noun} (verify-${generation}/${noun}.txt)`,
        state: 'reference published by the serving side',
        digest: null,
        ref: published[group][generation],
      });
    }
  }

  return targets;
}

/** Typed evidence-route failure → its honest message. Content-free kinds
 *  only; a transient kind offers retry, a validation refusal does not (the
 *  same reference fails the same way forever — only a re-minted reference
 *  heals it). */
function evidenceErrorText(read) {
  switch (read?.errorKind) {
    case 'not_found':
      return 'The evidence does not exist in the admitted run.';
    case 'reauthentication_required':
      return 'Observation access refused — sign in again or request access, then retry the read.';
    case 'out_of_scope':
      return 'The reference is not resolvable within the admitted run — a replaced or foreign run fails closed, never redirected.';
    case 'unsealed_evidence':
      return 'The evidence failed validation or its seal no longer holds — unsealed evidence is never served as validated.';
    case 'digest_mismatch':
      return 'The evidence content no longer matches the digest the reference was minted over.';
    case 'oversize':
      return 'The evidence exceeds the serving bound.';
    case 'unavailable':
      return 'The evidence is temporarily unavailable.';
    case 'page_invalid':
      return 'The page request was refused as invalid.';
    default:
      return `The evidence read failed (HTTP ${read?.errorStatus ?? 'unknown'}).`;
  }
}

/** The pane's evidence transport: a loader already bound by the shell (or
 *  the harness) wins; otherwise bind the real route against the loaded run's
 *  identity — same-origin by construction (the snapshot's run id is the
 *  client's admitted run). Rebinds when the run identity changes. */
let boundLoaderRunId = null;
function ensureEvidenceLoader(runId) {
  if (typeof runId !== 'string' || runId.length === 0) return;
  if (evidencePageLoader.value !== null && boundLoaderRunId === runId) return;
  boundLoaderRunId = runId;
  evidencePageLoader.value = (reference, page) =>
    fetchEvidencePage(evalApiBase(runId), reference, page);
}

/** One payload preview within a trajectory row: role, read-time state,
 *  original bytes, bounded preview. A truncated preview expands through the
 *  payload's own published reference when one was minted (the serving edge
 *  mints one for every over-preview full payload); absent a published
 *  reference the truncation says so, never promising a reference. */
function PayloadPreviewView({ preview, payloadRef }) {
  const bytes = formatBytes(preview.bytes);
  if (preview.state === 'elided') {
    return html`<li class="evidence-payload">
      <code class="mono">${preview.role}</code> — elided by the producer or the disclosure policy;
      only its length survives${bytes ? ` (${bytes})` : ''}.
    </li>`;
  }
  if (preview.state === 'not_retained') {
    return html`<li class="evidence-payload">
      <code class="mono">${preview.role}</code> — not retained by the run directory (a summary-mode
      log)${bytes ? `; ${bytes} referenced` : ''}.
    </li>`;
  }
  return html`<li class="evidence-payload">
    <code class="mono">${preview.role}</code>${bytes ? ` · ${bytes}` : ''}
    ${preview.truncated
      ? payloadRef
        ? html`<span class="muted">
            ${' '}— preview truncated; the original is ${bytes ?? 'unknown length'} and pages in
            full below
          </span>`
        : html`<span class="muted">
            ${' '}— preview truncated; the original is ${bytes ?? 'unknown length'} and no
            full-content reference was published for it
          </span>`
      : null}
    ${typeof preview.preview === 'string'
      ? html`<pre class="evidence-text">${sanitizeText(preview.preview)}</pre>`
      : null}
    ${preview.truncated && payloadRef
      ? html`<${EvidencePane}
          reference=${payloadRef}
          label=${`payload ${preview.role}`}
          trialKey=${null}
        />`
      : null}
  </li>`;
}

/** One page of validated trajectory rows. A truncated payload preview
 *  expands through its own published per-payload reference (looked up in the
 *  trial's folded evidence refs by `<seq>:<role>`); the pane renders each
 *  edge's actual attestation posture from the page's `attestation` field. */
function TrajectoryRowsView({ pages, trialKey }) {
  const first = pages[0]?.body ?? {};
  if (pages.some(({ body }) => !['custody', 'producer_attested'].includes(body?.attestation))) {
    return html`<p class="muted">Evidence rejected — unknown or missing attestation.</p>`;
  }
  return html`<div class="evidence-rows">
    <dl class="fact-list evidence-header">
      <${Fact} label="Trial"><code class="mono">${first.trial ?? 'unknown'}</code><//>
      <${Fact} label="Seal">
        ${first.sealed === true
          ? first.attestation === 'producer_attested'
            ? 'Sealed — producer-attested at the detached mint; the served package is digest re-verified at read'
            : 'Sealed — the trajectory digest and count verified'
          : first.attestation === 'producer_attested'
            ? 'Seal not verified — the detached producer attested an unsealed trial; the served package is digest re-verified at read'
            : 'Seal not verified — served as unsealed validated reads only when the reference allows'}<//>
      <${Fact} label="Sensitivity">${first.sensitivity ?? 'unknown'}<//>
      <${Fact} label="Trajectory SHA-256"><code class="mono">${first.trajectory_sha256 ?? 'unknown'}</code><//>
      <${Fact} label="Records"><span class="num">${first.record_count ?? 'unknown'}</span><//>
    </dl>
    ${pages.map((page) => html`
      <ol class="evidence-row-list" key=${page.offset}>
        ${(page.body?.rows ?? []).map((row) => html`
          <li class="evidence-row" key=${row.seq}>
            <div class="evidence-row-head">
              <span class="num">#${row.seq}</span>${' '}
              ${typeof row.offset_ns === 'number'
                ? html`<span class="num">+${formatDurationNs(row.offset_ns) ?? '?'}</span>`
                : null}${' '}
              <code class="mono">${row.path}</code>${' '}
              <strong>${row.kind}</strong>
            </div>
            <div class="evidence-row-summary">${row.summary}</div>
            ${(row.payloads ?? []).length > 0
              ? html`<ul class="evidence-payloads">
                  ${row.payloads.map(
                    (p) => html`<${PayloadPreviewView}
                      key=${p.role}
                      preview=${p}
                      payloadRef=${payloadRefFor(trialKey, row.seq, p.role)}
                    />`,
                  )}
                </ul>`
              : null}
          </li>`,
        )}
      </ol>`,
    )}
  </div>`;
}

/** The published full-content reference for one row's payload, when the
 *  serving edge minted one (over-preview full payloads only). */
function payloadRefFor(trialKey, seq, role) {
  if (typeof trialKey !== 'string' || trialKey.length === 0) return null;
  return evidenceRefFor(trialKey, { group: 'trajectory_payloads', inner: `${seq}:${role}` });
}

/** One byte-window page stream (payload content or an artifact member).
 *  Every page renders its lossy `content` text, which is the contract for
 *  whole-read members and payload pages alike. */
function ByteWindowsView({ pages, isPayload }) {
  const first = pages[0]?.body ?? {};
  const total = isPayload ? first.text_bytes : first.bytes;
  return html`<div class="evidence-bytes">
    <p class="muted">
      ${isPayload
        ? html`Payload state ${first.state ?? 'unknown'} · original ${formatBytes(first.payload_bytes) ?? 'unknown'}${first.state !== 'full' ? ' — elided and unretained payloads carry their state, not content' : ''}`
        : html`Member ${formatBytes(first.bytes) ?? 'unknown'} · sha256 <code class="mono">${first.sha256 ?? 'unknown'}</code>`}
    </p>
    ${pages.map((page) => {
      const text = page.body?.content ?? '';
      return html`
      <div class="evidence-window" key=${page.offset}>
        <div class="evidence-window-head muted">
          bytes ${page.offset}–${page.nextOffset ?? total ?? 'end'} of ${total ?? 'unknown'}
        </div>
        <pre class="evidence-text">${sanitizeText(text)}</pre>
      </div>`;
    })}
  </div>`;
}

/**
 * The permissioned paged reader for one published evidence reference. Fetch
 * happens ONLY on explicit expansion; further pages need an explicit "Load
 * more". All content renders as text (control characters sanitize to the
 * replacement character; nothing interprets markup or escapes) — a paged
 * raw-bytes target's windows render from their exact bytes through a
 * streaming decoder. Retention is bounded by eviction with an explicit
 * omission marker and a working refetch — never a dead end. Exported:
 * the artifacts tab renders the same pane beneath a named reference.
 */
export function EvidencePane({ reference, label, trialKey = null }) {
  const expanded = useSignal(false);
  const snap = snapshot.value;
  const runId = snap?.run?.run_id ?? null;
  const read = evidenceReads.value.get(reference) ?? null;
  const open = () => {
    expanded.value = true;
    ensureEvidenceLoader(runId);
    requestEvidencePage(reference, { offset: 0 });
  };
  const loadMore = () => {
    if (read?.nextOffset !== null && read?.nextOffset !== undefined) {
      requestEvidencePage(reference, { offset: read.nextOffset });
    }
  };
  const refetchFromStart = () => {
    resetEvidenceRead(reference);
    requestEvidencePage(reference, { offset: 0 });
  };
  const collapse = () => {
    resetEvidenceRead(reference);
    expanded.value = false;
  };

  if (!expanded.value) {
    return html`<button
      type="button"
      class="link-button evidence-expand"
      data-testid="evidence-expand"
      onClick=${open}
    >
      Read evidence — permissioned paged fetch (${label})
    </button>`;
  }

  const pages = read?.pages ?? [];
  const firstBody = pages[0]?.body ?? null;
  const shape = firstBody
    ? Array.isArray(firstBody.rows)
      ? 'rows'
      : typeof firstBody.payload_bytes === 'number'
        ? 'payload'
        : 'bytes'
    : null;
  const transient = evidenceKindIsTransient(read?.errorKind);
  const dropped = read?.droppedPages ?? 0;

  return html`<div class="evidence-pane" data-testid="evidence-pane">
    <div class="evidence-pane-head">
      <strong>${label}</strong>
      <button type="button" class="link-button" onClick=${collapse}>Collapse</button>
    </div>
    ${read === null || read.status === 'loading'
      ? html`<p class="muted">Fetching evidence page…</p>`
      : null}
    ${read?.status === 'error'
      ? html`<p class="evidence-error" role="alert">
          ${evidenceErrorText(read)}${' '}
          ${transient
            ? html`<button type="button" class="link-button" onClick=${() => requestEvidencePage(reference, { offset: pages.length === 0 ? 0 : (read.nextOffset ?? 0) })}>
                Retry
              </button>`
            : html`<span class="muted">
                This refusal is stable for this reference — only a newly published reference resolves it.
              </span>`}
        </p>`
      : null}
    ${dropped > 0
      ? html`<p class="muted" data-testid="evidence-omission">
          ${dropped} earlier page${dropped === 1 ? '' : 's'} evicted to bound retained pages — bytes
          below ${pages[0]?.offset ?? 0} are not shown; nothing was dropped silently.${' '}
          <button type="button" class="link-button" data-testid="evidence-refetch" onClick=${refetchFromStart}>
            Refetch from the start
          </button>
        </p>`
      : null}
    ${shape === 'rows' ? html`<${TrajectoryRowsView} pages=${pages} trialKey=${trialKey} />` : null}
    ${shape === 'payload' ? html`<${ByteWindowsView} pages=${pages} isPayload=${true} />` : null}
    ${shape === 'bytes' ? html`<${ByteWindowsView} pages=${pages} isPayload=${false} />` : null}
    ${read?.truncatedPages > 0
      ? html`<p class="muted">
          ${read.truncatedPages} page${read.truncatedPages === 1 ? '' : 's'} stopped early at the
          serving byte budget — paging resumed at the next offset, visibly.
        </p>`
      : null}
    ${read?.status === 'ready' && read.nextOffset !== null && read.nextOffset !== undefined
      ? html`<button type="button" class="link-button" data-testid="evidence-load-more" onClick=${loadMore}>
          Load more (next offset ${read.nextOffset})
        </button>`
      : null}
    ${read?.status === 'ready' && (read.nextOffset === null || read.nextOffset === undefined)
      ? html`<p class="muted">End of the evidence — every page above is the complete served content.</p>`
      : null}
  </div>`;
}

/** The final-report identity under the finalization handoff rules: a
 *  completed live row stays until the authoritative final row replaces it
 *  under the same run identity; a failed final fetch retains the rows with
 *  the "Final evidence unavailable" label — nothing vanishes, and a
 *  discrepancy reconciles to the report rather than hiding. */
function ReportIdentity() {
  const report = finalReport.value;
  const cap = capabilities.value?.final_report;
  if (report.status === 'available') {
    return html`<div class="report-identity" data-testid="report-identity">
      <dl class="fact-list">
        <${Fact} label="Final report">
          <span class="num">generation ${report.generation}</span>
        <//>
        <${Fact} label="Report manifest SHA-256">
          <code class="mono">${report.sha256}</code>
        <//>
        <${Fact} label="Authority">report publication (validated artifact)<//>
      </dl>
      <p class="muted">
        The completed live rows above stay; the authoritative final row replaces them under the same
        run identity. A discrepancy between the provisional classification and the final report
        reconciles to the report — it is labelled, never hidden.
      </p>
    </div>`;
  }
  if (report.status === 'stale') {
    return html`<div class="report-identity" data-testid="report-identity">
      <dl class="fact-list">
        <${Fact} label="Final report">
          Stale — verified generation <span class="num">${report.generation}</span> covers journal
          lineage ${report.covered_journal_generation}; lineage ${report.latest_journal_generation}
          has not published
        <//>
        <${Fact} label="Report manifest SHA-256">
          <code class="mono">${report.sha256}</code>
        <//>
        <${Fact} label="Authority">verified artifact — NOT the current final report<//>
      </dl>
      <p class="muted">
        The completed live rows above stay provisional: a newer closed lineage exists and its final
        report has not published (or its publication failed). Nothing on this surface is replaced
        by the stale artifact; a covering publication reconciles this state.
      </p>
    </div>`;
  }
  if (report.status === 'unavailable') {
    const reason = report.reason;
    return html`<div class="report-identity" data-testid="report-identity">
      <p class="evidence-error">
        Final evidence unavailable${reason?.code ? ` (${reason.code})` : ''}${reason?.detail ? ` — ${reason.detail}` : ''}.
        The live rows are retained, never vanished; a later verified publication reconciles this state.
      </p>
    </div>`;
  }
  return html`<div class="report-identity" data-testid="report-identity">
    <p class="muted">
      Final report: pending${cap?.reason?.code ? ` (${cap.reason.code})` : ''} — live classification is
      provisional until the report authority seals it.
    </p>
  </div>`;
}

/** The trial's evidence surface: availability states from observed facts
 *  and the permissioned paged reads where a reference is published. */
function EvidenceSection({ trialKey, logRows }) {
  const snap = snapshot.value;
  const targets = evidenceTargets(trialKey, logRows, snap);
  const trajectoryCap = capabilities.value?.final_trajectory;
  return html`<section class="evidence-section" data-testid="evidence-section" aria-label="Evidence">
    <h3>Evidence</h3>
    <${ReportIdentity} />
    <ul class="evidence-target-list">
      ${targets.map(
        (target) => html`<li class="evidence-target" key=${target.id} data-testid="evidence-target">
          <div class="evidence-target-head">
            <span class="artifact-label">${target.label}</span>${' '}
            <span class="muted">${target.state}</span>
            ${target.digest
              ? html` <code class="mono artifact-value">sha256:${target.digest}</code>`
              : null}
          </div>
          ${typeof target.ref === 'string'
            ? html`<${EvidencePane} reference=${target.ref} label=${target.label} trialKey=${trialKey} />`
            : html`<div class="muted evidence-no-ref">
                Paged reads activate when the serving side publishes this target's opaque evidence
                reference — references are minted against the run's bound identity and are never
                constructed client-side.
              </div>`}
        </li>`,
      )}
    </ul>
    <p class="muted">
      Records (records.jsonl), the raw-capture lane, and verify stdout/stderr page through the same
      permissioned route when the serving side publishes their references. Evidence permission:
      ${' '}${trajectoryCap?.status ?? 'unknown'}${trajectoryCap?.reason?.code ? ` (${trajectoryCap.reason.code})` : ''}.
    </p>
  </section>`;
}

/** The verification tab. */
export function VerificationTab({ trialKey }) {
  const { rows } = trialLog(trialKey);
  const collected = collectTrialEntities(entities.value, trialKey);
  const finalCap = capabilities.value?.final_report;

  // Latest terminal record first; earlier terminals (superseded verify-only
  // reruns) remain visible as their own generation history. Committed
  // terminals order by JOURNAL POSITION, never arrival order: journal repair
  // can deliver an older terminal after a newer one, and the older one is
  // retained history, not the current record.
  const finishedRows = rows.filter((r) => r.kind === 'trial_finished');
  const latestFinished = journalLatestRow(finishedRows);
  const earlierFinished = latestFinished
    ? finishedRows
        .filter((r) => r !== latestFinished)
        .sort((a, b) => compareRowsByJournalPosition(a, 0, b, 0))
    : [];

  const verifyOnlyNotes = rows.filter(
    (r) =>
      (r.kind === 'trial_started' && r.payload?.verify_only === true) ||
      (r.kind === 'trial_retry' && r.payload?.verify_only === true),
  );

  return html`
    <div class="verification-tab">
      ${latestFinished
        ? html`<${FinishedSheet} row=${latestFinished} logRows=${rows} />`
        : html`<p class="muted" role="status">
            No verification evidence observed for this trial yet. A missing
            terminal record is not a failure and not a score of 0.
          </p>`}
      ${earlierFinished.length > 0
        ? html`<section>
            <h3>Earlier terminal records (superseded generations)</h3>
            <ul>
              ${earlierFinished.map(
                (row) => html`<li key=${row.id}>
                  ${classificationInfo(row.payload?.classification)?.label ?? 'Finished'} · ${formatClockNs(row.observedAtNs) ?? ''}${row.journal ? html` · <span class="num">journal ${row.journal.generation}/${row.journal.seq}</span>` : ''}
                </li>`,
              )}
            </ul>
          </section>`
        : null}
      ${collected.verifications.length > 0
        ? html`<section>
            <h3>Verification executions by generation</h3>
            <ul>
              ${collected.verifications.map(
                (v) => html`<li key=${v.key}>
                  <code class="mono">generation ${v.key.split('/').pop()}</code> · revision
                  <span class="num">${v.revision}</span> · ${v.authority ?? 'unknown authority'}
                </li>`,
              )}
            </ul>
          </section>`
        : null}
      ${verifyOnlyNotes.length > 0
        ? html`<p class="muted">
            This trial saw ${verifyOnlyNotes.length} verify-only phase${verifyOnlyNotes.length === 1 ? '' : 's'}
            (regrade or frozen-patch re-verification) — distinct from the original agent trial, never an extra repetition.
          </p>`
        : null}
      ${finalCap && finalCap.status === 'unsupported'
        ? html`<p class="muted">
            Final report capability: unsupported${finalCap.reason?.code ? ` (${finalCap.reason.code})` : ''}.
          </p>`
        : null}
      <${EvidenceSection} trialKey=${trialKey} logRows=${rows} />
    </div>
  `;
}
