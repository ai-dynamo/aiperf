// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Trial workbench: one selected trial's sessions/calls, transcript,
 * timing, verification and metadata, with the independent follow state
 * machines (transcript follow, follow-time, update receipt are separate by
 * design; this component never conflates them).
 *
 * Header: stable trial identity, previous/next navigation in identity
 * order, stage with icon, trial age (observer clock, anchored at the
 * snapshot boundary — never browser-clock minus producer-clock), and the
 * agent budget *only* when a budget observation exists; the charged
 * allowance is producer-owned and is never derived from trial age.
 *
 * Tabs: Transcript | Timeline | Verification | Artifacts | Metadata share
 * one selected entity identity (selection.eventId); deep-link state lives in
 * the store selection and the URL (see workbench/deeplink.js).
 */

import { html } from 'htm/preact';
import { useEffect } from 'preact/hooks';
import { useSignal } from '@preact/signals';
import { entities, selection, snapshot } from '../lib/store.js';
import { installObservationLog, trialLog } from './workbench/observation-log.js';
import { installDeepLinking, pushWorkbenchUrl } from './workbench/deeplink.js';
import { installClockAnchor, observerNowNs } from './workbench/clock.js';
import {
  classificationInfo,
  compareRowsByJournalPosition,
  formatAgeNs,
  formatDurationNs,
  journalNewerSelection,
  journalSelectionAfter,
  neighborTrialKey,
  orderedTrialKeys,
  parseTrialKey,
  stageIcon,
  stageLabel,
  WORKBENCH_TABS,
} from './workbench/derive.js';
import { TranscriptTab } from './workbench/transcript.js';
import { TimelineTab } from './workbench/timeline.js';
import { VerificationTab } from './workbench/verification.js';
import { ArtifactsTab, MetadataTab } from './workbench/metadata.js';

installObservationLog();
installDeepLinking();
installClockAnchor();

// Development-only: `?dev=fixtures` loads the bundled sample fixtures through
// the store's normal apply path. Never on the production path.
if (typeof window !== 'undefined' && window.location.search.includes('dev=fixtures')) {
  import('./workbench/dev-fixtures.js')
    .then((module) => module.loadSampleFixtures())
    .catch((error) => {
      // Fixture loading is a development convenience; failures surface in the
      // console and leave the store untouched.
      console.error('eval dev fixtures failed to load', error);
    });
}

const TAB_LABELS = {
  transcript: 'Transcript',
  timeline: 'Timeline',
  verification: 'Verification',
  artifacts: 'Artifacts',
  metadata: 'Metadata',
};

/** Icon for a terminal classification, shared by the finished badges. */
function classificationIcon(info) {
  return info?.kind === 'scored'
    ? info.passed
      ? '✓'
      : '✗'
    : info?.kind === 'harness_fault'
      ? '‼'
      : info?.kind === 'infrastructure_failed'
        ? '⚠'
        : info?.kind === 'excluded'
          ? '⊘'
          : '■';
}

/**
 * The latest observed stage of the trial. Streamed committed lifecycle
 * supersedes the snapshot's live summary: a streamed terminal ends the
 * trial even when the snapshot still lists it live, and a later streamed
 * start (verify-only rerun) re-opens it — the old terminal is retained as
 * labelled history, never the current state. A cold-loaded finished trial
 * (snapshot terminal, nothing streamed) falls back to the snapshot's
 * classification. Exported so the fixture-driven node checks can drive the
 * boundary semantics directly.
 */
export function currentStage(trialKey, logRows) {
  const snap = snapshot.value;
  // The snapshot's per-trial summary (live or finished) is the
  // authoritative CURRENT state at or below its transport boundary: a
  // streamed row the snapshot already covers must not override it (a
  // same-epoch resync supersedes an earlier-streamed stage — the covered
  // Agent row never re-lights after the snapshot says Verify). Rows ABOVE
  // the boundary always supersede. For a trial outside the snapshot's
  // page the covered rows are all we have and still show.
  const boundary = snap?.stream_boundary ?? null;
  // The snapshot's covered journal high-water (the latest committed journal
  // position the projection had applied). Journal repair re-delivers covered
  // history with a FRESH transport sequence, so transport recency alone is
  // never authority over the journal: a streamed committed row at or below
  // the high-water is history the snapshot already projected, never a
  // restart.
  const coveredJournal =
    snap?.journal && typeof snap.journal.seq === 'number' ? snap.journal : null;
  const trialKeyOfRef = (trial) =>
    `trial:${trial.repetition.endpoint_profile_id}/${trial.repetition.task_id}/${trial.repetition.repetition_index}/${trial.trial_index}`;
  let snapLive = null;
  for (const summary of snap?.live_trials ?? []) {
    if (summary.trial && trialKeyOfRef(summary.trial) === trialKey) {
      snapLive = summary;
      break;
    }
  }
  let snapFinished = null;
  if (!snapLive) {
    for (const trial of snap?.repetitions ?? []) {
      const st = trial.state ?? {};
      const t = trial.repetition;
      if (!t || st.state !== 'finished' || typeof st.trial_index !== 'number') continue;
      if (trialKeyOfRef({ repetition: t, trial_index: st.trial_index }) === trialKey) {
        snapFinished = {
          classification: st.classification ?? null,
          atNs: trial.last_activity_at_ns ?? null,
        };
        break;
      }
    }
  }
  const snapshotCoversTrial = snapLive !== null || snapFinished !== null;
  const coveredBySnapshot = (row) => {
    if (!snapshotCoversTrial) return false;
    if (
      boundary !== null &&
      typeof row.streamSequence === 'number' &&
      row.streamSequence <= boundary
    ) {
      return true;
    }
    const rowJournal = row.journal && typeof row.journal.seq === 'number' ? row.journal : null;
    return (
      rowJournal !== null &&
      coveredJournal !== null &&
      compareRowsByJournalPosition(row, 0, { journal: coveredJournal }, 0) <= 0
    );
  };

  // Committed lifecycle facts (start/finish) order by their JOURNAL POSITION,
  // never arrival order: the journal-repair path can deliver an older
  // terminal AFTER a newer verify-only start, and that terminal is retained
  // history, not the current state. Stage rows are provisional — they only
  // ever stream live — so arrival order still picks the latest stage.
  let startSel = null;
  let finishSel = null;
  let lastStageIdx = -1;
  for (let i = 0; i < logRows.length; i += 1) {
    if (coveredBySnapshot(logRows[i])) continue;
    const kind = logRows[i].kind;
    if (kind === 'trial_started') startSel = journalNewerSelection(startSel, logRows[i], i);
    else if (kind === 'trial_finished') finishSel = journalNewerSelection(finishSel, logRows[i], i);
    else if (kind === 'trial_stage_changed') lastStageIdx = i;
  }
  if (finishSel && (!startSel || journalSelectionAfter(finishSel, startSel))) {
    // A terminal journaled after the latest start is the current state
    // regardless of the snapshot summary.
    return { stage: null, live: false, finished: finishSel.row };
  }
  if (startSel) {
    // A streamed start above a snapshot-terminal row is a verify-only
    // rerun: re-opened, with the accepted result retained as history.
    const reopened = finishSel !== null || snapFinished !== null;
    const stageRow = lastStageIdx > startSel.index ? logRows[lastStageIdx] : null;
    return {
      stage: stageRow?.payload?.stage ?? null,
      live: true,
      reopened,
      previousTerminal: finishSel !== null ? finishSel.row : null,
    };
  }
  if (snapLive) {
    // A streamed stage observation above the boundary is newer than the
    // snapshot summary.
    const stageRow = lastStageIdx >= 0 ? logRows[lastStageIdx] : null;
    return { stage: stageRow?.payload?.stage ?? snapLive.stage ?? null, live: true };
  }
  if (snapFinished) {
    return { stage: null, live: false, coldFinished: snapFinished };
  }
  if (lastStageIdx >= 0) {
    return { stage: logRows[lastStageIdx].payload?.stage ?? null, live: false };
  }
  return { stage: null, live: false };
}

/**
 * The CURRENT execution's start (ns) for the age line, or null when no start
 * was observed. The snapshot's live summary is authoritative for the current
 * execution at or below its transport boundary: after a same-key
 * regrade/resync the retained log's latest start belongs to the PREVIOUS
 * execution, so a log start covered by the snapshot (streamSequence at or
 * below the boundary, or a journal position at or below the snapshot's
 * covered journal high-water — journal repair re-delivers covered history
 * with a fresh transport sequence) never wins over the snapshot's
 * started_at_ns. A log start ABOVE the boundary streamed after the snapshot
 * (the verify-only restart itself) and owns the age; for a trial the
 * snapshot's live list does not cover, the log is all we have. Exported so
 * the fixture-driven node checks can drive the boundary semantics directly.
 */
export function trialStartNs(snap, trialKey, logRows) {
  const boundary = snap?.stream_boundary ?? null;
  let snapLiveStartNs = null;
  for (const summary of snap?.live_trials ?? []) {
    if (!summary.trial) continue;
    const t = summary.trial.repetition;
    const key = `trial:${t.endpoint_profile_id}/${t.task_id}/${t.repetition_index}/${summary.trial.trial_index}`;
    if (key === trialKey && typeof summary.started_at_ns === 'number') {
      snapLiveStartNs = summary.started_at_ns;
    }
  }
  const startedRow = [...logRows].reverse().find((r) => r.kind === 'trial_started');
  const logStartNs =
    startedRow && typeof startedRow.observedAtNs === 'number' ? startedRow.observedAtNs : null;
  // A repair-restored start the snapshot already projected (journal position
  // at or below the snapshot's covered high-water) is covered history even
  // with a fresh transport sequence: it belongs to the PREVIOUS execution
  // and never owns the current age.
  const coveredJournal =
    snap?.journal && typeof snap.journal.seq === 'number' ? snap.journal : null;
  const logStartCovered =
    snapLiveStartNs !== null &&
    ((boundary !== null &&
      typeof startedRow?.streamSequence === 'number' &&
      startedRow.streamSequence <= boundary) ||
      (startedRow?.journal &&
        typeof startedRow.journal.seq === 'number' &&
        coveredJournal !== null &&
        compareRowsByJournalPosition(startedRow, 0, { journal: coveredJournal }, 0) <= 0));
  if (logStartNs !== null && !logStartCovered) return logStartNs;
  return snapLiveStartNs ?? logStartNs;
}

/** Stage/finish presentation for the header: icon + plain-language label. */
function StageBadge({ trialKey, logRows }) {
  const { stage, live, finished, reopened, coldFinished } = currentStage(trialKey, logRows);
  if (finished) {
    const info = classificationInfo(finished.payload?.classification);
    return html`<span class="stage-badge finished" data-testid="stage-badge">
      <span aria-hidden="true">${classificationIcon(info)}</span> ${info ? info.label : 'Finished'}
    </span>`;
  }
  if (coldFinished) {
    const info = classificationInfo(coldFinished.classification);
    return html`<span
      class="stage-badge finished"
      data-testid="stage-badge"
      title="Terminal state from the loaded snapshot; no terminal observation has streamed in this session"
    >
      <span aria-hidden="true">${classificationIcon(info)}</span> ${info ? info.label : 'Finished'}
    </span>`;
  }
  if (stage) {
    return html`<span class=${`stage-badge${live ? ' live' : ''}`} data-testid="stage-badge">
      <span aria-hidden="true">${stageIcon(stage)}</span> ${stageLabel(stage)}${live ? ' · live' : ''}${reopened ? ' · re-started (verify-only)' : ''}
    </span>`;
  }
  if (reopened) {
    return html`<span class="stage-badge live" data-testid="stage-badge">
      <span aria-hidden="true">▶</span> Re-started (verify-only) · stage not reported yet
    </span>`;
  }
  return html`<span class="stage-badge" data-testid="stage-badge"><span aria-hidden="true">•</span> Stage not observed</span>`;
}

/** Budget line: only from a trial_budget_known observation. */
function BudgetLine({ logRows }) {
  const budgetRow = [...logRows].reverse().find((r) => r.kind === 'trial_budget_known');
  if (!budgetRow) {
    return html`<span class="budget" title="No budget observation has arrived for this trial">budget unknown</span>`;
  }
  const payload = budgetRow.payload ?? {};
  const parts = [];
  if (typeof payload.wall_time_ns === 'number') {
    parts.push(`wall ≤ ${formatDurationNs(payload.wall_time_ns)}`);
  }
  if (typeof payload.model_calls === 'number') {
    parts.push(`calls ≤ ${payload.model_calls}`);
  }
  return html`<span
    class="budget"
    title="Producer-reported ceilings. Charged allowance used is not reported by this projection and is never derived from trial age."
  >
    budget ${parts.length ? parts.join(' · ') : 'observed (no ceilings)'} · charged used not reported
  </span>`;
}

/** Ticking trial age for live trials; a finished trial's age is
 *  frozen at the terminal's observed time. Anchored to the observer clock —
 *  browser wall time is never subtracted from producer timestamps. */
function AgeLine({ trialKey, logRows }) {
  const nowTick = useSignal(Date.now());
  const snap = snapshot.value;
  const stageInfo = currentStage(trialKey, logRows);
  const finishedAtNs = stageInfo.finished?.observedAtNs ?? stageInfo.coldFinished?.atNs ?? null;
  const live = stageInfo.live && finishedAtNs === null;
  // The current execution's start: the snapshot's live summary wins over a
  // retained log start it covers; a streamed start above the boundary (or
  // any start for a trial the snapshot doesn't cover) comes from the log.
  const startedNs = trialStartNs(snap, trialKey, logRows);

  useEffect(() => {
    if (!live) return undefined;
    const timer = setInterval(() => {
      nowTick.value = Date.now();
    }, 1000);
    return () => clearInterval(timer);
  }, [live]);

  if (startedNs === null) {
    return html`<span class="age">start not observed</span>`;
  }
  if (finishedAtNs !== null) {
    const finalAge = formatAgeNs(finishedAtNs - startedNs);
    return html`<span class="age" title="Frozen at the terminal's observed time; never charged agent time">
      final age ${finalAge ?? 'unknown'} (terminal observation)
    </span>`;
  }
  void nowTick.value; // subscribe while live
  const age = formatAgeNs(observerNowNs() - startedNs);
  return html`<span class="age" title="Observer clock minus observed trial start; never charged agent time">
    trial age ${age ?? 'unknown'}${live ? '' : ' (last observation)'}
  </span>`;
}

/** Polite, throttled aria-live aggregation — never per-event announcements. */
function LiveAnnouncer({ trialKey }) {
  const { rows, version } = trialLog(trialKey);
  const lastAnnounced = useSignal({ at: 0, version: 0 });
  useEffect(() => {
    const now = Date.now();
    // Version increments on every append batch, including capped-length
    // replacement arrivals where the row count alone would not change.
    if (version === lastAnnounced.value.version) return undefined;
    if (now - lastAnnounced.value.at < 2500) return undefined;
    const latest = rows[rows.length - 1];
    const summary = latest
      ? `latest: ${latest.kind === 'model_call_settled' ? 'model call settled' : (latest.kind ?? 'update')}`
      : 'no observations';
    const node = document.getElementById('live-status');
    if (node) {
      const delta = version - lastAnnounced.value.version;
      node.textContent = `Selected trial: ${rows.length} observations (${delta > 0 ? `${delta} update${delta === 1 ? '' : 's'}` : 'updated'}), ${summary}.`;
      lastAnnounced.value = { at: now, version };
    }
    return undefined;
  });
  return null;
}

/** The trial workbench root. */
export function Workbench({ trialKey }) {
  const identity = parseTrialKey(trialKey);
  const ordered = orderedTrialKeys(snapshot.value, entities.value);
  const previous = neighborTrialKey(ordered, trialKey, -1);
  const next = neighborTrialKey(ordered, trialKey, 1);
  const { rows: logRows } = trialLog(trialKey);
  const tab = WORKBENCH_TABS.includes(selection.value.tab) ? selection.value.tab : 'transcript';

  const navigate = (key) => {
    // The user changes the selection explicitly; a completed trial never
    // auto-switches, and neither does navigation away from it.
    selection.value = { ...selection.value, trialKey: key, eventId: null };
    pushWorkbenchUrl();
  };
  const selectTab = (nextTab) => {
    selection.value = { ...selection.value, tab: nextTab };
    pushWorkbenchUrl();
  };

  if (!identity) {
    return html`<section class="panel"><p>Unrecognized trial identity.</p></section>`;
  }

  return html`
    <section class="workbench" aria-label="Trial workbench">
      <button type="button" class="wb-back linklike" onClick=${() => {
        selection.value = { ...selection.value, view: 'overview' };
        pushWorkbenchUrl();
      }}>‹ Back to overview</button>
      <header class="wb-header">
        <h2 class="wb-identity" data-testid="wb-identity">
          <span class="wb-task mono">${identity.task}</span>
          <span class="wb-identity-meta">${identity.profile} / repetition ${' '}
            <span class="num">${identity.repetition}</span> / trial ${' '}
            <span class="num">${identity.index}</span>
          </span>
        </h2>
        <span class="wb-nav">
          <button type="button" disabled=${!previous} onClick=${() => previous && navigate(previous)}>
            Previous
          </button>
          <button type="button" disabled=${!next} onClick=${() => next && navigate(next)}>
            Next
          </button>
        </span>
      </header>
      <div class="wb-subheader">
        <${StageBadge} trialKey=${trialKey} logRows=${logRows} />
        <${AgeLine} trialKey=${trialKey} logRows=${logRows} />
        <${BudgetLine} logRows=${logRows} />
      </div>
      <nav class="wb-tabs" role="tablist" aria-label="Trial views" data-testid="wb-tabs">
        ${WORKBENCH_TABS.map(
          (name) => html`<button
            key=${name}
            role="tab"
            aria-selected=${tab === name}
            onClick=${() => selectTab(name)}
          >
            ${TAB_LABELS[name]}
          </button>`,
        )}
      </nav>
      <div class="wb-panel" role="tabpanel" aria-label=${TAB_LABELS[tab]}>
        ${tab === 'transcript' ? html`<${TranscriptTab} trialKey=${trialKey} />` : null}
        ${tab === 'timeline' ? html`<${TimelineTab} trialKey=${trialKey} />` : null}
        ${tab === 'verification' ? html`<${VerificationTab} trialKey=${trialKey} />` : null}
        ${tab === 'artifacts' ? html`<${ArtifactsTab} trialKey=${trialKey} />` : null}
        ${tab === 'metadata' ? html`<${MetadataTab} trialKey=${trialKey} />` : null}
      </div>
      <${LiveAnnouncer} trialKey=${trialKey} />
    </section>
  `;
}
