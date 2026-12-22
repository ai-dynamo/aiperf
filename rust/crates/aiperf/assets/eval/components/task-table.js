// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Task table: one row per **repetition**, showing that repetition's latest
 * admitted trial, with profile/outcome filters and a "needs attention" toggle.
 *
 * Contract kept here:
 * - the run-wide requested-repetitions denominator comes from the seeded
 *   membership carried by the snapshot aggregates; filters NEVER change it,
 *   and every filtered count is labelled as filtered;
 * - rows with no admitted trial (pending, not-admitted) render explicitly
 *   and are not selectable — there is no trial identity to open;
 * - age and last-activity are derived from observed instants only; an
 *   unobserved start renders "—", never zero;
 * - the row set is paged (bounded DOM); fixtures are small, the structure is
 *   the same one a large run pages through.
 *
 * Streamed trial observations fold into their repetition's row through the ribbon
 * lane's bounded observation log, so the table and the ribbon always show the
 * same data.
 */

import { html } from 'htm/preact';
import { useEffect, useState } from 'preact/hooks';
import {
  capabilities,
  connection,
  discardedScopeBoundEvictions,
  entityKey,
  followTime,
  membership,
  noteTrialPageFailure,
  applyTrialPage,
  runSummary,
  selection,
  snapshot,
  trialPageLoader,
  trialPaging,
} from '../lib/store.js';
import { observerNowNs } from './workbench/clock.js';
import { pushWorkbenchUrl } from './workbench/deeplink.js';
import { buildLanes, profileSlotOf, settledCallsLabel, settledCallsNote } from './ribbon.js';

/** Bounded paging: the DOM never holds more rows than have been revealed. */
const PAGE_SIZE = 50;
const EXPANDED_PAGE_SIZE = 200;
/** Active trial with no observed activity for this long reads as stalled. */
const STALL_MS = 60_000;

const NS_PER_MS = 1e6;
const nsToMs = (ns) => (typeof ns === 'number' && isFinite(ns) ? ns / NS_PER_MS : null);

const STAGE_LABEL = {
  provision: 'Provision',
  agent: 'Agent',
  oracle: 'Oracle',
  freeze: 'Freeze',
  verify: 'Verify',
  teardown: 'Teardown',
};
const STAGE_ICON = {
  provision: '⚙',
  agent: '▶',
  oracle: '◆',
  freeze: '❄',
  verify: '✔',
  teardown: '◌',
};

function fmtAgo(deltaMs) {
  if (deltaMs == null || !isFinite(deltaMs)) return '—';
  const s = Math.max(0, Math.round(deltaMs / 1000));
  if (s < 1) return 'just now';
  if (s < 60) return `${s}s ago`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ago`;
  const h = Math.floor(m / 60);
  if (h < 24) return `${h}h ago`;
  return `${Math.floor(h / 24)}d ago`;
}

/** Trial age as m:ss / h:mm:ss; null when the start was never observed. */
function fmtAge(deltaMs) {
  if (deltaMs == null || !isFinite(deltaMs) || deltaMs < 0) return '—';
  const s = Math.floor(deltaMs / 1000);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  const mm = h > 0 ? String(m).padStart(2, '0') : String(m);
  const ss = String(sec).padStart(2, '0');
  return h > 0 ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
}

function authorityLabel(authority) {
  switch (authority) {
    case 'aiperf_verified':
      return 'AIPerf verified';
    case 'harbor_reported':
      return 'Harbor reported';
    case 'unverified_replay':
      return 'Unverified replay';
    default:
      return authority ?? null;
  }
}

function reasonLabel(reason) {
  if (typeof reason === 'string') return reason;
  if (!reason || typeof reason.code !== 'string') return null;
  return reason.detail ? `${reason.code}: ${reason.detail}` : reason.code;
}

/** Plain-language outcome: icon + label, never color alone. */
function outcomeMeta(classification) {
  if (!classification || typeof classification.kind !== 'string') {
    return { icon: '…', label: 'Outcome pending', tone: 'muted', detail: null };
  }
  switch (classification.kind) {
    case 'scored':
      return classification.passed
        ? { icon: '✓', label: 'Scored pass', tone: 'ok', detail: authorityLabel(classification.authority) }
        : { icon: '✗', label: 'Scored fail', tone: 'fail', detail: authorityLabel(classification.authority) };
    case 'excluded':
      return { icon: '⊘', label: 'Excluded', tone: 'muted', detail: reasonLabel(classification.reason) };
    case 'unscored':
      return { icon: '?', label: 'Unscored', tone: 'muted', detail: reasonLabel(classification.reason) };
    case 'infrastructure_failed': {
      const cause = classification.cause;
      return {
        icon: '⚠',
        label: 'Infra failed',
        tone: 'fail',
        detail: typeof cause === 'string' ? cause : (cause?.kind ?? null),
      };
    }
    case 'harness_fault':
      return { icon: '⛔', label: 'Harness fault', tone: 'fail', detail: classification.code ?? null };
    default:
      return { icon: '?', label: classification.kind, tone: 'muted', detail: null };
  }
}

/**
 * Trial rows: the snapshot's trial page folded with streamed trial lanes.
 * A streamed trial newer than the row's trial (an infrastructure retry)
 * replaces the trial-scoped fields; an equal trial merges into them.
 * When the snapshot's first page is empty (and no page has been fetched)
 * the seeded membership renders as explicit PENDING rows — the fixed
 * requested-repetitions denominator is visible before any repetition row streams,
 * and those rows are labelled membership-seeded rather than observed.
 * Exported so the ribbon/table share one derivation and tests can drive it.
 */
export function buildRows(snap, lanes, seededMembership = null) {
  const rows = new Map();
  const tkey = (t) => `${t.endpoint_profile_id}/${t.task_id}/${t.repetition_index}`;
  const trialSources = [...(snap?.repetitions ?? []), ...trialPaging.value.extraRows];
  if (trialSources.length === 0 && seededMembership) {
    // Membership-seeded pending rows: membership carries task × profile ×
    // repetition only (no trial identity), so the rows render pending and
    // unselectable until a trial is admitted and streams.
    for (const t of seededMembership.repetitions ?? []) {
      rows.set(tkey(t), {
        key: tkey(t),
        trial: t,
        state: 'pending',
        trialIndex: null,
        stage: null,
        classification: null,
        notAdmittedClass: null,
        startedAtNs: null,
        lastActivityAtNs: null,
        terminalAtNs: null,
        previousClassification: null,
        settledCalls: 0,
        membershipOnly: true,
      });
    }
  }
  for (const t of trialSources) {
    const st = t.state ?? {};
    rows.set(tkey(t.repetition), {
      key: tkey(t.repetition),
      trial: t.repetition,
      state: st.state ?? 'pending',
      trialIndex: typeof st.trial_index === 'number' ? st.trial_index : null,
      stage: st.stage ?? null,
      classification: st.classification ?? null,
      notAdmittedClass: st.state === 'not_admitted' ? (st.class ?? null) : null,
      startedAtNs: null,
      lastActivityAtNs: t.last_activity_at_ns ?? null,
      // The terminal's observed time: finished ages freeze here, never tick.
      terminalAtNs: st.state === 'finished' ? (t.last_activity_at_ns ?? null) : null,
      previousClassification: null,
      settledCalls: t.settled_calls ?? 0,
    });
  }
  for (const la of snap?.live_trials ?? []) {
    if (!la.trial?.repetition) continue;
    const row = rows.get(tkey(la.trial.repetition));
    if (row && row.state === 'active' && row.trialIndex === la.trial.trial_index) {
      row.startedAtNs = la.started_at_ns ?? null;
      row.stage = la.stage ?? row.stage;
      row.settledCalls = Math.max(row.settledCalls, la.settled_calls ?? 0);
      if (typeof la.last_activity_at_ns === 'number') {
        row.lastActivityAtNs = row.lastActivityAtNs === null
          ? la.last_activity_at_ns
          : Math.max(row.lastActivityAtNs, la.last_activity_at_ns);
      }
    }
  }
  for (const lane of lanes) {
    const row = rows.get(`${lane.profile}/${lane.task}/${lane.repetition}`);
    if (!row) continue; // trial outside the snapshot's trial page
    if (row.trialIndex === null || lane.trialIndex > row.trialIndex) {
      // A newer trial (an infrastructure retry) supersedes the state shown on this repetition's row.
      row.state = lane.terminal ? 'finished' : 'active';
      row.membershipOnly = false;
      row.trialIndex = lane.trialIndex;
      row.stage = lane.stage;
      row.classification = lane.terminal?.classification ?? null;
      row.startedAtNs = lane.startedAtNs;
      row.lastActivityAtNs = lane.lastActivityAtNs;
      row.settledCalls = lane.settledCalls;
      row.terminalAtNs = lane.terminal?.atNs ?? null;
      row.previousClassification =
        !lane.terminal && lane.supersededTerminals.length > 0
          ? lane.supersededTerminals[lane.supersededTerminals.length - 1].classification
          : null;
    } else if (lane.trialIndex === row.trialIndex) {
      if (lane.terminal) {
        row.state = 'finished';
        row.classification = lane.terminal.classification ?? row.classification;
        row.terminalAtNs = lane.terminal.atNs ?? row.terminalAtNs;
        row.previousClassification = null;
      } else if (lane.supersededTerminals.length > 0) {
        // A verify-only restart re-opened the trial: the trial is active
        // again and the accepted prior result is retained, labelled.
        row.state = 'active';
        row.previousClassification =
          lane.supersededTerminals[lane.supersededTerminals.length - 1].classification;
        row.terminalAtNs = null;
      } else if (row.state === 'pending') {
        row.state = 'active';
      }
      row.stage = lane.stage ?? row.stage;
      row.startedAtNs = row.startedAtNs ?? lane.startedAtNs;
      if (typeof lane.lastActivityAtNs === 'number') {
        row.lastActivityAtNs = row.lastActivityAtNs === null
          ? lane.lastActivityAtNs
          : Math.max(row.lastActivityAtNs, lane.lastActivityAtNs);
      }
      row.settledCalls = Math.max(row.settledCalls, lane.settledCalls);
    }
  }
  const all = [...rows.values()];
  const order = { active: 0, finished: 1, pending: 2, not_admitted: 3 };
  all.sort((a, b) => {
    const oa = order[a.state] ?? 4;
    const ob = order[b.state] ?? 4;
    if (oa !== ob) return oa - ob;
    const la = a.lastActivityAtNs ?? -Infinity;
    const lb = b.lastActivityAtNs ?? -Infinity;
    return lb - la;
  });
  return all;
}

function outcomeGroup(row) {
  if (row.state === 'active') return 'running';
  if (row.state === 'pending') return 'pending';
  if (row.state === 'not_admitted') return 'not_admitted';
  if (row.state === 'finished') {
    const kind = row.classification?.kind;
    if (kind === 'scored') return row.classification.passed ? 'scored_pass' : 'scored_fail';
    return kind ?? 'unknown';
  }
  return 'unknown';
}

const OUTCOME_FILTERS = [
  { value: 'all', label: 'All outcomes' },
  { value: 'running', label: 'Running' },
  { value: 'pending', label: 'Pending' },
  { value: 'scored_pass', label: 'Scored pass' },
  { value: 'scored_fail', label: 'Scored fail' },
  { value: 'excluded', label: 'Excluded' },
  { value: 'unscored', label: 'Unscored' },
  { value: 'infrastructure_failed', label: 'Infra failed' },
  { value: 'harness_fault', label: 'Harness fault' },
  { value: 'not_admitted', label: 'Not admitted' },
];

/** Stalled, infrastructure-failed, harness-fault, or never admitted. */
function needsAttention(row, anchorMs) {
  if (row.state === 'not_admitted') return true;
  if (row.state === 'finished') {
    return ['infrastructure_failed', 'harness_fault'].includes(row.classification?.kind);
  }
  if (row.state === 'active') {
    const basisMs = nsToMs(row.lastActivityAtNs) ?? nsToMs(row.startedAtNs);
    return basisMs !== null && anchorMs !== null && anchorMs - basisMs > STALL_MS;
  }
  return false;
}

export function TaskTable({ expanded }) {
  const snap = snapshot.value;
  const conn = connection.value;
  const follow = followTime.value;
  const selectedTrialKey = selection.value.trialKey;

  const [profileFilter, setProfileFilter] = useState('all');
  const [outcomeFilter, setOutcomeFilter] = useState('all');
  const [needsOnly, setNeedsOnly] = useState(false);
  const [shown, setShown] = useState(expanded ? EXPANDED_PAGE_SIZE : PAGE_SIZE);
  // The ticking "now" rides the observer clock (snapshot-anchored); browser
  // wall time is never subtracted from producer timestamps.
  const [nowMs, setNowMs] = useState(() => observerNowNs() / NS_PER_MS);

  const liveish = conn === 'live' || conn === 'catching_up';
  useEffect(() => {
    if (!follow || !liveish) return undefined;
    const id = setInterval(() => setNowMs(observerNowNs() / NS_PER_MS), 1000);
    return () => clearInterval(id);
  }, [follow, liveish]);

  const lanes = buildLanes(snap);
  const rows = buildRows(snap, lanes, membership.value);

  // Anchor: the wall clock while live+following, otherwise the newest
  // observation, so ages/stalled flags are computed against the data's own
  // time base (an offline fixture never reads as stalled-by-age).
  let latestNs = null;
  const foldNs = (ns) => {
    if (typeof ns === 'number' && (latestNs === null || ns > latestNs)) latestNs = ns;
  };
  foldNs(snap?.freshness?.last_producer_observation_at_ns);
  foldNs(snap?.freshness?.last_transport_heartbeat_at_ns);
  for (const row of rows) foldNs(row.lastActivityAtNs);
  const anchorMs = follow && liveish
    ? Math.max(nowMs, nsToMs(latestNs) ?? nowMs)
    : (nsToMs(latestNs) ?? nowMs);

  const profiles = [...new Set(rows.map((r) => r.trial.endpoint_profile_id))].sort();
  const slotOf = profileSlotOf(snap, lanes);

  const filtered = rows.filter((row) => {
    if (profileFilter !== 'all' && row.trial.endpoint_profile_id !== profileFilter) return false;
    if (outcomeFilter !== 'all' && outcomeGroup(row) !== outcomeFilter) return false;
    if (needsOnly && !needsAttention(row, anchorMs)) return false;
    return true;
  });

  const filtersActive = profileFilter !== 'all' || outcomeFilter !== 'all' || needsOnly;
  const filteredCounts = {};
  for (const row of filtered) {
    const g = outcomeGroup(row);
    filteredCounts[g] = (filteredCounts[g] ?? 0) + 1;
  }
  // Run-wide totals come from the latest of (streamed summary, snapshot);
  // before aggregates exist the seeded membership is the fixed denominator.
  const agg = runSummary.value?.aggregates ?? snap?.aggregates ?? null;
  const requested = agg?.requested_repetitions ?? membership.value?.repetitions?.length ?? 0;
  const paging = trialPaging.value;
  const isPartialPage = paging.nextCursor !== null;
  const membershipSeededView = rows.length > 0 && rows.every((r) => r.membershipOnly);
  const settledCallsCap = capabilities.value?.settled_model_calls ?? null;

  const loadNextPage = () => {
    const loader = trialPageLoader.value;
    const pagingNow = trialPaging.value;
    if (!loader || pagingNow.nextCursor === null) return;
    // One page fetch in flight: concurrent "more" clicks dedupe onto it,
    // and the completion is bound to the requesting snapshot generation so
    // a late page never appends after a snapshot reset.
    if (pagingNow.inFlightCursor !== null) return;
    const cursor = pagingNow.nextCursor;
    trialPaging.value = { ...pagingNow, inFlightCursor: cursor };
    loader(cursor).then(
      (page) => applyTrialPage(page, pagingNow.generation, cursor),
      (error) => noteTrialPageFailure(error, pagingNow.generation, cursor),
    );
  };

  const pageSize = expanded ? EXPANDED_PAGE_SIZE : PAGE_SIZE;
  const limit = Math.max(shown, pageSize);
  const visibleRows = filtered.slice(0, limit);
  const selectRow = (row) => {
    if (row.trialIndex === null) return;
    selection.value = {
      ...selection.value,
      trialKey: entityKey({
        kind: 'trial',
        trial: { repetition: row.trial, trial_index: row.trialIndex },
      }),
      view: 'trial',
    };
    // Explicit user navigation goes through the deep-link push so Back
    // returns to the overview/tasks view.
    pushWorkbenchUrl();
  };

  // Stage and outcome render on one line and clip with an ellipsis, so the
  // cell carries the whole string in `title`: the table stays a fixed row
  // height while the text stays reachable. `title` is hover-only, so the same
  // string is in the cell's own text for assistive tech and the ribbon/table
  // equivalents.
  const stageCell = (row) => {
    if (row.state === 'finished') return html`<span class="stage" title="Finished"><span aria-hidden="true">■</span> Finished</span>`;
    if (row.state === 'pending') return html`<span class="stage tone-muted" title="Pending"><span aria-hidden="true">…</span> Pending</span>`;
    if (row.state === 'not_admitted') {
      const text = `Not admitted${row.notAdmittedClass ? ` (${row.notAdmittedClass})` : ''}`;
      return html`<span class="stage tone-warn" title=${text}><span aria-hidden="true">⛔</span> ${text}</span>`;
    }
    if (row.stage) {
      const text = STAGE_LABEL[row.stage] ?? row.stage;
      return html`<span class="stage" title=${text}><span aria-hidden="true">${STAGE_ICON[row.stage] ?? '▶'}</span> ${text}</span>`;
    }
    return html`<span class="stage tone-muted" title="Admitted — stage not reported"><span aria-hidden="true">▶</span> Stage unreported</span>`;
  };

  const outcomeCell = (row) => {
    if (row.state === 'finished') {
      const meta = outcomeMeta(row.classification);
      const text = `${meta.label}${meta.detail ? ` · ${meta.detail}` : ''}`;
      return html`<span class=${`outcome tone-${meta.tone}`} title=${text}>
        <span aria-hidden="true">${meta.icon}</span> ${text}
      </span>`;
    }
    if (row.state === 'pending') return html`<span class="outcome tone-muted" title="Pending"><span aria-hidden="true">…</span> Pending</span>`;
    if (row.state === 'not_admitted') return html`<span class="outcome tone-warn" title="Not admitted"><span aria-hidden="true">⛔</span> Not admitted</span>`;
    if (row.previousClassification) {
      const prevMeta = outcomeMeta(row.previousClassification);
      return html`<span class="outcome tone-info" title=${`Running · previous: ${prevMeta.label}`}><span aria-hidden="true">▶</span> Running</span>
        <span
          class="outcome tone-muted"
          title="Accepted result from before the verify-only restart — retained, not the current state"
        >
          · previous: ${prevMeta.label}
        </span>`;
    }
    return html`<span class="outcome tone-info" title="Running"><span aria-hidden="true">▶</span> Running</span>`;
  };

  const ageCell = (row) => {
    const startedMs = nsToMs(row.startedAtNs);
    if (startedMs === null) return '—';
    if (row.state === 'finished') {
      // A finished trial's displayed age froze at the terminal's observed
      // time — it never ticks with the follow clock.
      const terminalMs = nsToMs(row.terminalAtNs);
      return terminalMs === null ? '—' : fmtAge(terminalMs - startedMs);
    }
    return fmtAge(anchorMs - startedMs);
  };

  const callsCell = (row) => {
    // Capability-qualified: when settled-call capture is not available
    // (including an absent capability entry) a bare number — even 0 —
    // would claim a count that was never captured.
    const note = settledCallsNote(settledCallsCap);
    if (note) {
      return html`<span class="tone-muted" title=${note}>${settledCallsLabel(row.settledCalls, settledCallsCap)}</span>`;
    }
    return row.settledCalls;
  };

  return html`
    <section class="panel task-table-panel" aria-label="Tasks">
      <div class="task-table-head">
        <h2>Tasks</h2>
        <div class="filter-bar">
          <label>
            <span class="control-label">Profile</span>
            <select value=${profileFilter} onChange=${(e) => setProfileFilter(e.currentTarget.value)}>
              <option value="all">All profiles</option>
              ${profiles.map((p) => html`<option value=${p}>${p}</option>`)}
            </select>
          </label>
          <label>
            <span class="control-label">Outcome</span>
            <select value=${outcomeFilter} onChange=${(e) => setOutcomeFilter(e.currentTarget.value)}>
              ${OUTCOME_FILTERS.map((o) => html`<option value=${o.value}>${o.label}</option>`)}
            </select>
          </label>
          <label class="needs-attention">
            <input
              type="checkbox"
              checked=${needsOnly}
              onChange=${(e) => setNeedsOnly(e.currentTarget.checked)}
            />
            Needs attention (stalled · infra failed · harness fault · not admitted)
          </label>
        </div>
      </div>
      ${rows.length === 0
        ? html`<p class="empty-state">
            ${snap?.execution?.status === 'preparing'
              ? 'Resolving task membership — repetition rows appear once membership is seeded.'
              : 'No repetition rows observed yet.'}
          </p>`
        : html`
          ${filtered.length === 0
            ? html`<p class="empty-state">
                No repetitions match the current filters.
                <button
                  type="button"
                  class="linklike"
                  onClick=${() => { setProfileFilter('all'); setOutcomeFilter('all'); setNeedsOnly(false); }}
                >Clear filters</button>
              </p>`
            : html`
              <div class="table-shell">
              <table class="task-table" data-testid="task-table">
                <thead>
                  <tr>
                    <th scope="col">Task</th>
                    <th scope="col">Profile</th>
                    <th scope="col" class="num">Rep</th>
                    <th scope="col">Stage</th>
                    <th scope="col" class="num">Age</th>
                    <th scope="col" class="num">Calls</th>
                    <th scope="col">Last activity</th>
                    <th scope="col">Outcome</th>
                  </tr>
                </thead>
                <tbody>
                  ${visibleRows.map((row) => {
                    const selectable = row.trialIndex !== null;
                    const rowKey = selectable
                      ? entityKey({ kind: 'trial', trial: { repetition: row.trial, trial_index: row.trialIndex } })
                      : null;
                    return html`
                      <tr key=${row.key} class=${rowKey !== null && rowKey === selectedTrialKey ? 'selected' : ''}>
                        <td>
                          ${selectable
                            ? html`<button type="button" class="linklike task-identity" title=${`${row.trial.endpoint_profile_id} / ${row.trial.task_id}`} onClick=${() => selectRow(row)}>
                                <span class="mono">${row.trial.task_id}</span>
                                ${profiles.length > 1 ? html`<span class="compact-profile">${row.trial.endpoint_profile_id}</span>` : null}
                              </button>`
                            : html`<span class="task-identity" title=${`${row.trial.endpoint_profile_id} / ${row.trial.task_id} — no trial admitted yet`}>
                                <span class="mono">${row.trial.task_id}</span>
                                ${profiles.length > 1 ? html`<span class="compact-profile">${row.trial.endpoint_profile_id}</span>` : null}
                              </span>`}
                        </td>
                        <td>
                          <span class=${`entity-chip ${slotOf(row.trial.endpoint_profile_id)}`} aria-hidden="true"></span>
                          <span class="profile-name" title=${row.trial.endpoint_profile_id}>${row.trial.endpoint_profile_id}</span>
                        </td>
                        <td class="num">${row.trial.repetition_index}</td>
                        <td>${stageCell(row)}</td>
                        <td class="num">${ageCell(row)}</td>
                        <td class="num">${callsCell(row)}</td>
                        <td>
                          ${typeof row.lastActivityAtNs === 'number'
                            ? html`<span title=${new Date(row.lastActivityAtNs / NS_PER_MS).toISOString()}>
                                ${fmtAgo(anchorMs - row.lastActivityAtNs / NS_PER_MS)}
                              </span>`
                            : html`<span class="tone-muted">No activity yet</span>`}
                        </td>
                        <td>${outcomeCell(row)}</td>
                      </tr>
                    `;
                  })}
                </tbody>
              </table>
              </div>
              <div class="table-foot">
                <span>
                  Showing ${visibleRows.length} of ${filtered.length} ${filtersActive ? 'filtered ' : ''}${membershipSeededView ? 'membership-seeded pending' : 'observed'}
                  ${' '}repetition rows${membershipSeededView
                    ? ' — one per repetition, from the seeded membership (the fixed requested-repetitions denominator); each row shows the latest admitted trial for that repetition, and observed rows replace the seeded ones as they stream'
                    : isPartialPage
                      ? ` — first page of ${requested} requested (run-wide); further pages are held by the server`
                      : rows.length < requested
                        ? ` (${requested - rows.length} requested repetitions have no observed row yet)`
                        : ''}.
                </span>
                ${filtered.length > visibleRows.length
                  ? html`<button type="button" onClick=${() => setShown(limit + pageSize)}>
                      More rows (${filtered.length - visibleRows.length} remaining on this page)
                    </button>`
                  : null}
                ${isPartialPage
                  ? html`<button
                      type="button"
                      disabled=${!trialPageLoader.value || paging.inFlightCursor !== null}
                      title=${!trialPageLoader.value
                        ? 'The trials paging route is not available in this view'
                        : paging.inFlightCursor !== null
                          ? 'A page fetch is in flight'
                          : 'Fetch the next page pinned to the snapshot boundary'}
                      onClick=${loadNextPage}
                    >
                      Load next page
                    </button>`
                  : null}
                ${paging.failed
                  ? html`<span class="tone-warn" role="status">Next page unavailable: ${paging.failed}</span>`
                  : null}
                ${paging.evictedRows > 0
                  ? html`<span class="tone-warn" role="status">
                      ${paging.evictedRows} earlier fetched page rows evicted from the bounded view — their scope-ending bounds stay retained; a reconnect restores the rows.
                    </span>`
                  : null}
                ${paging.evictedScopeEnds > 0
                  ? html`<span class="tone-warn" role="status">
                      ${paging.evictedScopeEnds} retained scope-ending bounds dropped past the retention bound — only bounds whose span observations were already gone can drop (nothing reopens, never running); the discarded-bound markers remember the loss until a reconnect re-fetches the proof.
                    </span>`
                  : null}
                ${discardedScopeBoundEvictions.value > 0
                  ? html`<span class="tone-warn" role="status">
                      ${discardedScopeBoundEvictions.value} discarded-bound markers evicted past their own retention bound — only markers whose span observations were already gone can evict, so no span returns to running; the last memory of those scope ends is gone until a reconnect re-fetches the proof.
                    </span>`
                  : null}
              </div>`}
          <p class="denominator-note" data-testid="denominator-note">
            ${filtersActive
              ? `Filtered view${isPartialPage ? ' over the first page (partial)' : ''}: ${filtered.length} of ${rows.length} ${membershipSeededView ? 'membership-seeded' : 'observed'} rows · ${Object.entries(filteredCounts)
                  .map(([g, n]) => `${n} ${g.replace('_', ' ')}`)
                  .join(' · ')} — filters never change the run-wide denominator.`
              : membershipSeededView
                ? 'Membership-seeded view: pending rows, nothing observed yet.'
                : isPartialPage
                  ? 'Partial view: first observed page.'
                  : 'Run-wide view.'}
            ${' '}Run-wide requested repetitions: ${requested} (fixed seeded denominator) · scored ${agg?.scored ?? 0} · infra failed ${agg?.infrastructure_failed ?? 0} · retry trials ${agg?.retry_trials ?? 0}.
          </p>`}
    </section>
  `;
}
