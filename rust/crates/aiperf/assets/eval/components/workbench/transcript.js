// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Transcript tab: sessions/calls tree, the trial's observation transcript,
 * and a timing column — one selected entity identity across all three.
 *
 * Follow contract (the store owns the state machine; this pane owns the
 * interactions): scrolling away from the latest row, selecting older
 * content, expanding an earlier event, or arriving on a deep link pauses
 * following; while paused, arrivals are counted and never move the scroll
 * position or focus; "Jump to latest" resumes. Catch-up reads "Loading
 * earlier events", never a spinner implying the agent is running.
 *
 * Disclosure is progressive: a row shows role/kind, a bounded sanitized
 * preview, timing and outcome; the full payload JSON requires explicit
 * expansion. All payload text renders as text — no HTML, Markdown, or ANSI
 * interpretation.
 */

import { html } from 'htm/preact';
import { useEffect, useRef } from 'preact/hooks';
import { useSignal } from '@preact/signals';
import {
  capabilities,
  connection,
  discardedScopeBounds,
  entities,
  followTranscript,
  newEventsWhilePaused,
  pauseTranscriptFollow,
  resumeTranscriptFollow,
  selection,
  snapshot,
  trialPaging,
} from '../../lib/store.js';
import { trialLog, logEvictions } from './observation-log.js';
import { pushWorkbenchUrl } from './deeplink.js';
import {
  agentStageSealTimes,
  trialLiveSummary,
  trialSnapshotAgentSeal,
  trialSnapshotTerminal,
  trialTerminalTimes,
  classificationInfo,
  collectTrialEntities,
  countSettledModelCalls,
  entityAnchorRowIds,
  foldSpanEntities,
  formatBytes,
  formatClockNs,
  formatDurationNs,
  modelCallSettledState,
  previewText,
  sessionParentage,
  sessionSpanLabel,
  spanKeyParts,
  spanScopeEnd,
  spanState,
  stageIcon,
  stageLabel,
  stopInfo,
  summarizeValue,
  toolTerminationInfo,
  usageInfo,
} from './derive.js';

const SCROLL_BOTTOM_TOLERANCE_PX = 32;
const ROW_PREVIEW_LIMIT = 160;

/** Display identity for a span entity key: the fold's label when the entity
 *  was folded, else the parsed id path. Never the raw key. */
function spanLabel(spanLabels, key, trialKey) {
  const folded = spanLabels?.get(key);
  if (folded) return folded;
  const parts = spanKeyParts(key, trialKey);
  if (!parts) return 'Span';
  if (parts.kind === 'session') return `Session ${parts.sessionId}`;
  if (parts.kind === 'model_call') return `Model call ${parts.sessionId}/${parts.callIndex}`;
  return `Tool ${parts.sessionId}/${parts.invocationId}`;
}

/** Row icon + title for one observation-log row. Never color-only. */
function rowPresentation(row, ordinalById, spanLabels, trialKey) {
  const payload = row.payload ?? {};
  switch (row.kind) {
    case 'trial_started':
      return {
        icon: '▶',
        title: payload.verify_only ? 'Trial started (verify-only)' : 'Trial started',
      };
    case 'trial_budget_known':
      return { icon: '◷', title: 'Budget observed' };
    case 'trial_stage_changed':
      return {
        icon: stageIcon(payload.stage),
        title: `Stage → ${stageLabel(payload.stage)}`,
      };
    case 'session_started':
      return { icon: '◈', title: `${spanLabel(spanLabels, row.key, trialKey)} started` };
    case 'session_stopped':
      return { icon: '◈', title: `${spanLabel(spanLabels, row.key, trialKey)} stopped` };
    case 'model_call_started':
      return { icon: '◍', title: `${spanLabel(spanLabels, row.key, trialKey)} started` };
    case 'model_call_first_token_observed':
      return {
        icon: '◌',
        title: `${spanLabel(spanLabels, row.key, trialKey)} · first token observed`,
      };
    case 'tool_invocation_started':
      return { icon: '⚙', title: `${spanLabel(spanLabels, row.key, trialKey)} started` };
    case 'tool_invocation_settled': {
      const termination = toolTerminationInfo(payload.termination);
      return {
        icon: termination.icon,
        title: `${spanLabel(spanLabels, row.key, trialKey)} · ${termination.label}`,
      };
    }
    case 'model_call_settled': {
      const state = modelCallSettledState(payload);
      // Per-call entities carry their own identity; trial-level
      // rows keep their arrival ordinal (the aggregate feed's order).
      if (row.key?.startsWith('model_call:')) {
        return {
          icon: '◍',
          title: `${spanLabel(spanLabels, row.key, trialKey)} settled · ${state}`,
        };
      }
      const ordinal = ordinalById.get(row.id);
      return {
        icon: '◍',
        title: `Model call ${ordinal !== undefined ? `${ordinal} ` : ''}settled · ${state}`,
      };
    }
    case 'agent_stage_sealed':
      return { icon: '▣', title: 'Agent stage sealed' };
    case 'trial_retry':
      return {
        icon: '↻',
        title: `Infrastructure retry${payload.verify_only ? ' (verify-only)' : ''}`,
      };
    case 'trial_finished': {
      const info = classificationInfo(payload.classification);
      const icon =
        info?.kind === 'scored'
          ? info.passed
            ? '✓'
            : '✗'
          : info?.kind === 'harness_fault'
            ? '‼'
            : info?.kind === 'infrastructure_failed'
              ? '⚠'
              : info?.kind === 'excluded'
                ? '⊘'
                : '?';
      return { icon, title: info ? info.label : 'Trial finished' };
    }
    case 'lifecycle_record_unprojected':
      return {
        icon: '?',
        title: `Unprojected lifecycle record (${summarizeValue(payload.record_kind)})`,
      };
    default:
      return { icon: '•', title: `Observation (${row.kind ?? 'update'})` };
  }
}

/** Secondary fact line for a row; null when there is nothing to add. */
function rowSummary(row) {
  const payload = row.payload ?? {};
  switch (row.kind) {
    case 'session_started':
      return typeof payload.parent === 'string'
        ? `Delegated child of session ${payload.parent}`
        : 'Root session';
    case 'session_stopped': {
      const parts = [];
      const stop = stopInfo(payload.stop);
      if (stop) parts.push(`Stop: ${stop.label}${stop.detail ? ` — ${stop.detail}` : ''}`);
      if (typeof payload.model_calls === 'number') {
        parts.push(`${payload.model_calls} model ${payload.model_calls === 1 ? 'call' : 'calls'}`);
      }
      if (typeof payload.tool_calls === 'number') {
        parts.push(
          `${payload.tool_calls} tool ${payload.tool_calls === 1 ? 'invocation' : 'invocations'}`,
        );
      }
      return parts.length ? parts.join(' · ') : 'Stop reason not established';
    }
    case 'model_call_started':
      return typeof payload.max_output_tokens === 'number'
        ? `Output ceiling ${payload.max_output_tokens}`
        : null;
    case 'model_call_first_token_observed': {
      const wall = row.producer?.wall_started_at_ns;
      const at = formatClockNs(typeof wall === 'number' ? wall : row.observedAtNs);
      return at
        ? `at ${at}${typeof wall === 'number' ? ' (producer timestamp)' : ' (receipt time)'}`
        : null;
    }
    case 'tool_invocation_settled': {
      const parts = [];
      const duration = formatDurationNs(payload.duration_ns);
      if (duration) parts.push(duration);
      const bytes = formatBytes(payload.output_bytes);
      parts.push(bytes ? `output ${bytes}` : 'output size not reported');
      return parts.join(' · ');
    }
    case 'model_call_settled': {
      const parts = [];
      const latency = formatDurationNs(payload.latency_ns);
      if (latency) parts.push(latency);
      const ttft = formatDurationNs(payload.time_to_first_token_ns);
      if (ttft) parts.push(`TTFT ${ttft}`);
      const usage = usageInfo(payload.usage);
      if (usage.state === 'reported') {
        parts.push(
          `in ${usage.usage.prompt_tokens} (cached ${usage.usage.cached_prompt_tokens}) · out ${usage.usage.completion_tokens}`,
        );
      } else if (usage.state === 'partial') {
        parts.push('Usage partial');
      } else if (payload.is_issued) {
        parts.push('Usage absent (provider reported none)');
      }
      return parts.join(' · ') || null;
    }
    case 'trial_budget_known': {
      const parts = [];
      if (typeof payload.model_calls === 'number') parts.push(`calls ≤ ${payload.model_calls}`);
      const wall = formatDurationNs(payload.wall_time_ns);
      if (wall) parts.push(`wall ≤ ${wall}`);
      return parts.length ? `Ceilings: ${parts.join(' · ')}` : 'No ceilings reported';
    }
    case 'trial_finished': {
      const stop = stopInfo(payload.stop);
      return stop ? `Stop: ${stop.label}${stop.detail ? ` — ${stop.detail}` : ''}` : null;
    }
    case 'trial_retry':
      return payload.cause ? `Cause: ${summarizeValue(payload.cause)}` : null;
    case 'agent_stage_sealed':
      return payload.trajectory_sha256 ? `trajectory ${String(payload.trajectory_sha256)}` : null;
    default:
      return null;
  }
}

/** Progressive-disclosure payload block: bounded preview, full on demand. */
function PayloadDisclosure({ payload }) {
  const expanded = useSignal(false);
  const preview = previewText(payload, ROW_PREVIEW_LIMIT);
  let fullBytes = null;
  if (expanded.value) {
    try {
      fullBytes = JSON.stringify(payload, null, 2);
    } catch {
      fullBytes = preview.text;
    }
  }
  return html`
    <div class="payload-disclosure">
      <pre class="payload-preview">${expanded.value ? fullBytes : preview.text}</pre>
      <button
        type="button"
        class="link-button"
        aria-expanded=${expanded.value}
        onClick=${(event) => {
          event.stopPropagation();
          expanded.value = !expanded.value;
        }}
      >
        ${expanded.value
          ? 'Hide full payload'
          : `Show full payload (${preview.originalBytes} bytes${preview.truncated ? `, preview truncated at ${ROW_PREVIEW_LIMIT} chars` : ''})`}
      </button>
    </div>
  `;
}

/** One transcript row: select on activation; expanding an earlier row pauses follow. */
function TranscriptRow({ row, ordinalById, spanLabels, trialKey, isLatest, isSelected, wrap, onSelect }) {
  const expanded = useSignal(false);
  const { icon, title } = rowPresentation(row, ordinalById, spanLabels, trialKey);
  const summary = rowSummary(row);
  const at = formatClockNs(row.observedAtNs);

  const pauseIfEarlier = () => {
    if (!isLatest) pauseTranscriptFollow();
  };
  const select = () => {
    pauseIfEarlier();
    onSelect(row.id);
  };
  const toggleExpand = (event) => {
    event.stopPropagation();
    expanded.value = !expanded.value;
    if (expanded.value) pauseIfEarlier();
  };

  return html`
    <li
      class=${`transcript-row${isSelected ? ' selected' : ''}`}
      data-kind=${row.kind ?? 'unknown'}
      data-row-id=${row.id}
    >
      <div
        role="button"
        tabindex="0"
        class="row-main"
        aria-current=${isSelected ? 'true' : undefined}
        aria-label=${`${title}${at ? ` at ${at}` : ''}`}
        onClick=${select}
        onKeyDown=${(event) => {
          if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            select();
          }
        }}
      >
        <span class="row-icon" aria-hidden="true">${icon}</span>
        <span class="row-body">
          <span class="row-title" data-testid="row-title">${title}</span>
          ${summary ? html`<span class="row-summary">${summary}</span>` : null}
        </span>
        <span class="row-time num">${at ?? ''}</span>
        <button
          type="button"
          class="link-button row-expand"
          aria-expanded=${expanded.value}
          aria-label=${expanded.value ? 'Collapse event detail' : 'Expand event detail'}
          onClick=${toggleExpand}
        >
          ${expanded.value ? '▾' : '▸'}
        </button>
      </div>
      ${expanded.value
        ? html`<div class=${`row-detail${wrap ? '' : ' nowrap'}`}>
            <dl class="fact-list">
              <div><dt>Authority</dt><dd>${row.authority ?? 'unknown'}</dd></div>
              <div><dt>Revision</dt><dd class="num">${row.revision}</dd></div>
              ${row.journal
                ? html`<div><dt>Journal</dt><dd class="num">gen ${row.journal.generation} · seq ${row.journal.seq}</dd></div>`
                : null}
            </dl>
            <${PayloadDisclosure} payload=${row.payload} />
          </div>`
        : null}
    </li>
  `;
}

/** Sessions/calls tree: real span entities when observed — sessions
 *  nested by their parent delegation edge, model calls and tool invocations
 *  under their session in start order, each with its honest state (running /
 *  settled with its class / settlement not observed). The settled-call feed
 *  note remains for trials without span entities. */
function SessionsTree({ trialKey, spanFold, sealTimes, terminalTimes, logRows, selectedId, onSelectEntity }) {
  const caps = capabilities.value;
  const spansCap = caps?.live_model_tool_spans;
  const hasChildren =
    spanFold.sessions.size > 0 || spanFold.modelCalls.size > 0 || spanFold.tools.size > 0;

  const stateOf = (rec) =>
    spanState(rec, spanScopeEnd(rec, spanFold.sessions, sealTimes, terminalTimes, spanFold.stopDiscarded));

  const nodeButton = (key, label, depth, rec) => {
    const state = rec ? stateOf(rec) : null;
    return html`
      <button
        type="button"
        class=${`tree-node depth-${depth}${selectedId === key ? ' selected' : ''}${state === 'running' ? ' span-running' : ''}${state === 'settlement_not_observed' ? ' span-unobserved' : ''}${state === 'bound_lost' ? ' span-bound-lost' : ''}`}
        data-span-kind=${rec?.kind ?? undefined}
        data-span-state=${state ?? undefined}
        data-span-key=${rec ? key : undefined}
        title=${rec ? key : undefined}
        onClick=${() => onSelectEntity(key)}
      >
        ${label}
      </button>
    `;
  };

  const byStartThenKey = (a, b) => {
    const sa = a.startWallNs ?? a.startedAtNs;
    const sb = b.startWallNs ?? b.startedAtNs;
    if (sa !== null && sa !== undefined && sb !== null && sb !== undefined && sa !== sb) {
      return sa - sb;
    }
    if ((sa ?? null) !== (sb ?? null)) return sa === null || sa === undefined ? 1 : -1;
    return a.key < b.key ? -1 : a.key > b.key ? 1 : 0;
  };

  const sessionLabel = (s) => {
    const base = sessionSpanLabel(s);
    const state = stateOf(s);
    if (state === 'settled') {
      const stop = stopInfo(s.stopped?.stop);
      const counts = [
        s.stopped?.modelCalls !== null && s.stopped?.modelCalls !== undefined
          ? `${s.stopped.modelCalls} ${s.stopped.modelCalls === 1 ? 'call' : 'calls'}`
          : null,
        s.stopped?.toolCalls !== null && s.stopped?.toolCalls !== undefined
          ? `${s.stopped.toolCalls} ${s.stopped.toolCalls === 1 ? 'tool' : 'tools'}`
          : null,
      ]
        .filter(Boolean)
        .join(' · ');
      return `${base} · stopped${stop ? ` (${stop.label})` : ''}${counts ? ` — ${counts}` : ''}`;
    }
    if (state === 'bound_lost') return `${base} · ended — bound no longer retained`;
    if (state === 'settlement_not_observed') return `${base} · stop not observed`;
    return `${base} · running`;
  };
  const callLabel = (c) => {
    const base = `Model call ${c.callIndex}`;
    const state = stateOf(c);
    if (state === 'settled') {
      const parts = [modelCallSettledState(c.settled)];
      const latency = formatDurationNs(c.settled?.latencyNs);
      if (latency) parts.push(latency);
      return `${base} · ${parts.join(' · ')}`;
    }
    if (state === 'bound_lost') return `${base} · ended — bound no longer retained`;
    if (state === 'settlement_not_observed') return `${base} · settlement not observed`;
    return `${base} · running`;
  };
  const toolLabel = (t) => {
    const base = t.tool ?? `invocation ${t.invocationId}`;
    const state = stateOf(t);
    if (state === 'settled') {
      const termination = toolTerminationInfo(t.settled?.termination);
      const parts = [termination.label];
      const duration = formatDurationNs(t.settled?.durationNs);
      if (duration) parts.push(duration);
      return `${base} · ${parts.join(' · ')}`;
    }
    if (state === 'bound_lost') return `${base} · ended — bound no longer retained`;
    if (state === 'settlement_not_observed') return `${base} · settlement not observed`;
    return `${base} · running`;
  };

  // Sessions nest by their parent delegation edge; a session whose parent was
  // never observed renders top-level with the edge named, never silently
  // re-rooted. A session whose START fact was never retained has unknown
  // parentage: it renders top-level as its plain id with the gap named,
  // never as "Root session" — only an observed start naming no parent is
  // root.
  const sessions = [...spanFold.sessions.values()].sort(byStartThenKey);
  const knownSessionKeys = new Set(sessions.map((s) => s.key));
  const childrenOf = new Map();
  const topSessions = [];
  for (const s of sessions) {
    const parentage = sessionParentage(s);
    const parentKey =
      parentage.kind === 'delegated' ? `session:${trialKey}/${parentage.parent}` : null;
    if (parentKey !== null && knownSessionKeys.has(parentKey)) {
      if (!childrenOf.has(parentKey)) childrenOf.set(parentKey, []);
      childrenOf.get(parentKey).push(s);
    } else {
      topSessions.push({
        session: s,
        parentMissing: parentKey !== null,
        parentUnknown: parentage.kind === 'unknown',
      });
    }
  }
  // Calls/tools under each session interleave in start order.
  const itemsUnder = (sessionKey) => {
    const items = [];
    for (const c of spanFold.modelCalls.values()) {
      if (c.sessionKey === sessionKey) items.push({ rec: c, label: callLabel(c) });
    }
    for (const t of spanFold.tools.values()) {
      if (t.sessionKey === sessionKey) items.push({ rec: t, label: toolLabel(t) });
    }
    return items.sort((a, b) => byStartThenKey(a.rec, b.rec));
  };
  const parentedKeys = new Set();
  for (const s of sessions) {
    for (const item of itemsUnder(s.key)) parentedKeys.add(item.rec.key);
  }
  // A malformed parent cycle (a broken producer, never a well-formed
  // AgentPath) would leave its members unreachable from any top-level
  // session; surface them in the unparented group instead of dropping them.
  const reachable = new Set();
  const walk = (s) => {
    if (reachable.has(s.key)) return;
    reachable.add(s.key);
    for (const child of childrenOf.get(s.key) ?? []) walk(child);
  };
  for (const { session } of topSessions) walk(session);
  const unparented = [
    ...sessions
      .filter((s) => !reachable.has(s.key))
      .map((s) => ({ rec: s, label: sessionLabel(s) })),
    ...[...spanFold.modelCalls.values()]
      .filter((c) => !parentedKeys.has(c.key))
      .map((c) => ({ rec: c, label: callLabel(c) })),
    ...[...spanFold.tools.values()]
      .filter((t) => !parentedKeys.has(t.key))
      .map((t) => ({ rec: t, label: toolLabel(t) })),
  ].sort((a, b) => byStartThenKey(a.rec, b.rec));

  const renderSession = (s, depth, parentMissing, parentUnknown) => html`
    <li key=${s.key}>
      ${nodeButton(s.key, sessionLabel(s), depth, s)}
      ${parentMissing
        ? html`<div class="tree-note">Parent session ${s.parent} not observed</div>`
        : null}
      ${parentUnknown
        ? html`<div class="tree-note">
            Parent not observed — the session's start fact was not retained; root vs delegated is unknown
          </div>`
        : null}
      ${(() => {
        const items = itemsUnder(s.key);
        const children = childrenOf.get(s.key) ?? [];
        if (items.length === 0 && children.length === 0) return null;
        return html`<ul>
          ${items.map((item) => html`<li key=${item.rec.key}>${nodeButton(item.rec.key, item.label, depth + 1, item.rec)}</li>`)}
          ${children.map((child) => renderSession(child, depth + 1, false, false))}
        </ul>`;
      })()}
    </li>
  `;

  // Coverage honesty: the live summary's settled-call total can exceed the
  // per-call entities in the bounded live window; say so rather than letting
  // the tree read as the complete call list. The numerator counts retained
  // SETTLEMENTS, never every retained call entity — an unfinished or
  // lost-settlement call is not settled coverage. The feed is equally
  // bounded: the note never promises every settlement remains.
  const liveSummary = trialLiveSummary(snapshot.value, trialKey);
  const settledTotal =
    typeof liveSummary?.settled_calls === 'number' ? liveSummary.settled_calls : null;
  const perCallSettled = countSettledModelCalls(spanFold.modelCalls);

  return html`
    <nav class="sessions-tree" aria-label="Sessions and calls">
      <h3>Sessions & calls</h3>
      <ul>
        <li>${nodeButton(trialKey, 'Trial', 0, null)}</li>
        ${hasChildren
          ? html`${topSessions.map(({ session, parentMissing, parentUnknown }) => renderSession(session, 1, parentMissing, parentUnknown))}
            ${unparented.length > 0
              ? html`<li>
                  <span class="tree-note">Unparented observations (session not observed)</span>
                  <ul>
                    ${unparented.map(
                      (item) =>
                        html`<li key=${item.rec.key}>${nodeButton(item.rec.key, item.label, 2, item.rec)}</li>`,
                    )}
                  </ul>
                </li>`
              : null}
            ${settledTotal !== null && settledTotal > perCallSettled
              ? html`<li class="tree-note">
                  Per-call detail observed for ${perCallSettled} of ${settledTotal} settled calls (bounded live window); settlements evicted from the bounded transcript feed no longer render there.
                </li>`
              : null}`
          : html`
              <li class="tree-note">
                ${spansCap && spansCap.status !== 'available'
                  ? `Live session/tool spans: ${spansCap.status}${spansCap.reason?.code ? ` (${spansCap.reason.code})` : ''}. Settled calls arrive as trial-level observations.`
                  : 'No session or tool entities observed for this trial.'}
              </li>
              ${logRows.some((r) => r.kind === 'model_call_settled')
                ? html`<li class="tree-note">Settled calls appear in arrival order in the transcript.</li>`
                : null}
            `}
      </ul>
    </nav>
  `;
}

/** Fact sheet for one folded span entity (session / model call / tool). */
function spanFacts(rec, state, scopeEnd) {
  const facts = [];
  const push = (label, value) => {
    if (value !== null && value !== undefined && value !== '') {
      facts.push({ label, value: String(value) });
    }
  };
  const stateText =
    state === 'settled'
      ? rec.kind === 'session'
        ? 'Stopped'
        : 'Settled'
      : state === 'bound_lost'
        ? `Ended — bound no longer retained (${scopeEnd?.bound ?? 'a scope end'} was observed, then discarded by retention); duration unknown, not zero`
        : state === 'settlement_not_observed'
          ? `${rec.kind === 'session' ? 'Stop' : 'Settlement'} not observed — bounded by ${scopeEnd?.bound ?? 'scope end'}${typeof scopeEnd?.atNs === 'number' ? ` at ${formatClockNs(scopeEnd.atNs)}` : ''}; duration unknown, not zero`
          : 'Running';
  if (rec.kind === 'session') {
    const parentage = sessionParentage(rec);
    push('Entity', `session ${rec.sessionId}`);
    push(
      'Parent session',
      parentage.kind === 'delegated'
        ? parentage.parent
        : parentage.kind === 'root'
          ? '(root — no delegation parent)'
          : 'not observed (start fact not retained) — unknown, never assumed root',
    );
    push('State', stateText);
    push('Started (producer)', formatClockNs(rec.startWallNs));
    push('Start observed at', formatClockNs(rec.startedAtNs));
    if (rec.stopped) {
      push('Stopped at', formatClockNs(rec.stopped.atNs));
      const stop = stopInfo(rec.stopped.stop);
      push('Stop', stop ? `${stop.label}${stop.detail ? ` — ${stop.detail}` : ''}` : 'not established');
      push('Settled model calls', rec.stopped.modelCalls);
      push('Settled tool invocations', rec.stopped.toolCalls);
    }
    push('Session UUID (join key)', rec.sessionUuid);
    return facts;
  }
  if (rec.kind === 'model_call') {
    push('Entity', `model call ${rec.sessionId}/${rec.callIndex}`);
    push('State', stateText);
    push('Started (producer)', formatClockNs(rec.startWallNs));
    push('Start observed at', formatClockNs(rec.startedAtNs));
    push(
      'First token',
      rec.firstTokenWallNs !== null
        ? `${formatClockNs(rec.firstTokenWallNs)} (producer timestamp)`
        : formatClockNs(rec.firstTokenAtNs),
    );
    if (rec.settled) {
      push('Settled at', formatClockNs(rec.settled.atNs));
      push('Outcome', modelCallSettledState(rec.settled));
      push('Latency', formatDurationNs(rec.settled.latencyNs));
      push('TTFT', formatDurationNs(rec.settled.ttftNs));
      const usage = usageInfo(rec.settled.usage);
      if (usage.state === 'reported') {
        push('Prompt tokens', usage.usage.prompt_tokens);
        push('Cached prompt', usage.usage.cached_prompt_tokens);
        push('Output tokens', usage.usage.completion_tokens);
      } else if (usage.state === 'partial') {
        push('Usage', 'partial — some provider counters missing');
      } else if (rec.settled.isIssued) {
        push('Usage', 'absent — provider reported none');
      }
      push('Record UUID (join key)', rec.settled.recordUuid);
    }
    push('Output ceiling', rec.maxOutputTokens);
    return facts;
  }
  push('Entity', `tool invocation ${rec.sessionId}/${rec.invocationId}`);
  push('Tool', rec.tool ?? 'not observed (start fact not retained)');
  push('State', stateText);
  push('Started (producer)', formatClockNs(rec.startWallNs));
  push('Start observed at', formatClockNs(rec.startedAtNs));
  if (rec.settled) {
    const termination = toolTerminationInfo(rec.settled.termination);
    push(
      'Termination',
      `${termination.label} — the invocation's own settlement; a nonzero exit is not task failure`,
    );
    push('Settled at', formatClockNs(rec.settled.atNs));
    push('Duration', formatDurationNs(rec.settled.durationNs) ?? 'not reported');
    push('Output bytes', rec.settled.outputBytes ?? 'not reported');
  }
  return facts;
}

/** Timing column: the selected span entity's fact sheet, else the selected
 *  observation row's timing facts plus usage state. */
function TimingPane({ selectedRow, selectedEntity, spanRecord, spanFold, sealTimes, terminalTimes }) {
  const payload = selectedRow?.payload ?? selectedEntity?.payload ?? {};
  const usage = usageInfo(payload.usage);
  const facts = [];
  const push = (label, value) => {
    if (value !== null && value !== undefined && value !== '') {
      facts.push({ label, value: String(value) });
    }
  };
  if (spanRecord) {
    const scopeEnd = spanScopeEnd(
      spanRecord,
      spanFold?.sessions,
      sealTimes,
      terminalTimes,
      spanFold?.stopDiscarded,
    );
    facts.push(...spanFacts(spanRecord, spanState(spanRecord, scopeEnd), scopeEnd));
  } else {
    push('Observed at', formatClockNs(selectedRow?.observedAtNs ?? selectedEntity?.observedAtNs));
    push('Latency', formatDurationNs(payload.latency_ns));
    push('TTFT', formatDurationNs(payload.time_to_first_token_ns));
    if (payload.kind === 'model_call_settled' || selectedEntity) {
      if (usage.state === 'reported') {
        push('Prompt tokens', usage.usage.prompt_tokens);
        push('Cached prompt', usage.usage.cached_prompt_tokens);
        push('Output tokens', usage.usage.completion_tokens);
      } else if (usage.state === 'partial') {
        push('Usage', 'partial — some provider counters missing');
      } else if (payload.kind === 'model_call_settled' && payload.is_issued) {
        push('Usage', 'absent — provider reported none');
      }
    }
    if (selectedRow?.journal) {
      push('Journal', `gen ${selectedRow.journal.generation} · seq ${selectedRow.journal.seq}`);
    }
    push('Authority', selectedRow?.authority ?? selectedEntity?.authority);
  }
  return html`
    <aside class="timing-pane" aria-label="Timing">
      <h3>Timing</h3>
      ${facts.length
        ? html`<dl class="fact-list">
            ${facts.map((f) => html`<div key=${f.label}><dt>${f.label}</dt><dd class="num">${f.value}</dd></div>`)}
          </dl>`
        : html`<div class="timing-empty"><span class="timing-empty-mark" aria-hidden="true">⌁</span><p>Select an event to inspect its timing.</p><span>Latency, token usage and evidence authority appear here when observed.</span></div>`}
    </aside>
  `;
}

/** The transcript tab. */
export function TranscriptTab({ trialKey }) {
  const containerRef = useRef(null);
  const suppressScroll = useRef(false);
  const wrap = useSignal(true);
  const { rows, truncated, version } = trialLog(trialKey);
  const collected = collectTrialEntities(entities.value, trialKey);
  const follow = followTranscript.value;
  const newWhilePaused = newEventsWhilePaused.value;
  const catchingUp = connection.value === 'catching_up';
  const selectedId = selection.value.eventId;

  // Span entities: fold the trial's accepted succession per entity
  // (the store's latest-per-key rows seed entities whose earlier facts the
  // bounded log evicted). The tree, the feed labels and the timing pane all
  // read this one fold.
  const spanFold = foldSpanEntities(
    rows,
    trialKey,
    [...collected.sessions, ...collected.modelCalls, ...collected.toolInvocations],
    discardedScopeBounds.value,
  );
  // The fetched trial pages and the store's retained scope-end record are
  // consulted for the terminal too — a finished, unsealed trial beyond the
  // live-row cap and the first page carries its terminal only on a fetched
  // row, and once that row evicts past the page bound only the retained
  // record still carries it (the store's generation binding keeps a
  // superseded page or record out of both). The discarded-bound marker is
  // consulted last of all: a scope end observed and then discarded by
  // retention degrades the spans to the explicit unknown state, never back
  // to running.
  const retainedScopeEnd = trialPaging.value.retainedScopeEnds?.get(trialKey) ?? null;
  const discardedScopeBound = discardedScopeBounds.value.get(trialKey) ?? null;
  const terminalBounds = trialTerminalTimes(
    rows,
    trialSnapshotTerminal(
      snapshot.value,
      trialKey,
      trialPaging.value.extraRows,
      retainedScopeEnd,
      discardedScopeBound,
    ),
  );
  // The snapshot's projected seal fact stands in when no seal observation
  // streamed to this client (a same-epoch reconnect covers the seal without
  // delivering its envelope); it bounds open native spans only.
  const sealBounds = agentStageSealTimes(
    rows,
    trialSnapshotAgentSeal(
      snapshot.value,
      trialKey,
      trialPaging.value.extraRows,
      retainedScopeEnd,
      discardedScopeBound,
    ),
  );
  const spanLabels = new Map();
  for (const s of spanFold.sessions.values()) {
    spanLabels.set(s.key, sessionSpanLabel(s));
  }
  for (const c of spanFold.modelCalls.values()) {
    spanLabels.set(c.key, `Model call ${c.sessionId}/${c.callIndex}`);
  }
  for (const t of spanFold.tools.values()) {
    spanLabels.set(
      t.key,
      `Tool ${t.sessionId}/${t.invocationId}${t.tool ? ` (${t.tool})` : ''}`,
    );
  }

  const ordinalById = new Map();
  let callOrdinal = 0;
  for (const row of rows) {
    // The arrival ordinal numbers the trial-level aggregate feed only;
    // per-call rows carry their own (session, call_index) identity.
    if (row.kind === 'model_call_settled' && row.key === trialKey) {
      callOrdinal += 1;
      ordinalById.set(row.id, callOrdinal);
    }
  }
  const latestRowId = rows.length ? rows[rows.length - 1].id : null;
  const selectedRow = rows.find((r) => r.id === selectedId) ?? null;
  // Timeline↔transcript selection reconciliation: a timeline bar or a tree
  // node selects an ENTITY key while transcript rows select their own row
  // id. Anchor an entity selection to the entity's first retained
  // observation row so the highlight and the deep-link scroll land on a real
  // row; the selection itself is never rewritten (Back and the URL keep the
  // user's entity identity).
  const anchorRowIds = entityAnchorRowIds(rows, trialKey);
  const selectedAnchorRowId =
    selectedId && !selectedRow ? (anchorRowIds.get(selectedId) ?? null) : null;
  const isRowSelected = (row) => row.id === selectedId || row.id === selectedAnchorRowId;
  const selectedSpan = selectedId
    ? (spanFold.sessions.get(selectedId) ??
      spanFold.modelCalls.get(selectedId) ??
      spanFold.tools.get(selectedId) ??
      null)
    : null;
  const selectedEntity =
    !selectedRow && !selectedSpan && selectedId
      ? (() => {
          const all = [
            ...(collected.trial ? [collected.trial] : []),
            ...collected.sessions,
            ...collected.modelCalls,
            ...collected.toolInvocations,
            ...collected.verifications,
          ];
          return all.find((r) => r.key === selectedId) ?? null;
        })()
      : null;

  const showTiming = rows.length > 0 || selectedEntity !== null || selectedSpan !== null;

  const scrollToBottom = () => {
    const el = containerRef.current;
    if (!el) return;
    suppressScroll.current = true;
    el.scrollTop = el.scrollHeight;
    suppressScroll.current = false;
  };

  // Following: keep the latest row in view as arrivals land. Never scrolls
  // while paused or off; arrivals never steal position or focus. The version
  // (not the row count) drives this: capped-length replacement arrivals keep
  // the count constant but are still new events.
  useEffect(() => {
    if (followTranscript.value === 'following') scrollToBottom();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [version]);

  // A deep-linked event wins: land on it once, and do not follow. The id is
  // marked handled only once its element exists — during catch-up the row
  // may not have arrived yet, and later batches must retry the positioning.
  // An entity selection (timeline bar, tree node) resolves to its anchor row
  // here too. Landing on anything but the latest row is reading, not
  // following — pause so later arrivals never steal the positioned row.
  const deepLinkedRef = useRef(null);
  useEffect(() => {
    if (!selectedId || deepLinkedRef.current === selectedId) return;
    const targetId = rows.some((r) => r.id === selectedId)
      ? selectedId
      : (anchorRowIds.get(selectedId) ?? selectedId);
    const el = containerRef.current?.querySelector(`[data-row-id="${CSS.escape(targetId)}"]`);
    if (!el) return;
    deepLinkedRef.current = selectedId;
    if (targetId !== latestRowId) pauseTranscriptFollow();
    suppressScroll.current = true;
    el.scrollIntoView({ block: 'center' });
    suppressScroll.current = false;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedId, version]);

  const onScroll = () => {
    if (suppressScroll.current) return;
    if (followTranscript.value !== 'following') return;
    const el = containerRef.current;
    if (!el) return;
    const distance = el.scrollHeight - el.scrollTop - el.clientHeight;
    if (distance > SCROLL_BOTTOM_TOLERANCE_PX) {
      // Scrolling away from the latest pauses following (reading wins).
      pauseTranscriptFollow();
    }
  };

  const selectEvent = (id) => {
    selection.value = { ...selection.value, eventId: id };
    pushWorkbenchUrl();
  };

  const jumpToLatest = () => {
    resumeTranscriptFollow();
    scrollToBottom();
  };

  return html`
    <div class="transcript-tab">
      ${catchingUp
        ? html`<p class="catchup" role="status">Loading earlier events…</p>`
        : null}
      <div class=${`transcript-grid${showTiming ? '' : ' is-empty'}`}>
        <${SessionsTree}
          trialKey=${trialKey}
          spanFold=${spanFold}
          sealTimes=${sealBounds}
          terminalTimes=${terminalBounds}
          logRows=${rows}
          selectedId=${selectedId}
          onSelectEntity=${selectEvent}
        />
        <div class="transcript-scroll" ref=${containerRef} onScroll=${onScroll}>
          <div class="transcript-heading"><h3>Activity</h3><span>${rows.length} observation${rows.length === 1 ? '' : 's'} in this view</span></div>
          ${truncated > 0
            ? html`<p class="muted">${truncated} earlier observations evicted from this view (bounded window).</p>`
            : null}
          ${logEvictions.value.trials > 0
            ? html`<p class="muted" role="status">
                ${logEvictions.value.trials} trial${logEvictions.value.trials === 1 ? '' : 's'}' observation
                log${logEvictions.value.trials === 1 ? '' : 's'} evicted run-wide (bounded retention) — their facts remain in the snapshot projection.
              </p>`
            : null}
          ${rows.length === 0
            ? html`<div class="transcript-empty">
                <svg viewBox="0 0 48 48" aria-hidden="true"><path d="M10 12h28M10 24h18M10 36h24" /><circle cx="36" cy="24" r="4" /></svg>
                <strong>No captured activity in this view</strong>
                <p>${capabilities.value?.live_model_tool_spans?.status === 'unavailable' || capabilities.value?.live_model_tool_spans?.status === 'unsupported'
                  ? 'This run does not provide live session or tool detail. Missing observations are not an empty conversation.'
                  : 'No observations recorded for this trial yet. Catch-up replays committed lifecycle first; provisional detail arrives as the producer emits it.'}</p>
                <button type="button" class="empty-detail-action" onClick=${() => {
                  selection.value = { ...selection.value, tab: 'metadata' };
                  pushWorkbenchUrl();
                }}>Inspect trial metadata</button>
              </div>`
            : html`<ul class="transcript-list${wrap.value ? '' : ' nowrap'}">
                ${rows.map(
                  (row) => html`<${TranscriptRow}
                    key=${row.id}
                    row=${row}
                    ordinalById=${ordinalById}
                    spanLabels=${spanLabels}
                    trialKey=${trialKey}
                    isLatest=${row.id === latestRowId}
                    isSelected=${isRowSelected(row)}
                    wrap=${wrap.value}
                    onSelect=${selectEvent}
                  />`,
                )}
              </ul>`}
        </div>
        ${showTiming ? html`<${TimingPane}
          selectedRow=${selectedRow}
          selectedEntity=${selectedEntity}
          spanRecord=${selectedSpan}
          spanFold=${spanFold}
          sealTimes=${sealBounds}
          terminalTimes=${terminalBounds}
        />` : null}
      </div>
      <div class="follow-bar">
        <button
          type="button"
          class="follow-toggle"
          data-testid="follow-transcript-toggle"
          aria-pressed=${follow === 'following'}
          onClick=${() => {
            if (follow === 'following') {
              followTranscript.value = 'off';
            } else {
              resumeTranscriptFollow();
              scrollToBottom();
            }
          }}
        >
          Follow transcript: ${follow}
        </button>
        ${follow === 'paused'
          ? html`<button type="button" class="jump-pill" onClick=${jumpToLatest}>
              ${newWhilePaused > 0 ? `${newWhilePaused} new event${newWhilePaused === 1 ? '' : 's'} · ` : ''}Jump to latest
            </button>`
          : null}
        <button
          type="button"
          class="wrap-toggle"
          aria-pressed=${!wrap.value}
          title="Default wraps transcript text near 80 characters; enable only to scroll long lines horizontally"
          onClick=${() => {
            wrap.value = !wrap.value;
          }}
        >
          ${wrap.value ? 'Horizontal scroll: off' : 'Horizontal scroll: on'}
        </button>
      </div>
    </div>
  `;
}
