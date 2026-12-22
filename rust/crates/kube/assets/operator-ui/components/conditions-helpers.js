// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const CONDITION_LABELS = {
  ConfigValid: 'Config',
  EndpointReachable: 'Endpoint',
  PreflightPassed: 'Preflight',
  ResourcesCreated: 'Resources',
  WorkersReady: 'Workers',
  BenchmarkRunning: 'Running',
  ResultsAvailable: 'Results',
};

// Condition types whose healthy value is `False`: they report the problem at
// `True`. Every other type is healthy at `True`. `Unknown` is never healthy for
// either polarity -- it means the operator has not established the fact, so it
// must stay visible.
//
// This is the single source of truth for polarity. Every count, filter, badge
// and colour below goes through `isNegativePolarity` / `isConditionHealthy`
// instead of testing `status === 'True'` directly. A bare `status !== 'True'`
// test inverts a negative-polarity condition (a healthy
// `PreflightHasWarnings=False` would count as a warning), so the badge and
// the chips would disagree about the same condition.
const NEGATIVE_POLARITY_TYPES = new Set(['failed']);

function isNegativePolarity(type) {
  const lower = (type ?? '').toLowerCase();
  // `*HasWarnings` types are negative-polarity by construction: the operator
  // sets `True` to report a warning and `False` when there is none.
  return NEGATIVE_POLARITY_TYPES.has(lower) || lower.includes('haswarnings');
}

function conditionStatus(condition) {
  return (condition.status ?? '').toLowerCase();
}

/** True only when the condition reports its own healthy state. */
export function isConditionHealthy(condition) {
  const status = conditionStatus(condition);
  if (isNegativePolarity(condition.type)) return status === 'false';
  return status === 'true';
}

export function conditionClass(condition) {
  const status = conditionStatus(condition);
  const reason = (condition.reason ?? '').toLowerCase();
  const type = (condition.type ?? '').toLowerCase();
  const negative = isNegativePolarity(type);
  const healthyStatus = negative ? 'false' : 'true';
  const unhealthyStatus = negative ? 'true' : 'false';

  if (type.includes('warning') || reason.includes('warning')) {
    // A warning condition is amber while the warning stands or while the
    // operator has not established it, and green once it has been cleared.
    return status === healthyStatus
      ? 'condition-badge--true'
      : 'condition-badge--progress';
  }
  if (status === healthyStatus) return 'condition-badge--true';
  if (reason.includes('progress') || reason.includes('waiting')) {
    return 'condition-badge--progress';
  }
  if (status === unhealthyStatus) return 'condition-badge--false';
  return 'condition-badge--unknown';
}

export function conditionLabel(type) {
  if (CONDITION_LABELS[type]) return CONDITION_LABELS[type];
  if (type === 'PreflightHasWarnings') return 'Preflight warnings';
  return type
    .replace(/Has/g, ' ')
    .replace(/([a-z0-9])([A-Z])/g, '$1 $2')
    .trim();
}

function conditionBadge(condition) {
  return {
    type: condition.type,
    message: condition.message,
    label: conditionLabel(condition.type),
    className: conditionClass(condition),
  };
}

function shouldHideCondition(condition) {
  if (isConditionHealthy(condition)) return true;
  // `Complete=False` is the complement of a terminal failure or cancellation
  // and carries no information of its own: the `Failed` condition (or the phase
  // chip) states the reason. Rendering it put a red "Complete" badge on a
  // failed job while the actual `Failed=True` condition was hidden.
  if (condition.type === 'Complete' && conditionStatus(condition) === 'false') {
    return true;
  }
  return false;
}

export function visibleConditionBadges(conditions) {
  return (conditions ?? [])
    .filter(condition => !shouldHideCondition(condition))
    .map(conditionBadge);
}

/**
 * Number of conditions the reader needs to see, using the same polarity-aware
 * classification as the badge row.
 *
 * This is the diagnostics warning count: a healthy `PreflightHasWarnings=False`
 * contributes zero, while a real `PreflightHasWarnings=True` contributes one,
 * so the badge cannot disagree with the chips about the same condition.
 */
export function visibleConditionCount(conditions) {
  let total = 0;
  for (const condition of conditions ?? []) {
    if (shouldHideCondition(condition)) continue;
    total += 1;
  }
  return total;
}

export function visibleConditionBadgeSummary(conditions, limit) {
  const badges = [];
  let total = 0;

  for (const condition of conditions ?? []) {
    if (shouldHideCondition(condition)) continue;
    total += 1;
    if (badges.length < limit) badges.push(conditionBadge(condition));
  }

  return { badges, overflow: Math.max(0, total - badges.length) };
}
