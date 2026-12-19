// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export function jobCreatedTs(job) {
  const raw = job?.created ?? job?.startTime ?? job?.completionTime ?? null;
  if (!raw) return 0;
  const t = new Date(raw).getTime();
  return Number.isFinite(t) ? t : 0;
}

// A retained run whose outcome nothing recorded: artifacts are available,
// the terminal outcome is not. It is listed (with the muted Unknown badge),
// never counted as a success. Only archived rows qualify — a live CR whose
// status has no phase yet also reads `Unknown`.
export function isUnconfirmedRun(job) {
  return job?.source === 'archived' && (job?.phase ?? '').toLowerCase() === 'unknown';
}

// Why an archived row reads `Unknown`, from the row's own `phaseSource` rather
// than a canned string. `unattested` means nothing on disk attested an
// outcome; `legacy` (a stored value) means the row carries a phase that no
// provenance attests and that was never re-verified. A missing source is
// reported as unknown provenance, not asserted to be either.
export function unconfirmedReason(job) {
  if (!isUnconfirmedRun(job)) return null;
  const source = job?.phaseSource ?? job?.phase_source ?? null;
  if (source === 'unattested') {
    return 'Artifacts available; no terminal outcome was recorded';
  }
  if (source === 'legacy') {
    return 'Phase not attested by provenance; terminal outcome not re-verified';
  }
  return 'Artifacts available; terminal outcome not recorded';
}

export function isRecentJob(job) {
  const phase = (job?.phase ?? '').toLowerCase();
  return phase === 'completed' || phase === 'succeeded' || phase === 'failed' || phase === 'error'
    || phase === 'cancelled' || phase === 'canceled' || isUnconfirmedRun(job);
}

export function recentJobs(jobList, limit = 5) {
  const top = [];

  for (const job of jobList ?? []) {
    if (!isRecentJob(job)) continue;
    const item = { j: job, ts: jobCreatedTs(job) };
    const idx = top.findIndex(existing => item.ts > existing.ts);
    if (idx === -1) {
      if (top.length < limit) top.push(item);
    } else {
      top.splice(idx, 0, item);
      if (top.length > limit) top.pop();
    }
  }

  return top.map(({ j }) => j);
}

/**
 * Group jobs by model name. The key is peer-supplied, so the map has a null
 * prototype: a model named `__proto__` is an own row and one named
 * `constructor` does not collide with an inherited member.
 */
export function groupJobsByModel(jobs) {
  const groups = Object.create(null);
  for (const job of jobs) {
    const model = job.model ?? 'unknown';
    if (!groups[model]) groups[model] = [];
    groups[model].push(job);
  }
  return groups;
}

/** Per-job summary lookup keyed by peer job id; null prototype, see above. */
export function emptySummaryMap() {
  return Object.create(null);
}

/** Build the summary lookup from scatter entries, keyed by peer job id. */
export function summaryMapFromEntries(entries) {
  const map = emptySummaryMap();
  for (const e of entries) {
    map[e.job_id] = {
      throughputRps: e.request_throughput_avg ?? null,
      latencyP99Ms: e.request_latency_p99 ?? null,
      ttftMs: e.time_to_first_token_avg ?? null,
      tokenThroughput: e.output_token_throughput_avg ?? null,
    };
  }
  return map;
}

/**
 * Overlay per-job scatter summaries onto the job list. A field the job row
 * already carries wins over the summary's value.
 */
export function enrichJobsFromSummaries(jobList, summaryMap) {
  return jobList.map(j => {
    const id = j.jobId ?? j.name;
    // `summaryMap` is keyed by peer job id and built with a null prototype
    // (see `summaryMapFromEntries`), so an id like `constructor` reads nothing.
    const s = summaryMap[id];
    if (!s) return j;
    return {
      ...j,
      throughputRps: j.throughputRps ?? s.throughputRps ?? null,
      latencyP99Ms: j.latencyP99Ms ?? s.latencyP99Ms ?? null,
      ttftMs: j.ttftMs ?? s.ttftMs ?? null,
      tokenThroughput: j.outputTokenThroughputTps ?? s.tokenThroughput ?? null,
    };
  });
}
