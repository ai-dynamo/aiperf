// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Dashboard state: one installed projection, plus the connection and log
 * signals the shell renders.
 *
 * The projection is the source of truth. `view` holds the `RunView` the server
 * last installed; every section signal below is a *reference* into it, so a
 * component reads the server's own rows instead of a browser-side reduction.
 * Nothing here derives a measurement: producer-supplied rates, ETAs and
 * timestamps are read as observed, and absent stays absent.
 *
 * Cursors, revisions and nanosecond timestamps stay decimal strings. They are
 * compared as strings and differenced as `BigInt`; only bounded display values
 * (a duration in seconds, a percentage) become JavaScript numbers.
 */

import { signal } from '@preact/signals';
import { fmtClock } from './format.js';
import { secondsBetween } from './timeseries.js';

/** 'disconnected' | 'connecting' | 'connected' | 'error' */
export const connection = signal('disconnected');

/** The installed projection (`RunView` or `SweepView`), or null before the first snapshot. */
export const view = signal(null);

/** The projection incarnation the installed view belongs to. */
export const identity = signal(null);

/** The projection revision fully applied, as a decimal string. */
export const cursor = signal(null);

/** Auxiliary run-scoped config, or null when the server does not publish it. */
export const config = signal(null);

/** Run-level facts (`RunMeta`), including terminal progression. */
export const run = signal(null);

/** Phase rows keyed by decimal phase index. */
export const phases = signal({});

/** Record-processing state (`RecordsRow`). */
export const records = signal(emptyRecords());

/** Metric rows keyed by catalog tag. */
export const metrics = signal({});

/** Bounded event-time series keyed by catalog tag. */
export const series = signal({});

/** Execution-unit rows keyed by worker id. */
export const workers = signal({});

/** GPU rows keyed by `endpoint#index`. */
export const gpus = signal({});

/** GPUs the producer reported but could not fit in its frame. */
export const omittedGpus = signal(0);

/** Coverage of the latest metrics observation. */
export const metricsCoverage = signal(null);

/** What the projection has observed upstream. */
export const coverage = signal(null);

/** Sweep identity and lifecycle facts (`SweepMeta`); null for a run view. */
export const sweepMeta = signal(null);

/** The sweep's declared spec facts (`SweepSpec`); null for a run view. */
export const sweepSpec = signal(null);

/** The planner's verdict; null until the producer publishes one. */
export const sweepVerdict = signal(null);

/** The host's own best observed trial, distinct from the planner's verdict. */
export const sweepHostObservedBest = signal(null);

/** Swept parameter names, in plan order. */
export const sweepParams = signal([]);

/** Trial ordering the plan declares, or null when it declares none. */
export const sweepOrder = signal(null);

/** Trials per cell the plan declares, or null when it declares none. */
export const sweepTrialsPerCell = signal(null);

/** Whether the controller declared the sweep finished. */
export const sweepFinished = signal(false);

/** The host-owned cooldown currently in force, in seconds, or null. */
export const sweepCooldown = signal(null);

/** Sweep cell rows (`CellRow`) keyed by decimal plan index. */
export const sweepCells = signal({});

/** Sweep trial rows (`TrialRow`) keyed by child identity. */
export const sweepTrials = signal({});

/** A zeroed records row, so the shell renders before the first snapshot. */
function emptyRecords() {
  return {
    success_records: 0,
    error_records: 0,
    final_requests_completed: null,
    start_ns: null,
    records_end_ns: null,
    active: false,
    complete: false,
  };
}

/**
 * Install a projection atomically.
 *
 * Called only with a fully assembled snapshot or a diff that has already been
 * validated against its base cursor, so a component never observes a
 * half-applied view.
 */
export function installView(next) {
  view.value = next;
  run.value = next?.run ?? null;
  phases.value = next?.phases ?? {};
  records.value = next?.records ?? emptyRecords();
  metrics.value = next?.metrics ?? {};
  series.value = next?.series ?? {};
  workers.value = next?.workers ?? {};
  gpus.value = next?.gpus ?? {};
  omittedGpus.value = next?.omitted_gpus ?? 0;
  metricsCoverage.value = next?.metrics_coverage ?? null;
  coverage.value = next?.coverage ?? null;
  sweepMeta.value = next?.sweep_meta ?? null;
  sweepSpec.value = next?.sweep_spec ?? null;
  sweepVerdict.value = next?.sweep_verdict ?? null;
  sweepHostObservedBest.value = next?.sweep_host_observed_best ?? null;
  sweepParams.value = next?.sweep_params ?? [];
  sweepOrder.value = next?.sweep_order ?? null;
  sweepTrialsPerCell.value = next?.sweep_trials_per_cell ?? null;
  sweepFinished.value = next?.sweep_finished ?? false;
  sweepCooldown.value = next?.sweep_cooldown_seconds ?? null;
  sweepCells.value = next?.sweep_cells ?? {};
  sweepTrials.value = next?.sweep_trials ?? {};
}

/** Bounded log: newest last, capped at MAX_LOG_ENTRIES.
 *  Each entry is { ts: 'HH:MM:SS', severity: 'info'|'warn'|'error', message, category? } */
export const logs = signal([]);

export const MAX_LOG_ENTRIES = 60;

/** Append an entry to the log. Accepts either a plain string (info) or an
 *  object with { severity, message, category }. */
export function log(entry) {
  const normalized = typeof entry === 'string'
    ? { severity: 'info', message: entry }
    : { severity: entry.severity ?? 'info', message: entry.message, category: entry.category };
  const next = [...logs.value, { ts: fmtClock(), ...normalized }];
  if (next.length > MAX_LOG_ENTRIES) next.splice(0, next.length - MAX_LOG_ENTRIES);
  logs.value = next;
}

/** Seconds elapsed for the run, from the producer's start and the reducer's
 *  most recent host clock sample. Returns null when the projection has not
 *  observed either — the browser never substitutes its own wall clock for a
 *  measurement it did not observe. */
export function elapsedSeconds(runRow = run.value) {
  return secondsBetween(runRow?.started_at_ns, runRow?.host_clock_ns);
}

/** Whether a phase row is currently executing. */
export function isPhaseActive(row) {
  return row?.state === 'started' || row?.state === 'sending_complete';
}

/**
 * Whether the installed projection is known to be incomplete.
 *
 * Coverage is reported, never assumed: a lossy upstream, a metrics
 * observation that is missing an expected worker group (or carrying a stale
 * one), or a truncated series all mean the view is missing facts it cannot
 * reconstruct. The shell says so instead of presenting a partial view as
 * complete.
 *
 * An expected-worker-group count of zero is *not* partial: it means the run
 * declares no distributed coverage to be complete about, which is the normal
 * single-process case.
 */
export function coverageIsPartial() {
  const upstream = coverage.value;
  const metricsCov = metricsCoverage.value;
  const truncatedSeries = Object.values(series.value ?? {}).some((s) => s?.truncated === true);
  const expected = metricsCov?.worker_groups_expected ?? 0;
  const metricsIncomplete = expected > 0
    && ((metricsCov.worker_groups_observed ?? 0) < expected
      || (metricsCov.stale_worker_groups?.length ?? 0) > 0);
  return Boolean(upstream?.lossy) || truncatedSeries || metricsIncomplete;
}
