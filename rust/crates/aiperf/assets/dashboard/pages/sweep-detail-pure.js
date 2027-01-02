// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * The operator sweep page's pure presentation helpers, ported verbatim.
 *
 * Sliced from `crates/kube/assets/operator-ui/pages/sweep-detail.js` between its
 * `aiperf:sweep-detail-pure:begin`/`:end` sentinels, with `export` added to
 * each top-level declaration so the page can compose them. The block is
 * dependency-free by contract - it references no import, no module-external
 * constant and no template - so it ports without adaptation, and the
 * operator's own presentation tests stay satisfiable against it.
 *
 * Keep it verbatim: any divergence between this copy and the operator's is a
 * presentation difference between the two pages, which is exactly what
 * porting it was meant to prevent.
 */

// aiperf:sweep-detail-pure:begin
//
// Pure presentation helpers, dependency-free BY CONTRACT: nothing in this block
// may reference an import, a constant declared elsewhere in this module, or an
// `html` template. `tests/ui/test_operator_sweep_detail_presentation.py`
// slices the block out by these sentinel comments and evaluates it in bare
// node, which is the only way to get behavioural (not source-grep) coverage of
// page-level logic -- the page itself imports browser import-map specifiers
// (`htm/preact`) that node cannot resolve, and there is no bundler in the repo.
//
// The block sits at the END of the module (function declarations hoist, so the
// component above can still call these) because
// `tests/ui/test_operator_performance_static.py` pins an allowlisted
// JSON.stringify by LINE NUMBER at `pages/sweep-detail.js:317`; inserting
// helpers above the component would shift that line and break an unrelated
// baseline.
// ---------------------------------------------------------------------------

/**
 * Adapt the sweep rollup's `status.currentChildRef` to the presentation shape
 * the caption uses, or null when no valid child reference is current.
 *
 * The native operator publishes the running child at the lowest variation
 * index (else the explicitly pending one) as `{name, index, label, trial?}`
 * and sets an explicit null once the rollup is terminal. `index` is the same
 * 0-based variation coordinate the caption names; the rollup reports `-1` when
 * the child carries no readable variation-index label, which is "unknown"
 * rather than a coordinate and must not render as a variation number. Require
 * the complete required shape: an empty object, array, or partial status must
 * not become a live variation claim.
 */
export function activeVariation(currentChildRef) {
  if (!currentChildRef || typeof currentChildRef !== 'object' || Array.isArray(currentChildRef)) {
    return null;
  }
  const { name, index, label, trial } = currentChildRef;
  if (typeof name !== 'string' || name.length === 0
    || !Number.isInteger(index) || typeof label !== 'string') {
    return null;
  }
  return {
    name,
    variationIndex: index >= 0 ? index : null,
    label,
    trial: Number.isInteger(trial) && trial >= 0 ? trial : null,
  };
}

/**
 * Caption identifying the current variation, or null when there is no current
 * child to name.
 *
 * The active child is `status.currentChildRef`, which the native sweep rollup
 * publishes as the running child at the lowest variation index (else the
 * pending one) and forces to an explicit `null` once the rollup is terminal.
 * The parent sweep phase is `Running` for both child states, so `childPhase`
 * comes from the matching `detail.children` entry (or the local projection's
 * `currentCell.phase`): pending startup says "starting", execution says
 * "running", and missing child-phase evidence stays neutral with "current".
 * An absent reference between variations stays silent.
 * `currentCell.variationIndex` is that reference's `index`; `currentCell` is the UI's
 * name for the selected variation, not a CR field (Python AIPerf's
 * `status.currentCell` has no native producer). A terminal object must not
 * render live affordances -- a stale progress claim is strictly worse than no
 * claim, because the reader cannot tell it is stale -- so the caption requires
 * both a live parent and a non-terminal child. `Aggregating` normally has no
 * active child, but its publication precedes the producer's nonterminal-child
 * recheck that can restore `Running`. During that interval only explicit active
 * child phases may render; terminal or unavailable child evidence stays silent.
 *
 * The `N/M` form is dropped as well. `currentCell.variationIndex` is a 0-based
 * IDENTIFIER (it is what names the child `<sweep>-v13`; `SweepVariation.index`
 * comes from `enumerate` in `config/sweep/expand.py:269` and from `self._iter`
 * starting at 0 in `search_planner/optuna_planner.py:225`), not a count of work
 * done. Rendering `13/22` asserts a completion ratio the numerator does not
 * measure, and is simultaneously off by one read as an ordinal. The header's
 * Variations tile already owns progress; this line owns identity, so it keeps
 * the raw index and adds what the variation is actually trying.
 */
export function currentCellCaption({ currentCell, childPhase, parentPhase, phaseMode, valuesLabel }) {
  const normalizedParentPhase = String(parentPhase ?? '').toLowerCase();
  if (phaseMode !== 'live' || !currentCell) return null;
  const normalizedPhase = String(childPhase ?? currentCell.phase ?? '').toLowerCase();
  const startingPhases = ['pending', 'queued', 'initializing'];
  const executingPhases = ['profiling', 'processing', 'running', 'aggregating'];
  const activePhases = [...startingPhases, ...executingPhases];
  if (normalizedParentPhase === 'aggregating' && !activePhases.includes(normalizedPhase)) return null;
  if (['succeeded', 'completed', 'archived', 'failed', 'partiallyfailed', 'cancelled'].includes(normalizedPhase)) {
    return null;
  }
  const idx = currentCell.variationIndex;
  const action = startingPhases.includes(normalizedPhase)
    ? 'starting'
    : executingPhases.includes(normalizedPhase)
      ? 'running'
      : 'current';
  const head = idx == null ? `${action} variation` : `${action} variation ${idx}`;
  const descriptor = valuesLabel || currentCell.label || null;
  const trial = currentCell.trial;
  return head
    + (descriptor ? ` · ${descriptor}` : '')
    + (trial != null ? ` · trial ${trial}` : '');
}

/**
 * Select the sweep surface from lifecycle evidence, not from the incidental
 * presence of a best-trial array. A planner may emit intermediate data while
 * it is still evaluating points, and that data is useful as a current leader
 * but is not a final recommendation.
 */
export function sweepPresentationModel({
  phaseMode,
  sweepType,
  hasPlannerVerdict,
  isFailed,
  isCancelled,
}) {
  if (sweepType !== 'adaptive_search') {
    return { kind: 'variations', showsPlannerVerdict: false, leaderLabel: null };
  }
  if (phaseMode === 'live') {
    return { kind: 'study', showsPlannerVerdict: false, leaderLabel: 'Current leader' };
  }
  if (phaseMode === 'terminal' && !isFailed && !isCancelled && hasPlannerVerdict) {
    return { kind: 'result', showsPlannerVerdict: true, leaderLabel: null };
  }
  return { kind: 'unavailable', showsPlannerVerdict: false, leaderLabel: null };
}

// Sweep types whose declared variation count is a CEILING, not a measurement.
// `operator/handlers/sweep/create.py:287` sets `n_variations =
// sweep.max_iterations` for `AdaptiveSearchSweep` and says so in its own
// docstring ("don't know the final variation count up front -- only an upper
// bound"). Every generator type (grid/zip/scenarios/sobol/lhs) instead gets
// `len(expand_sweep(...))`, which is exact.
const BOUNDED_VARIATION_SWEEP_TYPES = new Set(['adaptive_search']);

export function isBoundedVariationCount(sweepType) {
  return BOUNDED_VARIATION_SWEEP_TYPES.has(String(sweepType ?? ''));
}

/**
 * Presentation model for the "Variations" KPI tile.
 *
 * Two different quantities get conflated here if you are not careful:
 *   - `totalVariations` (`status.totalVariations`) is EXACT for grid-family
 *     sweeps and an UPPER BOUND for `adaptive_search` (see
 *     `BOUNDED_VARIATION_SWEEP_TYPES`).
 *   - `observedVariations` is how many distinct variation indices the children
 *     manifest actually produced -- always a measurement.
 *
 * Never render a bound as a measurement. On the converged `gemma-bo4` sweep the
 * tile read "VARIATIONS 22" with a part-filled bar next to "COMPLETED 14/14",
 * which parses as "8 runs are missing" when in fact the search deliberately
 * stopped at 14. So once a measurement exists, bounded sweeps show it and demote
 * the ceiling to the subtitle.
 *
 * The subtitle distinguishes "converged early" from "stopped early" using
 * `stopKind`, projected from the artifact's `convergence_reason` onto
 * `SweepDetailResponse.search_summary`. Only a verdict of `converged` earns the
 * stronger word; a cancelled or incomplete run keeps the neutral "stopped
 * early", and an absent verdict also keeps it. Callers that cannot supply
 * `stopKind` get the neutral wording, so the claim never outruns the evidence.
 */
export function variationsCardModel({
  sweepType,
  totalVariations,
  observedVariations,
  phaseMode,
  finishedRuns,
  plannedRuns,
  stopKind = null,
}) {
  const declared = Number(totalVariations) > 0 ? Number(totalVariations) : 0;
  const observed = Number(observedVariations) > 0 ? Number(observedVariations) : 0;
  const done = Number(finishedRuns) > 0 ? Number(finishedRuns) : 0;
  const planned = Number(plannedRuns) > 0 ? Number(plannedRuns) : 0;
  const pct = planned > 0
    ? Math.min(100, Math.round((done / planned) * 100))
    : (done > 0 ? 100 : 0);

  if (!isBoundedVariationCount(sweepType)) {
    return {
      value: declared,
      sub: null,
      progress: pct,
      title: planned > 0 ? `${done} of ${planned} planned runs have finished.` : null,
    };
  }

  const terminal = phaseMode === 'terminal';
  let sub;
  if (observed === 0) sub = declared > 0 ? `up to ${declared}` : null;
  else if (!terminal) sub = declared > 0 ? `of up to ${declared}` : null;
  else if (declared > observed) {
    const verb = stopKind === 'converged' ? 'converged' : 'stopped';
    sub = `${verb} early · limit ${declared}`;
  }
  // declared === observed does NOT imply the cap was reached. An archived
  // adaptive sweep records totalVariations as the count it actually ran, losing
  // the original maxIterations, so a run that converged at 14 below a limit of
  // 22 arrives here indistinguishable from one that exhausted 14. Saying "hit
  // limit 14" then asserts a cap that never existed, and directly contradicts a
  // planner verdict of `converged`. Trust the verdict over the arithmetic.
  else if (stopKind === 'converged') sub = 'converged';
  else sub = declared > 0 ? `hit limit ${declared}` : null;

  return {
    value: observed > 0 ? observed : declared,
    sub,
    // A determinate bar's contract is "this fraction of a known total is done".
    // An adaptive sweep has no known total, so the bar is shown only while the
    // run is live -- where "at most this much left" is genuinely useful -- and
    // dropped at terminal, where the observed count IS the total and a
    // part-filled bar would read as truncation.
    progress: terminal ? null : pct,
    title: declared > 0
      ? `Adaptive search stops when its convergence rule fires, so ${declared} `
        + 'is the configured maximum iteration count, not a target.'
        + (observed > 0 ? ` ${observed} variation${observed === 1 ? '' : 's'} ran.` : '')
      : null,
  };
}

/**
 * Attribution line for a headline KPI tile: which variation produced the peak.
 *
 * Adaptive planners label variations `search_iter_NNNN`
 * (`search_planner/optuna_planner.py:226`), so the tiles read "PEAK REQ/S 419 /
 * search_iter_0005" -- an id that answers "which cell?" but not the question the
 * tile actually poses, which is "at what setting?". `buildSweepVariations`
 * already attaches `valuesLabel` ("concurrency=309") from `status.runs[].values`
 * (`sweep-detail-helpers.js:197-205`); the winner card and variations table lead
 * with it, and these tiles were the last place still leading with the raw id.
 *
 * Progressive disclosure: the tile surface carries the meaning, and the opaque
 * planner id stays one hover away because it is the cell identity used in
 * artifact paths -- it must remain recoverable, just not lead.
 *
 * The fallback path shortens dotted dimension paths the same way
 * `formatVariationValues` does, because a grid sweep's `variation_label` is the
 * full path (`phases.profiling.concurrency=64`) and that is 31 characters into
 * a ~134px tile caption. The prefix is identical on every variation of a sweep,
 * so it carries no information the reader can act on while costing the part
 * that does. The unshortened label stays in the tooltip.
 */
export function kpiVariationAttribution(variation) {
  const idx = variation?.variation_index;
  const rawIdentity = variation?.label || (idx != null ? `v${idx}` : '');
  const identity = shortenDimensionPaths(rawIdentity);
  const meaning = variation?.valuesLabel || '';
  const text = meaning || identity || '---';
  const title = meaning && rawIdentity && meaning !== rawIdentity
    ? `${meaning} · ${rawIdentity}`
    : (text === '---' ? null : (rawIdentity || text));
  return { text, title };
}

/**
 * Reduce `a.b.c=1, d.e=2` to `c=1, e=2`.
 *
 * Only touches the part before an `=`, so a value that itself contains dots (a
 * float, a model path) is left alone.
 */
function shortenDimensionPaths(label) {
  const raw = String(label ?? '');
  if (!raw.includes('.')) return raw;
  return raw
    .split(',')
    .map(part => {
      const eq = part.indexOf('=');
      if (eq < 0) return part;
      const key = part.slice(0, eq);
      const leaf = key.trim().split('.').pop();
      if (!leaf) return part;
      return (key.startsWith(' ') ? ' ' : '') + leaf + part.slice(eq);
    })
    .join(',');
}

// Comparators as declared on `sweep.slaFilters[*].op`, rendered for humans.
// This is a PRESENTATION map only -- the feasibility verdict itself always
// comes from `isVariationFeasible` in sweep-detail-helpers.js, so the two can
// never disagree about who passes.
const SLA_OP_SYMBOLS = { lt: '<', le: '≤', gt: '>', ge: '≥' };

/**
 * The `perMetric` key a filter is evaluated against.
 *
 * The `?? 'p95'` default MUST match `isVariationFeasible`
 * (`sweep-detail-helpers.js:367`); reading a different stat here would quote an
 * observed number that had nothing to do with the verdict shown beside it.
 */
export function slaFilterMetricKey(filter) {
  const tag = filter?.metricTag ?? filter?.metric_tag;
  return tag ? `${tag}.${filter?.stat ?? 'p95'}` : null;
}

/** Render one filter as `time_to_first_token p99 < 500`. */
export function formatSlaFilter(filter) {
  const tag = filter?.metricTag ?? filter?.metric_tag;
  const symbol = SLA_OP_SYMBOLS[filter?.op];
  if (!tag || !symbol || typeof filter?.threshold !== 'number') return null;
  return `${tag} ${filter?.stat ?? 'p95'} ${symbol} ${filter.threshold}`;
}

/**
 * What, if anything, this page is entitled to say about SLA feasibility.
 *
 *   `off`         - the sweep declared no constraints. Every `feasible` flag in
 *                   the API response is then VACUOUSLY true (see
 *                   `SweepSearchSummary.sla_filter_count`,
 *                   `routers/sweeps_models.py:401-412`), so the tiles must say
 *                   nothing at all rather than advertise an SLA nobody set.
 *   `unevaluable` - constraints existed but this page cannot check them: either
 *                   `spec_summary.sla_filters` is absent (legitimately null on
 *                   archives written before the field), or a constrained metric
 *                   is not among `HEADLINE_METRICS` so no variation carries it.
 *                   The tiles then degrade to their unannotated form and SAY SO
 *                   on hover -- silently rendering the unfiltered peak while the
 *                   winner card below is feasibility-filtered is the exact
 *                   contradiction this whole model exists to remove.
 *   `active`      - constraints exist and every constrained metric is measured
 *                   on at least one variation, so a per-variation verdict is
 *                   real evidence.
 *
 * `slaFilterCount` is authoritative when present: it is what the SEARCH
 * actually applied at trial-scoring time, read from the artifact. A spec that
 * declares filters against a search that applied none did not constrain
 * anything, and calling a point "infeasible" would contradict the run's own
 * scoring. Pass null when there is no `search_summary` to consult.
 */
export function slaClaimState({ slaFilters, slaFilterCount, variations }) {
  const filters = (Array.isArray(slaFilters) ? slaFilters : [])
    .filter(f => formatSlaFilter(f) != null);
  const applied = Number(slaFilterCount);
  if (Number.isFinite(applied) && applied === 0) {
    return { state: 'off', filters: [], declaredCount: 0 };
  }
  if (filters.length === 0) {
    const declared = Number.isFinite(applied) && applied > 0 ? applied : 0;
    return declared > 0
      ? { state: 'unevaluable', filters: [], declaredCount: declared, reason: 'definitions' }
      : { state: 'off', filters: [], declaredCount: 0 };
  }
  const measurable = filters.every(f => {
    const key = slaFilterMetricKey(f);
    return (variations ?? []).some(v => Number.isFinite(v?.perMetric?.[key]?.mean));
  });
  return measurable
    ? { state: 'active', filters, declaredCount: filters.length }
    : { state: 'unevaluable', filters, declaredCount: filters.length, reason: 'unmeasured' };
}

/**
 * Annotate a headline KPI tile with the SLA regime its number belongs to.
 *
 * The tile keeps the TRUE extremum. Filtering the tiles down to feasible points
 * was the other candidate fix and was rejected: "what is the most this server
 * can do if I ignore latency" is a real engineering question, the variations
 * table directly below is itself unfiltered, and a filtered tile would have to
 * change its own semantics between sweeps depending on whether feasibility
 * happened to be checkable -- which is precisely the silent, undeclared
 * switching the defect was about. What was actually wrong was that a peak
 * belonging to a rejected operating point sat unlabelled, in a larger font,
 * beside a feasibility-filtered winner 2.2x smaller, with nothing on the page
 * saying the two numbers were answers to different questions.
 *
 * So: the number stays, and the tile states which regime it is in. An
 * infeasible peak also drops its gold "award" tone for a warning tone and names
 * the feasible alternative inline, so the two numbers cannot be read as
 * competing claims about the same question.
 *
 * @param {object} args
 * @param {object} args.claim - Output of `slaClaimState`.
 * @param {boolean|null} args.feasible - Verdict for the attributed variation,
 *   from `isVariationFeasible`; null when `claim.state` is not `active`.
 * @param {string[]} args.observedText - One pre-formatted
 *   `"time_to_first_token p99 = 18,380.0"` per constrained metric, measured on
 *   the attributed variation. The limit itself is not repeated here; the
 *   sentence already carries it.
 * @param {{valueText: string, attribution: string}|null} args.alternative -
 *   Best SLA-feasible point for this same metric, when the tile's own point is
 *   infeasible and a feasible one exists.
 * @param {string|null} args.attributionTitle - Existing hover text to extend.
 * @returns {{note: string|null, noteTone: ('bad'|'ok')|null, tone: string|null,
 *   title: string|null}}
 */
export function kpiSlaAnnotation({ claim, feasible, observedText, alternative, attributionTitle }) {
  const head = attributionTitle ? `${attributionTitle}. ` : '';
  const state = claim?.state ?? 'off';
  if (state === 'off') {
    return { note: null, noteTone: null, tone: null, title: attributionTitle ?? null };
  }
  if (state === 'unevaluable') {
    const n = claim?.declaredCount ?? 0;
    const why = claim?.reason === 'unmeasured'
      ? 'the constrained metric is not among the metrics this page collects'
      : 'this sweep record does not carry their definitions';
    return {
      note: null,
      noteTone: null,
      tone: null,
      title: head
        + `This sweep applied ${n} SLA constraint${n === 1 ? '' : 's'}, but `
        + `${why}, so this tile is NOT filtered for feasibility.`,
    };
  }
  const constraints = claim.filters.map(formatSlaFilter).join('; ');
  if (feasible === false) {
    // Scoped to "of the variations charted here" on purpose. This walks the
    // page's own per-variation means, whereas the winner card ranks the
    // planner's recorded per-trial objective values; the two are normally the
    // same number but are not the same measurement, so an unqualified "the best
    // SLA-feasible value" would be a second unlabelled headline of exactly the
    // kind this annotation exists to prevent.
    const alt = alternative
      ? ` Of the variations charted here the best SLA-feasible value is `
        + `${alternative.valueText} at ${alternative.attribution}; see the `
        + 'winner summary for the sweep\'s own verdict.'
      : ' No variation charted here satisfied the SLA on this metric.';
    return {
      note: 'breaches SLA',
      noteTone: 'bad',
      tone: 'warn',
      title: head
        + 'This is the extremum across EVERY variation, including points the '
        + `constrained search rejected. It breaches the sweep's SLA (${constraints})`
        + (observedText?.length ? `: observed ${observedText.join('; ')}.` : '.')
        + alt,
    };
  }
  return {
    note: 'meets SLA',
    noteTone: 'ok',
    tone: null,
    title: head + `Satisfies the sweep's SLA (${constraints}).`,
  };
}

/**
 * Presentation model for the non-success tile.
 *
 * `cancelled` is a distinct terminal bucket from `failed` on AIPerfSweep -- the
 * schema says so explicitly (`routers/sweeps_models.py:80-88`: "Kept separate
 * from `failed_runs` so user-cancelled children are not counted as failures").
 * The tile nonetheless summed them into one red "FAILED" number, so a sweep the
 * user cancelled on purpose reported failures it never had.
 *
 * Principle: a label is an assertion about what the number means. Cancellation
 * is an operator action, not a defect, and colouring it red invites someone to
 * go hunting for a root cause that does not exist. The failure count therefore
 * owns the tile only when there are failures; a purely cancelled sweep relabels
 * and de-escalates, and a mixed one keeps failures as the headline with
 * cancellations demoted to the subtitle. The total that finished remains
 * derivable from the Completed tile's denominator.
 */
export function nonSuccessCardModel({ failedRuns, cancelledRuns }) {
  const failed = Number(failedRuns) > 0 ? Number(failedRuns) : 0;
  const cancelled = Number(cancelledRuns) > 0 ? Number(cancelledRuns) : 0;
  if (failed === 0 && cancelled > 0) {
    return {
      label: 'Cancelled',
      value: cancelled,
      tone: 'neutral',
      sub: null,
      title: `${cancelled} run${cancelled === 1 ? ' was' : 's were'} cancelled. `
        + 'Cancellation is an operator action, not a failure.',
    };
  }
  return {
    label: 'Failed',
    value: failed,
    tone: failed > 0 ? 'bad' : 'neutral',
    sub: cancelled > 0 ? `+${cancelled} cancelled` : null,
    title: cancelled > 0
      ? `${failed} run${failed === 1 ? '' : 's'} failed; ${cancelled} `
        + `${cancelled === 1 ? 'was' : 'were'} cancelled and ${cancelled === 1 ? 'is' : 'are'} `
        + 'counted separately.'
      : null,
  };
}

/**
 * Explain the bare `live` / `archived` / `both` provenance chip in the header.
 *
 * `SweepSummary.source` (`routers/sweeps_models.py:75`) is an internal
 * discriminator that the page renders verbatim as a chip with no surrounding
 * label. `both` in particular is unreadable from the outside -- it means the
 * live CR and a persisted aggregate were merged by `sweep_union._merge`
 * (`sweep_union.py:274-310`), with the live CR authoritative for every numeric
 * counter and the archive backfilling only identity fields. Provenance belongs
 * on the page, but a reader should not have to grep the operator to decode a
 * six-letter token, so the meaning goes on hover.
 */
export function sweepSourceTitle(source) {
  switch (String(source ?? '')) {
    case 'live':
      return 'Read from the live AIPerfSweep resource in the cluster.';
    case 'archived':
      return 'Read from the persisted aggregate on the operator\'s PVC; '
        + 'the live resource is gone.';
    case 'both':
      return 'Live resource and persisted aggregate both exist. Counters come '
        + 'from the live resource; the archive supplies artifacts and any '
        + 'identity fields the live resource omits.';
    default:
      return null;
  }
}

// aiperf:sweep-detail-pure:end
