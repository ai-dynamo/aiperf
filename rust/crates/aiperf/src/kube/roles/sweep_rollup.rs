// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! `AIPerfSweep.status` rollup fields, oracle-compatible except for the
//! in-place `runs[]` metrics refresh documented below.
//!
//! The Python operator's child rollup (`child_rollup.py`,
//! `_child_phase_buckets.py`, `_child_runs.py` at
//! `ea6756d171`) publishes five externally visible status members on every
//! child phase transition:
//!
//! * `runStates` — pending/running/completed/failed/cancelled buckets derived
//!   from the child's phase (unknown phases fall back to `pending`).
//! * `lastChildEvent` — `{name, phase}` of the child whose phase changed.
//! * `currentChildRef` — the running child (lowest variation index), else the
//!   explicitly pending child (lowest variation index), else `null`.
//! * `runs[]` — one bounded, deduplicated summary row per terminal child.
//!   Unlike the oracle, which skips a row whose identity is already present,
//!   an existing row's `metrics` is also refreshed in place when a later read
//!   carries summary metrics: a child that was already terminal when its row
//!   was persisted would otherwise stay empty or stale. Row membership,
//!   order, identity, timestamps, phase, and `values` do not change. This
//!   divergence is confined to the CR `status.runs[].metrics` projection; the
//!   dashboard and CLI read `runs[].values` only, never `runs[].metrics`.
//! * `phase` — `Aggregating` once every owned child is terminal, guarded on a
//!   non-zero child total.
//!
//! These helpers are pure so the shape can be pinned without an apiserver;
//! the status-write wiring is covered by the kube-client status tests.

use serde_json::{Value, json};

/// Oracle `_RUNS_SAFETY_THRESHOLD`: stop appending past this many rows.
pub(super) const RUNS_SAFETY_THRESHOLD: usize = 1500;
/// Oracle `_STATUS_RUNS_MAX_BYTES`: keep the serialized `runs[]` under this.
pub(super) const STATUS_RUNS_MAX_BYTES: usize = 350_000;
/// Oracle `_STATUS_VARIATION_VALUES_MAX_BYTES`.
pub(super) const STATUS_VARIATION_VALUES_MAX_BYTES: usize = 256;

/// Native phase string for a child withheld by an exhausted failure policy.
pub(super) const NOT_SCHEDULED_PHASE: &str = "NotScheduled";

/// Bucket a child phase exactly as `_child_phase_buckets._PHASE_BUCKETS` does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RunBucket {
    Pending,
    Running,
    Completed,
    Failed,
    Cancelled,
}

/// Bucket one phase string. Unknown/missing phases count as `pending`, which
/// is the oracle's explicit fallback (`_tally_children`).
pub(super) fn phase_bucket(phase: &str) -> RunBucket {
    match phase.to_ascii_lowercase().as_str() {
        "succeeded" | "completed" => RunBucket::Completed,
        "failed" | "partiallyfailed" => RunBucket::Failed,
        "cancelled" => RunBucket::Cancelled,
        "profiling" | "processing" | "running" => RunBucket::Running,
        _ => RunBucket::Pending,
    }
}

/// One child as the rollup sees it.
#[derive(Clone, Debug, Default)]
pub(super) struct SweepChildView {
    pub name: String,
    pub phase: String,
    /// `aiperf.nvidia.com/variation-index`, `-1` when absent/malformed.
    pub index: i64,
    /// `aiperf.nvidia.com/trial-index`, absent when the label is missing.
    pub trial: Option<i64>,
    /// `aiperf.nvidia.com/variation-label`, empty when absent.
    pub label: String,
    /// `aiperf.nvidia.com/variation-values`, empty when absent.
    pub values: String,
    /// Whether the child CR exists. A planned child that was never created
    /// (for example a sweep cancelled before submission) still has a synthetic
    /// terminal phase, but the oracle never appends a `runs[]` row for it.
    pub exists: bool,
    pub start_time: Option<String>,
    pub completion_time: Option<String>,
    /// The child's `status.summary` (or `status.liveSummary`) object.
    pub summary: Option<Value>,
}

impl SweepChildView {
    fn is_not_scheduled(&self) -> bool {
        self.phase == NOT_SCHEDULED_PHASE
    }
}

/// Phase-bucket counts. `not_scheduled` is native-only and deliberately kept
/// out of the five oracle buckets: the oracle never materializes a withheld
/// child at all, so folding it into `pending` would misreport a terminal
/// decision as work still to come.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct RollupCounts {
    pub pending: usize,
    pub running: usize,
    pub completed: usize,
    pub failed: usize,
    pub cancelled: usize,
    pub not_scheduled: usize,
}

impl RollupCounts {
    pub(super) fn in_flight(&self) -> usize {
        self.pending + self.running
    }

    /// Only the test-only `aggregating` guard reads the accounted total.
    #[cfg(test)]
    pub(super) fn accounted(&self) -> usize {
        self.completed + self.failed + self.cancelled
    }

    #[cfg(test)]
    pub(super) fn total(&self) -> usize {
        self.in_flight() + self.accounted()
    }
}

/// Tally children into the oracle buckets.
///
/// Deliberately *not* gated on [`SweepChildView::exists`], unlike
/// [`current_child`] and [`merge_terminal_runs`]. Native differs from the
/// oracle here. The oracle's `_tally_children` buckets only the children
/// `list_namespaced_custom_object` returns, so it excludes a staging-deferred
/// child from `runStates`; it avoids a premature terminal phase with a
/// *separate* guard, `_advance_parent_phase_if_complete`, which refuses to
/// advance while `accounted < maxTotalRuns`. Native `static_sweep_status` has
/// no such guard: it resolves a terminal phase as soon as `in_flight() == 0`.
/// Gating this tally on `exists` would therefore let a sweep whose existing
/// children are all terminal resolve as `Succeeded`/`Failed`/`Cancelled` while
/// its remaining children have never been created. Keeping deferred children
/// in the count substitutes for the missing guard.
pub(super) fn tally(children: &[SweepChildView]) -> RollupCounts {
    let mut counts = RollupCounts::default();
    for child in children {
        if child.is_not_scheduled() {
            counts.not_scheduled += 1;
            continue;
        }
        match phase_bucket(&child.phase) {
            RunBucket::Pending => counts.pending += 1,
            RunBucket::Running => counts.running += 1,
            RunBucket::Completed => counts.completed += 1,
            RunBucket::Failed => counts.failed += 1,
            RunBucket::Cancelled => counts.cancelled += 1,
        }
    }
    counts
}

/// Oracle `_find_current_child`: running (lowest variation index) first, then
/// a literal `pending` child (lowest variation index), else none.
///
/// The oracle's pending filter is the literal `"pending"` phase, not the whole
/// pending bucket: `Initializing`/`Queued`/unknown phases are counted as
/// pending by `_tally_children` but are never surfaced as the current child. A
/// child missing the variation-index label sorts last (`9999`), not first.
///
/// Both passes require `exists`: `currentChildRef` is written straight into
/// `AIPerfSweep.status`, so it must never name an `AIPerfJob` the API does not
/// have. A staging-deferred static child is projected with a synthetic
/// `Pending` phase and `exists: false`; the oracle, which only ever lists
/// created children, publishes `null` for it.
pub(super) fn current_child(children: &[SweepChildView]) -> Option<&SweepChildView> {
    let sort_index = |child: &SweepChildView| {
        if child.index < 0 { 9999 } else { child.index }
    };
    let running = children
        .iter()
        .filter(|child| {
            child.exists
                && !child.is_not_scheduled()
                && phase_bucket(&child.phase) == RunBucket::Running
        })
        .min_by_key(|child| sort_index(child));
    if running.is_some() {
        return running;
    }
    children
        .iter()
        .filter(|child| {
            child.exists && !child.is_not_scheduled() && child.phase.eq_ignore_ascii_case("pending")
        })
        .min_by_key(|child| sort_index(child))
}

/// Oracle `_build_current_child_ref`: `{name, index, label}`, plus the native
/// `trial` coordinate when the child carries a trial label.
pub(super) fn current_child_ref(child: &SweepChildView) -> Value {
    let mut reference = json!({
        "name": child.name,
        "index": child.index,
        "label": child.label,
    });
    if let Some(trial) = child.trial {
        reference["trial"] = json!(trial);
    }
    reference
}

/// The most recent child event, derived from the child status timestamps.
///
/// The oracle writes the triggering child's `{name, phase}` on each rollup
/// tick. A reconcile-driven controller has no per-event hook, so it reports
/// the child whose recorded completion (or, failing that, start) timestamp is
/// latest; a sweep with no timestamped child falls back to the current child.
pub(super) fn last_child_event(children: &[SweepChildView]) -> Option<Value> {
    let latest = |field: fn(&SweepChildView) -> Option<&str>| {
        children
            .iter()
            .filter(|child| !child.is_not_scheduled())
            .filter_map(|child| {
                field(child)
                    .and_then(|raw| chrono::DateTime::parse_from_rfc3339(raw).ok())
                    .map(|at| (at, child))
            })
            .max_by_key(|(at, _)| *at)
            .map(|(_, child)| child)
    };
    let child = latest(|child| child.completion_time.as_deref())
        .or_else(|| latest(|child| child.start_time.as_deref()))
        .or_else(|| current_child(children))?;
    Some(json!({"name": child.name, "phase": child.phase}))
}

/// Oracle `_bounded_status_variation_values`: redact credential-shaped swept
/// paths, keep values under 256 bytes, otherwise replace them with a
/// truncation marker. The marker is a JSON-encoded *string*, matching the
/// oracle's `orjson.dumps(...).decode()`, so both writers agree on the type.
fn bounded_variation_values(raw: &str) -> Value {
    let raw = super::redacted_variation_values_annotation(raw);
    if raw.len() <= STATUS_VARIATION_VALUES_MAX_BYTES {
        return Value::String(raw);
    }
    let marker = json!({
        "__aiperf_truncated__": true,
        "reason": "variation values exceeded status byte limit",
        "limitBytes": STATUS_VARIATION_VALUES_MAX_BYTES,
        "originalBytes": raw.len(),
    });
    // Serializing a `Value` cannot fail; an empty string is only a defensive
    // fallback for an impossible encoder error.
    Value::String(serde_json::to_string(&marker).unwrap_or_default())
}

/// Oracle `extract_summary_metrics`: the slim metric set carried on a run row.
fn extract_summary_metrics(summary: Option<&Value>) -> Value {
    let Some(summary) = summary else {
        return json!({});
    };
    let mut out = serde_json::Map::new();
    for key in [
        "output_token_throughput",
        "request_throughput",
        "request_count",
        "error_request_count",
        "error_rate",
        "total_requests",
    ] {
        if let Some(value) = summary.get(key) {
            out.insert(key.to_owned(), value.clone());
        }
    }
    for key in ["time_to_first_token", "inter_token_latency"] {
        if let Some(stats) = summary.get(key).and_then(Value::as_object) {
            let mut slim = serde_json::Map::new();
            for percentile in ["p50", "p95", "p99"] {
                if let Some(value) = stats.get(percentile) {
                    slim.insert(percentile.to_owned(), value.clone());
                }
            }
            if !slim.is_empty() {
                out.insert(key.to_owned(), Value::Object(slim));
            }
        }
    }
    Value::Object(out)
}

/// Oracle `build_run_entry`: one slim terminal-child summary row.
pub(super) fn run_entry(child: &SweepChildView) -> Value {
    json!({
        "index": child.index,
        "label": child.label,
        "values": bounded_variation_values(&child.values),
        "phase": child.phase,
        "childName": child.name,
        "startedAt": child.start_time,
        "completedAt": child.completion_time,
        "metrics": extract_summary_metrics(child.summary.as_ref()),
    })
}

/// Locate a persisted row by `childName`, falling back to the oracle's
/// `(index, label, values)` identity.
fn run_entry_position(runs: &[Value], entry: &Value) -> Option<usize> {
    if let Some(child_name) = entry.get("childName").and_then(Value::as_str) {
        return runs
            .iter()
            .position(|run| run.get("childName").and_then(Value::as_str) == Some(child_name));
    }
    let identity = |value: &Value| {
        (
            value.get("index").cloned(),
            value.get("label").cloned(),
            value.get("values").cloned(),
        )
    };
    let entry_identity = identity(entry);
    runs.iter().position(|run| identity(run) == entry_identity)
}

/// Merge bounded, deduplicated terminal run rows into the persisted `runs[]`.
/// A summary that arrives after its child's terminal phase refreshes only the
/// existing row's metrics; it does not change the row's execution evidence.
///
/// The refresh *replaces* the row's `metrics` object with the latest
/// non-empty projection instead of unioning keys, so a summary that drops a
/// metric between reads drops it from the row too and no stale key survives.
/// A read with no summary (or an empty projection) is not a shrink signal and
/// leaves the persisted metrics alone.
///
/// Returns the merged array and whether the safety threshold or byte budget
/// was hit (`status.runsTruncated`).
pub(super) fn merge_terminal_runs(
    existing: Option<&Value>,
    children: &[SweepChildView],
) -> (Value, bool) {
    let mut runs = existing
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut truncated = false;
    // Once the row cap or byte budget blocks an append, keep scanning so a
    // later existing row still receives its late metrics.
    let mut append_blocked = false;
    // Cached compact serialization length of `runs`. The projections below
    // apply a per-row delta to it instead of re-encoding the whole array for
    // every changed row: refreshing every row of a `RUNS_SAFETY_THRESHOLD`
    // sweep at the `STATUS_RUNS_MAX_BYTES` budget would otherwise re-serialize
    // up to ~500 MB on one terminal reconcile. `serde_json` cannot fail on a
    // `Value`; the `usize::MAX` fallback keeps a hypothetical encoder failure
    // fail-closed by blocking every change.
    let mut runs_bytes = serde_json::to_vec(&runs)
        .map(|bytes| bytes.len())
        .unwrap_or(usize::MAX);
    // Deterministic order: variation index, then trial/child name.
    let mut terminal = children
        .iter()
        .filter(|child| {
            child.exists
                && !child.is_not_scheduled()
                && matches!(
                    phase_bucket(&child.phase),
                    RunBucket::Completed | RunBucket::Failed | RunBucket::Cancelled
                )
        })
        .collect::<Vec<_>>();
    terminal.sort_by(|left, right| {
        left.index
            .cmp(&right.index)
            .then_with(|| left.name.cmp(&right.name))
    });
    for child in terminal {
        let entry = run_entry(child);
        if let Some(index) = run_entry_position(&runs, &entry) {
            // Replacement, not union: see `merge_terminal_runs`.
            let Some(incoming) = entry
                .get("metrics")
                .and_then(Value::as_object)
                .filter(|metrics| !metrics.is_empty())
            else {
                continue;
            };
            let mut merged = runs[index].clone();
            if let Some(run) = merged.as_object_mut() {
                run.insert("metrics".to_owned(), Value::Object(incoming.clone()));
            }
            if merged != runs[index] {
                // The element count is unchanged, so the array's serialized
                // length moves by exactly the replaced row's delta.
                let projected = runs_bytes
                    .saturating_sub(json_bytes(&runs[index]))
                    .saturating_add(json_bytes(&merged));
                if projected > STATUS_RUNS_MAX_BYTES {
                    truncated = true;
                    continue;
                }
                runs_bytes = projected;
                runs[index] = merged;
            }
            continue;
        }
        if append_blocked {
            continue;
        }
        if runs.len() >= RUNS_SAFETY_THRESHOLD {
            truncated = true;
            append_blocked = true;
            continue;
        }
        let projected = runs_bytes.saturating_add(json_bytes(&entry));
        if projected > STATUS_RUNS_MAX_BYTES {
            truncated = true;
            append_blocked = true;
            continue;
        }
        // Compact JSON separates adjacent elements with one comma byte.
        runs_bytes = projected.saturating_add(if runs.is_empty() { 0 } else { 1 });
        runs.push(entry);
    }
    (Value::Array(runs), truncated)
}

/// Compact serialization length of one JSON value.
fn json_bytes(value: &Value) -> usize {
    serde_json::to_vec(value)
        .map(|bytes| bytes.len())
        .unwrap_or(usize::MAX)
}

/// Guarded `Aggregating` transition: every child terminal and at least one
/// child exists. Mirrors `_tally_children`'s `in_flight == 0 and total > 0`.
/// The aggregation step (`sweep_aggregate::complete`) owns the publish.
#[cfg(test)]
pub(super) fn aggregating(counts: &RollupCounts) -> bool {
    counts.in_flight() == 0 && counts.total() > 0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn child(name: &str, phase: &str, index: i64) -> SweepChildView {
        SweepChildView {
            name: name.to_owned(),
            phase: phase.to_owned(),
            index,
            exists: true,
            label: format!("label-{index}"),
            ..SweepChildView::default()
        }
    }

    #[test]
    fn unknown_and_pending_phases_bucket_as_pending() {
        assert_eq!(phase_bucket("Pending"), RunBucket::Pending);
        assert_eq!(phase_bucket("PendingSubmit"), RunBucket::Pending);
        assert_eq!(phase_bucket("Initializing"), RunBucket::Pending);
        assert_eq!(phase_bucket("Queued"), RunBucket::Pending);
        assert_eq!(phase_bucket("Running"), RunBucket::Running);
        assert_eq!(phase_bucket("Processing"), RunBucket::Running);
        assert_eq!(phase_bucket("Completed"), RunBucket::Completed);
        assert_eq!(phase_bucket("Succeeded"), RunBucket::Completed);
        assert_eq!(phase_bucket("PartiallyFailed"), RunBucket::Failed);
    }

    #[test]
    fn tally_counts_pending_separately_from_running() {
        let children = [
            child("a", "Pending", 0),
            child("b", "Initializing", 1),
            child("c", "Running", 2),
            child("d", "Completed", 3),
            child("e", "Failed", 4),
            child("f", "NotScheduled", 5),
        ];
        let counts = tally(&children);
        assert_eq!(counts.pending, 2);
        assert_eq!(counts.running, 1);
        assert_eq!(counts.completed, 1);
        assert_eq!(counts.failed, 1);
        assert_eq!(counts.not_scheduled, 1);
        assert_eq!(counts.in_flight(), 3);
        assert_eq!(counts.accounted(), 2);
        assert_eq!(counts.total(), 5);
    }

    #[test]
    fn current_child_prefers_running_then_pending_by_index() {
        let children = [
            child("pending-0", "Pending", 0),
            child("running-2", "Running", 2),
            child("running-1", "Running", 1),
        ];
        assert_eq!(
            current_child(&children).map(|c| c.name.as_str()),
            Some("running-1")
        );

        let pending_only = [child("p1", "Pending", 1), child("p0", "Pending", 0)];
        assert_eq!(
            current_child(&pending_only).map(|c| c.name.as_str()),
            Some("p0")
        );

        let terminal = [child("done", "Completed", 0)];
        assert!(current_child(&terminal).is_none());
    }

    #[test]
    fn current_child_does_not_surface_a_non_pending_pending_bucket_phase() {
        // `Initializing`/`Queued` are counted as pending by `tally`, but the
        // oracle's `_find_current_child` only surfaces a literal `pending`.
        let children = [
            child("init", "Initializing", 0),
            child("queued", "Queued", 1),
        ];
        assert!(current_child(&children).is_none());
    }

    #[test]
    fn current_child_never_surfaces_a_deferred_child_that_does_not_exist() {
        // Child 0 exists and is `Initializing`; child 1 was staging-deferred
        // and is projected as `Pending` with `exists: false`. The oracle only
        // lists created children, so it publishes `null` here — the pointer
        // must not name an `AIPerfJob` the API does not have.
        let mut deferred = child("deferred", "Pending", 1);
        deferred.exists = false;
        let children = [child("initializing", "Initializing", 0), deferred];
        assert!(current_child(&children).is_none());
    }

    #[test]
    fn current_child_still_surfaces_an_existing_pending_child() {
        let mut deferred = child("deferred", "Pending", 0);
        deferred.exists = false;
        let children = [deferred, child("created", "Pending", 1)];
        assert_eq!(
            current_child(&children).map(|c| c.name.as_str()),
            Some("created")
        );
    }

    #[test]
    fn tally_still_counts_a_deferred_child_as_pending() {
        // Deferral is outstanding work, not an absent child: `tally` must keep
        // `in_flight()` non-zero so the sweep cannot resolve a terminal phase
        // before the deferred child is submitted. Native lacks the oracle's
        // separate `accounted < maxTotalRuns` advancement guard, so this count
        // is what prevents a premature terminal phase.
        let mut deferred = child("deferred", "Pending", 1);
        deferred.exists = false;
        let children = [child("done", "Completed", 0), deferred];
        let counts = tally(&children);
        assert_eq!(counts.pending, 1);
        assert_eq!(counts.completed, 1);
        assert_eq!(counts.in_flight(), 1);
    }

    #[test]
    fn current_child_sorts_a_missing_index_last() {
        let children = [
            child("missing", "Running", -1),
            child("known", "Running", 4),
        ];
        assert_eq!(
            current_child(&children).map(|c| c.name.as_str()),
            Some("known")
        );
    }

    #[test]
    fn current_child_ref_carries_variation_label_not_child_name() {
        let mut running = child("tuning-0001-t1", "Running", 3);
        running.label = "concurrency=8".to_owned();
        assert_eq!(
            current_child_ref(&running),
            json!({"name": "tuning-0001-t1", "index": 3, "label": "concurrency=8"})
        );
    }

    #[test]
    fn last_child_event_uses_latest_completion_then_start() {
        let mut first = child("a", "Completed", 0);
        first.completion_time = Some("2026-01-01T00:00:01Z".to_owned());
        let mut second = child("b", "Completed", 1);
        second.completion_time = Some("2026-01-01T00:00:02Z".to_owned());
        assert_eq!(
            last_child_event(&[first, second]),
            Some(json!({"name": "b", "phase": "Completed"}))
        );
    }

    #[test]
    fn merge_terminal_runs_appends_dedups_and_orders() {
        let mut done = child("t-1", "Completed", 1);
        done.completion_time = Some("2026-01-01T00:00:02Z".to_owned());
        done.summary = Some(json!({
            "output_token_throughput": {"avg": 12.5},
            "request_throughput": 3.0,
            "time_to_first_token": {"p50": 1.0, "p95": 2.0, "p99": 3.0, "avg": 9.0},
            "unrelated": 1,
        }));
        let pending = child("t-2", "Pending", 2);
        let (runs, truncated) = merge_terminal_runs(None, &[done.clone(), pending]);
        assert!(!truncated);
        let runs = runs.as_array().expect("runs array");
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0]["childName"], "t-1");
        assert_eq!(
            runs[0]["metrics"]["output_token_throughput"],
            json!({"avg": 12.5})
        );
        assert_eq!(
            runs[0]["metrics"]["time_to_first_token"],
            json!({"p50": 1.0, "p95": 2.0, "p99": 3.0})
        );
        assert!(runs[0]["metrics"].get("unrelated").is_none());

        // Re-merging the same terminal child does not duplicate the row.
        let (again, _) = merge_terminal_runs(Some(&Value::Array(runs.to_vec())), &[done]);
        assert_eq!(again.as_array().map(Vec::len), Some(1));
    }

    #[test]
    fn merge_terminal_runs_enriches_an_existing_row_at_the_safety_threshold() {
        let children = (0..RUNS_SAFETY_THRESHOLD)
            .map(|index| child(&format!("t-{index}"), "Completed", index as i64))
            .collect::<Vec<_>>();
        let (initial, truncated) = merge_terminal_runs(None, &children);
        assert!(!truncated);
        assert_eq!(
            initial.as_array().map(Vec::len),
            Some(RUNS_SAFETY_THRESHOLD)
        );

        let mut enriched = children[0].clone();
        enriched.summary = Some(json!({"request_throughput": {"avg": 3.0}}));
        let (runs, truncated) = merge_terminal_runs(Some(&initial), &[enriched]);
        assert!(!truncated);
        assert_eq!(runs.as_array().map(Vec::len), Some(RUNS_SAFETY_THRESHOLD));
        assert_eq!(
            runs[0]["metrics"]["request_throughput"],
            json!({"avg": 3.0})
        );
    }

    #[test]
    fn merge_terminal_runs_keeps_refreshing_existing_rows_after_the_append_limit() {
        let seeded = (0..RUNS_SAFETY_THRESHOLD)
            .map(|index| child(&format!("t-{index}"), "Completed", index as i64))
            .collect::<Vec<_>>();
        let (initial, truncated) = merge_terminal_runs(None, &seeded);
        assert!(!truncated);
        assert_eq!(
            initial.as_array().map(Vec::len),
            Some(RUNS_SAFETY_THRESHOLD)
        );

        // The newcomer sorts before every existing row and hits the row cap, so
        // a loop that stopped there would skip the later row's late metrics.
        let mut newcomer = child("a-new", "Completed", -1);
        newcomer.summary = Some(json!({"request_throughput": {"avg": 1.0}}));
        let last = RUNS_SAFETY_THRESHOLD - 1;
        let mut late = child(&format!("t-{last}"), "Completed", last as i64);
        late.summary = Some(json!({"request_throughput": {"avg": 9.0}}));
        let (runs, truncated) = merge_terminal_runs(Some(&initial), &[newcomer, late]);
        assert!(truncated);
        assert_eq!(runs.as_array().map(Vec::len), Some(RUNS_SAFETY_THRESHOLD));
        assert_eq!(
            runs[last]["metrics"]["request_throughput"],
            json!({"avg": 9.0}),
            "the append limit must not skip a later existing row"
        );
    }

    #[test]
    fn merge_terminal_runs_replaces_metrics_instead_of_unioning_stale_keys() {
        let mut first = child("t-0", "Completed", 0);
        first.summary = Some(json!({
            "request_throughput": {"avg": 3.0},
            "time_to_first_token": {"p50": 1.0, "p95": 2.0, "p99": 3.0},
        }));
        let (initial, truncated) = merge_terminal_runs(None, &[first]);
        assert!(!truncated);
        assert!(initial[0]["metrics"]["time_to_first_token"].is_object());

        // The later read no longer reports TTFT. A union would keep the stale
        // keys and claim a metric the child no longer carries.
        let mut shrunk = child("t-0", "Completed", 0);
        shrunk.summary = Some(json!({"request_throughput": {"avg": 4.0}}));
        let (runs, truncated) = merge_terminal_runs(Some(&initial), &[shrunk]);
        assert!(!truncated);
        assert_eq!(
            runs[0]["metrics"],
            json!({"request_throughput": {"avg": 4.0}})
        );
    }

    #[test]
    fn merge_terminal_runs_keeps_metrics_when_a_later_read_has_no_summary() {
        let mut done = child("t-0", "Completed", 0);
        done.summary = Some(json!({"request_throughput": {"avg": 3.0}}));
        let (initial, truncated) = merge_terminal_runs(None, &[done]);
        assert!(!truncated);

        // An unreadable summary is not a shrink signal: it must not wipe
        // metrics an earlier read already settled.
        let (runs, truncated) =
            merge_terminal_runs(Some(&initial), &[child("t-0", "Completed", 0)]);
        assert!(!truncated);
        assert_eq!(
            runs[0]["metrics"]["request_throughput"],
            json!({"avg": 3.0})
        );
    }

    #[test]
    fn merge_terminal_runs_applies_replacements_atomically_at_the_byte_budget() {
        let original = child("t-0", "Completed", 0);
        let (initial, truncated) = merge_terminal_runs(None, std::slice::from_ref(&original));
        assert!(!truncated);

        let mut fitting = original.clone();
        fitting.summary = Some(json!({"request_throughput": {"avg": 3.0}}));
        let (fitted, truncated) = merge_terminal_runs(Some(&initial), &[fitting]);
        assert!(!truncated);
        assert!(serde_json::to_vec(&fitted).unwrap().len() <= STATUS_RUNS_MAX_BYTES);
        assert_eq!(
            fitted[0]["metrics"]["request_throughput"],
            json!({"avg": 3.0})
        );

        let mut oversized = original;
        oversized.summary = Some(json!({
            "request_throughput": {"avg": 4.0, "padding": "x".repeat(STATUS_RUNS_MAX_BYTES)}
        }));
        let (bounded, truncated) = merge_terminal_runs(Some(&fitted), &[oversized]);
        assert!(truncated);
        assert_eq!(bounded, fitted, "a rejected replacement must be atomic");
    }

    #[test]
    fn merge_terminal_runs_skips_a_child_that_was_never_created() {
        // A sweep cancelled before a planned child was submitted reports the
        // child as `Cancelled`, but no child CR exists. The oracle only builds
        // a run row from an existing child, so no phantom row may appear.
        let mut cancelled = child("t-1", "Cancelled", 0);
        cancelled.exists = false;
        let (runs, truncated) = merge_terminal_runs(None, &[cancelled]);
        assert!(!truncated);
        assert_eq!(runs.as_array().map(Vec::len), Some(0));
    }

    #[test]
    fn merge_terminal_runs_truncates_at_the_safety_threshold() {
        let children = (0..(RUNS_SAFETY_THRESHOLD + 2))
            .map(|index| child(&format!("t-{index}"), "Completed", index as i64))
            .collect::<Vec<_>>();
        let (runs, truncated) = merge_terminal_runs(None, &children);
        assert!(truncated);
        assert_eq!(runs.as_array().map(Vec::len), Some(RUNS_SAFETY_THRESHOLD));
    }

    #[test]
    fn variation_values_over_the_limit_become_a_json_string_marker() {
        let mut done = child("t-1", "Completed", 0);
        done.values = "x".repeat(STATUS_VARIATION_VALUES_MAX_BYTES + 1);
        let entry = run_entry(&done);
        let encoded = entry["values"]
            .as_str()
            .expect("the oracle truncation marker is a JSON-encoded string");
        let marker: Value = serde_json::from_str(encoded).expect("marker parses as JSON");
        assert_eq!(marker["__aiperf_truncated__"], json!(true));
        assert_eq!(
            marker["limitBytes"],
            json!(STATUS_VARIATION_VALUES_MAX_BYTES)
        );
    }

    #[test]
    fn variation_values_are_redacted_at_read_time() {
        // The adaptive fallback publishes raw `trial.parameters`; a credential
        // path must not reach `runs[]` even when it was never redacted on write.
        let mut done = child("t-1", "Completed", 0);
        done.values = r#"{"api_key":"secret-value","concurrency":8}"#.to_owned();
        let entry = run_entry(&done);
        let values = entry["values"].as_str().expect("values is a string");
        assert!(
            !values.contains("secret-value"),
            "credential-shaped variation values must be redacted: {values}"
        );
    }

    #[test]
    fn aggregating_requires_a_nonzero_child_total() {
        assert!(!aggregating(&RollupCounts::default()));
        let counts = RollupCounts {
            completed: 2,
            ..RollupCounts::default()
        };
        assert!(aggregating(&counts));
        let running = RollupCounts {
            running: 1,
            completed: 1,
            ..RollupCounts::default()
        };
        assert!(!aggregating(&running));
    }
}
