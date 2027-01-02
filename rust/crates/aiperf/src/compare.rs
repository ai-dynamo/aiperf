// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Side-by-side result comparison for `aiperf compare`.
//!
//! Both inputs are AIPerf summary exports (`profile_export_aiperf.json`). Each
//! top-level metric tag holds a flat stat object (`unit`, `avg`, percentiles,
//! `min`, `max`, `std`, `count`, `sum`); this command reads one stat per metric
//! from both files and reports the two values, their absolute delta, and the
//! percent change — except a magnitude that is not representable as a finite
//! number (an overflowed delta or ratio, reachable from two *finite* inputs),
//! which is withheld rather than printed as `inf`. A better/worse verdict comes
//! from the metric's preferred direction in the runtime catalog; the only
//! directions decided here are the four withholding policies below.
//!
//! Four things withhold the verdict even when both values are present and on a
//! common scale, because the delta is real but carries no quality signal:
//! run-load *metrics* ([`NOT_COMPARABLE_TAGS`]: durations, request counts,
//! token/energy totals, concurrency), run-load *stats*
//! ([`RUN_VOLUME_STATS`]: `sum`, `count`), workload-shape metrics that have
//! no preferred direction at all ([`NEUTRAL_COMPARISON_TAGS`]: images per
//! request, audio duration, byte/chunk counts, GPU power), and — the general
//! guarantee behind that last policy — any performance verdict when the two
//! runs' workload shape cannot be established as equivalent
//! ([`WorkloadEquivalence`]).
//!
//! # The workload-equivalence guarantee
//!
//! A better/worse verdict asserts that the *system* did better or worse on the
//! *same work*. [`NEUTRAL_COMPARISON_TAGS`] alone cannot make that assertion
//! safe: it neutralizes a fixed list of metrics while every latency and
//! throughput row still reports a verdict, so two runs that did different work
//! still print "worse (+300%)" for latency. Instead, [`run_into`] establishes
//! workload equivalence once, from the two summaries, and every
//! [`Comparison::new`] consults it: when equivalence cannot be established,
//! `Better`/`Worse` become [`Verdict::WorkloadMismatch`] or
//! [`Verdict::WorkloadUnknown`]. The gate is a property of the *pair of runs*,
//! not of any metric row, so no row can opt out of it. Observation itself is
//! bounded by [`WORKLOAD_SHAPE_TAGS`] and the declaration: a shape signal
//! outside that enumeration is not independently observed, and the declaration
//! and enumerated tags are the gate's actual inputs.
//!
//! # The run-status guarantee
//!
//! A verdict also asserts that both runs *finished and were admissible*. Each
//! summary declares its own status in envelope metadata: `was_cancelled`,
//! `is_complete`, `incomplete_reason` and `runtime_submission_invalid_reasons`
//! ([`RunHealth`]). Native-default exports carry those members at the root;
//! selected AgentX exports carry the latter three under
//! `metadata.aiperf_native`. A cancelled run, an `is_complete: false` run, a
//! run with an `incomplete_reason`, or a run whose metadata is present but
//! malformed (wrong JSON type) withholds every `Better`/`Worse` verdict as
//! [`Verdict::RunIncomplete`]; a run with a nonempty
//! `runtime_submission_invalid_reasons` withholds them as
//! [`Verdict::RunInvalid`]. Absent fields are not evidence of a problem (older
//! exports omit them) and do not withhold. As with the workload gate, values,
//! deltas and percent changes stay visible; `Same`, neutral, not-comparable,
//! unavailable and unit-mismatch rows keep their own labels. The status lines
//! name the affected side and the stated reasons. This is a native extension:
//! the Python `aiperf` has no compare command and nothing here is parity.
//!
//! # Disclosures and bounds
//!
//! A metric is compared only when both summaries carry it *and* the selected
//! stat. Everything else is named, never silently dropped: metrics present in
//! only one file, and shared metrics lacking the stat on one side
//! ([`UnmatchedMetrics`]). Metrics are objects with a string `unit`; other
//! top-level members are envelope. Text echoed from the files (tags, reasons) is
//! control-escaped, each fragment is cut to [`MAX_DISCLOSED_TEXT_BYTES`] bytes at
//! a character boundary, and each list names at most [`MAX_DISCLOSED_ITEMS`]
//! entries followed by an exact `+N more` count. These bound display of
//! hand-editable input only; they never change which rows are compared.
//!
//! Exit behavior is unchanged: withheld verdicts and disclosures still exit 0,
//! and only unreadable/invalid inputs or no comparable row fail. Whether a
//! cancelled/incomplete/invalid pair should exit nonzero is a product-review
//! decision, deliberately not made here.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use serde_json::Value;

use aiperf_core::model::metrics::catalog::plot_direction_for;
use aiperf_core::model::metrics::{CATALOG, PlotMetricDirection};
use aiperf_core::model::report::aggregate_output::SummaryStat;

use crate::MAX_SUMMARY_EXPORT_BYTES;

/// Stat compared by default. `avg` is the scalar summary present for every metric
/// shape (scalar and counter metrics carry their single value under `avg`).
const DEFAULT_STAT: &str = "avg";

/// Summary export filename resolved inside a run artifact directory.
const SUMMARY_EXPORT_NAME: &str = "profile_export_aiperf.json";

/// Run `aiperf compare <file_a> <file_b> [--stat <avg|min|max|sum|std|p50|...>]`.
///
/// The two inputs are AIPerf summary exports or run artifact directories (the
/// export is resolved inside them); the named stat is diffed for every
/// metric present in both. A metric that is absent from one file, or that
/// does not carry the selected stat at all, is skipped from the table but named
/// in a trailing `Not compared:` line (see [`UnmatchedMetrics`]). A metric that carries
/// the stat as a *present* non-finite value — the export writes those as JSON
/// `null` (`genai_perf.rs`: "Present non-finite values are JSON null … absent
/// values remain omitted") — is reported as unavailable rather than silently
/// dropped, because the artifact explicitly says the metric exists.
pub fn run(args: &[String]) -> anyhow::Result<i32> {
    let mut stdout = std::io::stdout().lock();
    run_into(
        args,
        &mut stdout,
        aiperf_core::terminal::color::stdout_color_enabled(),
    )
}

/// [`run`] against a caller-owned sink, so the rendered table is exactly
/// assertable in tests instead of only observable on the process stdout.
fn run_into(args: &[String], sink: &mut impl Write, color: bool) -> anyhow::Result<i32> {
    let Some(args) = crate::command_line::parse_canonical::<
        crate::canonical_options::commands::CanonicalCompareArgs,
    >("aiperf compare", args)?
    else {
        return Ok(0);
    };
    let files = args.files;
    let stat = args.stat.unwrap_or_else(|| DEFAULT_STAT.to_owned());

    if files.len() != 2 {
        return Err(aiperf_core::terminal::output::usage_error(format!(
            "compare requires exactly two result files or run directories, got {}",
            files.len()
        )));
    }

    let files: Vec<PathBuf> = files
        .iter()
        .map(|path| resolve_summary_path(path))
        .collect::<anyhow::Result<_>>()?;

    for file in &files {
        if !file.exists() {
            anyhow::bail!("Result file not found: {}", file.display());
        }
    }

    let summary_a = read_summary(&files[0])?;
    let summary_b = read_summary(&files[1])?;
    let metrics_a = collect_stats(&summary_a, &stat);
    let metrics_b = collect_stats(&summary_b, &stat);
    let direction = direction_by_tag();
    // Established once for the pair: a performance verdict is admissible only
    // when both runs did the same work (see `WorkloadEquivalence`).
    let workload = workload_equivalence(
        &WorkloadShape::from_summary(&summary_a),
        &WorkloadShape::from_summary(&summary_b),
    );

    let health = [
        RunHealth::from_summary(&summary_a),
        RunHealth::from_summary(&summary_b),
    ];
    let run = run_admissibility(&health);

    // Shared metrics only, in catalog-agnostic alphabetical order.
    let mut rows: Vec<Comparison> = Vec::new();
    for (tag, left) in &metrics_a {
        let Some(right) = metrics_b.get(tag) else {
            continue;
        };
        rows.push(Comparison::new(
            tag.clone(),
            left.unit.clone(),
            &right.unit,
            left.value,
            right.value,
            RowPolicy {
                stat: &stat,
                direction: direction.get(tag.as_str()).copied(),
                workload,
                run,
            },
        ));
    }

    if rows.is_empty() {
        // Two different situations reach here, and conflating them tells the
        // user something false about their inputs. Either the files really
        // share no metric, or they share metrics but none of them carries the
        // requested stat (`--stat p99` against two summary-level exports).
        // The second case is by far the more common one, and reporting it as
        // "no metrics are shared" reads as "these files are incompatible".
        let tags_a = metric_tags(&summary_a);
        let tags_b = metric_tags(&summary_b);
        let shared = tags_a.intersection(&tags_b).count();
        if shared == 0 {
            anyhow::bail!(
                "no metrics are shared between {} and {}",
                files[0].display(),
                files[1].display()
            );
        }
        anyhow::bail!(
            "none of the {shared} metrics shared by {} and {} carries the {stat:?} stat; \
             pass --stat with a stat a summary export can write ({})",
            files[0].display(),
            files[1].display(),
            SummaryStat::ALL.map(SummaryStat::as_str).join(", ")
        );
    }

    let unmatched = UnmatchedMetrics::between(&summary_a, &summary_b, &metrics_a, &metrics_b);
    let disclosures = disclosure_lines(&stat, &health, &rows, &unmatched);
    print_report(
        [&files[0], &files[1]],
        &stat,
        &rows,
        workload,
        &disclosures,
        color,
        sink,
    )?;
    Ok(0)
}

/// A metric's unit and the selected stat value from one summary. A `None`
/// `value` means the stat is *present but unavailable*: the summary carries
/// the key as JSON `null`, which is how the export represents a non-finite
/// metric value, so the metric exists and must not be treated as absent.
struct Stat {
    unit: String,
    value: Option<f64>,
}

/// Resolve a compare input to the summary export file: a directory input
/// selects the `profile_export_aiperf.json` inside it, so run artifact
/// directories compare directly.
fn resolve_summary_path(path: &Path) -> anyhow::Result<PathBuf> {
    if !path.is_dir() {
        return Ok(path.to_path_buf());
    }
    let candidate = path.join(SUMMARY_EXPORT_NAME);
    if candidate.is_file() {
        return Ok(candidate);
    }
    anyhow::bail!(
        "{} is a directory without a {SUMMARY_EXPORT_NAME}; pass the summary export file directly",
        path.display()
    )
}

/// Read a summary export and return its parsed root object. When the file holds
/// several concatenated records (a JSONL stream), the last record wins, matching
/// the convention that the final record is the finalized run.
///
/// The read is byte-capped at [`MAX_SUMMARY_EXPORT_BYTES`] but accepts any file
/// type, so `aiperf compare <(cmd) <(cmd)` keeps working. This reporting budget
/// includes the projected-config allowance, but is not a producer-side ceiling.
fn read_summary(path: &Path) -> anyhow::Result<Value> {
    read_summary_with_limit(path, MAX_SUMMARY_EXPORT_BYTES)
}

/// [`read_summary`] with an explicit cap, so the refusal is testable without
/// writing a multi-megabyte fixture.
fn read_summary_with_limit(path: &Path, limit: u64) -> anyhow::Result<Value> {
    let bytes =
        aiperf_core::fsio::artifact_file::read_stream_bounded(path, limit).map_err(|e| {
            anyhow::anyhow!(
                "failed to read summary export {}: {e}; expected profile_export_aiperf.json \
             (or a run directory containing it)",
                path.display()
            )
        })?;
    // Match `read_to_string`'s invalid-UTF-8 diagnostic exactly.
    let text = String::from_utf8(bytes).map_err(|_| {
        anyhow::anyhow!(
            "failed to read {}: {}",
            path.display(),
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "stream did not contain valid UTF-8"
            )
        )
    })?;
    let mut last: Option<Value> = None;
    for record in serde_json::Deserializer::from_str(&text).into_iter::<Value>() {
        last = Some(
            record.map_err(|e| anyhow::anyhow!("bad result JSON in {}: {e}", path.display()))?,
        );
    }
    last.ok_or_else(|| anyhow::anyhow!("{} contained no JSON record", path.display()))
}

/// Pull the requested stat for every metric tag in a summary. A top-level key
/// is a metric when its value is an object with a string `unit` and the
/// requested `stat` key is present; envelope keys (`schema_version`,
/// `error_summary`, …) lack that shape and drop out.
///
/// A present `null` (or any other non-finite/non-numeric value) is recorded as
/// an unavailable value rather than dropped: the export writes a non-finite
/// metric value as JSON `null` and omits only genuinely absent stats, so
/// conflating the two would hide a metric the artifact reports.
fn collect_stats(summary: &Value, stat: &str) -> BTreeMap<String, Stat> {
    let mut out = BTreeMap::new();
    let Some(object) = summary.as_object() else {
        return out;
    };
    for (tag, value) in object {
        let Some(entry) = value.as_object() else {
            continue;
        };
        let Some(unit) = entry.get("unit").and_then(Value::as_str) else {
            continue;
        };
        // The metric participates for this stat only when the key is present.
        // A present `null` is present-but-non-finite, not absent.
        let Some(raw) = entry.get(stat) else {
            continue;
        };
        out.insert(
            tag.clone(),
            Stat {
                unit: unit.to_owned(),
                value: raw.as_f64().filter(|v| v.is_finite()),
            },
        );
    }
    out
}

/// Whether a value has the object-with-string-`unit` shape of a summary metric.
fn is_metric_shaped(value: &Value) -> bool {
    value
        .as_object()
        .and_then(|entry| entry.get("unit"))
        .and_then(Value::as_str)
        .is_some()
}

/// Every metric tag a summary declares, independent of which stat is selected.
///
/// A top-level key is a metric when its value is an object carrying a string
/// `unit` — the same shape [`collect_stats`] keys on, minus the stat filter.
/// This is what lets the empty-row error distinguish "these files share no
/// metric" from "they share metrics, but none carries the requested stat".
fn metric_tags(summary: &Value) -> BTreeSet<&str> {
    let Some(object) = summary.as_object() else {
        return BTreeSet::new();
    };
    object
        .iter()
        .filter(|(_, value)| is_metric_shaped(value))
        .map(|(tag, _)| tag.as_str())
        .collect()
}

/// Longest fragment, in bytes, of file-supplied text echoed in a disclosure
/// line. Cuts at a character boundary and marks the cut. This bounds terminal
/// output for hand-edited or hostile input; it never affects comparison.
const MAX_DISCLOSED_TEXT_BYTES: usize = 256;

/// Most entries named per disclosure list; the remainder is counted exactly.
const MAX_DISCLOSED_ITEMS: usize = 64;

/// Control-escape and length-bound one fragment of file-supplied text.
fn disclosed_text(text: &str) -> String {
    let mut end = text.len().min(MAX_DISCLOSED_TEXT_BYTES);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    let mut out = crate::tui::text::escape_control(&text[..end]);
    if end < text.len() {
        out.push_str("[truncated]");
    }
    out
}

/// Join at most [`MAX_DISCLOSED_ITEMS`] fragments, each escaped and bounded,
/// and state exactly how many were left unnamed.
fn disclosed_list<'a>(items: impl IntoIterator<Item = &'a str>, separator: &str) -> String {
    let items: Vec<&str> = items.into_iter().collect();
    let mut out = items
        .iter()
        .take(MAX_DISCLOSED_ITEMS)
        .map(|item| disclosed_text(item))
        .collect::<Vec<_>>()
        .join(separator);
    if items.len() > MAX_DISCLOSED_ITEMS {
        out.push_str(&format!(" (+{} more)", items.len() - MAX_DISCLOSED_ITEMS));
    }
    out
}

/// Run-status facts one summary declares about itself.
///
/// Absent members say nothing (older exports omit them). A member that is
/// present with an unexpected JSON type is recorded in `malformed`: the status
/// then cannot be verified, which fails closed like an incomplete run.
#[derive(Debug, Default, PartialEq, Eq)]
struct RunHealth {
    /// `was_cancelled: true`.
    was_cancelled: bool,
    /// `is_complete: false`.
    is_complete_false: bool,
    /// A string `incomplete_reason` (present and non-null).
    incomplete_reason: Option<String>,
    /// Entries of a nonempty `runtime_submission_invalid_reasons` array;
    /// non-string entries are kept as their JSON text.
    invalid_reasons: Vec<String>,
    /// Status members with an unexpected JSON type or conflicting locations.
    malformed: Vec<&'static str>,
}

impl RunHealth {
    fn from_summary(summary: &Value) -> Self {
        let mut health = Self::default();
        let Some(root) = summary.as_object() else {
            return health;
        };
        let native = match root.get("metadata") {
            None => None,
            Some(Value::Object(metadata)) => metadata.get("aiperf_native"),
            Some(_) => {
                health.malformed.push("metadata");
                None
            }
        };
        let preserves_selected_metrics = native
            .and_then(Value::as_object)
            .and_then(|native| native.get("profile_artifact_contract"))
            .and_then(Value::as_str)
            == Some("agentx-1.0.12");
        health.read_fields(root, preserves_selected_metrics);
        match native {
            None => {}
            Some(Value::Object(native)) => health.read_fields(native, false),
            Some(_) => health.malformed.push("metadata.aiperf_native"),
        }
        health
    }

    /// Merge one status location. Native-default exports use the root; selected
    /// AgentX exports use `metadata.aiperf_native`. Positively identified
    /// `agentx-1.0.12` exports can retain same-named custom metrics at the root,
    /// which are not status. If a
    /// hand-edited summary supplies both status locations, any cancellation or
    /// incompleteness wins, invalid reasons accumulate, and conflicting
    /// incomplete reasons are unverifiable.
    fn read_fields(
        &mut self,
        fields: &serde_json::Map<String, Value>,
        preserve_root_metrics: bool,
    ) {
        match fields.get("was_cancelled") {
            None => {}
            Some(Value::Bool(cancelled)) => self.was_cancelled |= cancelled,
            Some(_) => self.malformed.push("was_cancelled"),
        }
        match fields.get("is_complete") {
            Some(value) if preserve_root_metrics && is_metric_shaped(value) => {}
            None => {}
            Some(Value::Bool(complete)) => self.is_complete_false |= !complete,
            Some(_) => self.malformed.push("is_complete"),
        }
        match fields.get("incomplete_reason") {
            Some(value) if preserve_root_metrics && is_metric_shaped(value) => {}
            None | Some(Value::Null) => {}
            Some(Value::String(reason)) => {
                if let Some(existing) = &self.incomplete_reason {
                    if existing != reason
                        && !self.malformed.contains(&"conflicting incomplete_reason")
                    {
                        self.malformed.push("conflicting incomplete_reason");
                    }
                } else {
                    self.incomplete_reason = Some(reason.clone());
                }
            }
            Some(_) => self.malformed.push("incomplete_reason"),
        }
        match fields.get("runtime_submission_invalid_reasons") {
            Some(value) if preserve_root_metrics && is_metric_shaped(value) => {}
            None | Some(Value::Null) => {}
            Some(Value::Array(reasons)) => {
                self.invalid_reasons
                    .extend(reasons.iter().map(|reason| match reason {
                        Value::String(text) => text.clone(),
                        other => other.to_string(),
                    }));
            }
            Some(_) => self.malformed.push("runtime_submission_invalid_reasons"),
        }
    }

    /// Whether the run did not demonstrably finish: cancelled, explicitly
    /// incomplete, carrying an incomplete reason, or unverifiable.
    fn is_incomplete(&self) -> bool {
        self.was_cancelled
            || self.is_complete_false
            || self.incomplete_reason.is_some()
            || !self.malformed.is_empty()
    }

    /// Whether the run declares runtime submission-invalid reasons.
    fn is_invalid(&self) -> bool {
        !self.invalid_reasons.is_empty()
    }

    /// Human-readable status facts, empty for a clean or silent summary.
    fn describe(&self) -> Vec<String> {
        let mut facts = Vec::new();
        if self.was_cancelled {
            facts.push("cancelled (was_cancelled: true)".to_owned());
        }
        if self.is_complete_false {
            facts.push("incomplete (is_complete: false)".to_owned());
        }
        if let Some(reason) = &self.incomplete_reason {
            facts.push(format!("incomplete_reason: \"{}\"", disclosed_text(reason)));
        }
        if !self.malformed.is_empty() {
            facts.push(format!(
                "status unverifiable: malformed {}",
                self.malformed.join(", ")
            ));
        }
        if self.is_invalid() {
            facts.push(format!(
                "runtime_submission_invalid_reasons: {}",
                disclosed_list(self.invalid_reasons.iter().map(String::as_str), "; ")
            ));
        }
        facts
    }
}

/// Whether the two runs' declared status admits a performance verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RunAdmissibility {
    /// Neither summary declares a problem.
    Admissible,
    /// At least one run was cancelled, is incomplete, or its status metadata is
    /// malformed. Outranks [`Self::Invalid`] when both apply.
    Incomplete,
    /// At least one run declares `runtime_submission_invalid_reasons`.
    Invalid,
}

fn run_admissibility(health: &[RunHealth; 2]) -> RunAdmissibility {
    if health.iter().any(RunHealth::is_incomplete) {
        RunAdmissibility::Incomplete
    } else if health.iter().any(RunHealth::is_invalid) {
        RunAdmissibility::Invalid
    } else {
        RunAdmissibility::Admissible
    }
}

/// Metrics that exist in the inputs but could not be compared.
#[derive(Debug, Default, PartialEq, Eq)]
struct UnmatchedMetrics {
    /// Metric tags only summary A declares.
    only_a: Vec<String>,
    /// Metric tags only summary B declares.
    only_b: Vec<String>,
    /// Shared metric tags whose summary A lacks the selected stat.
    stat_missing_a: Vec<String>,
    /// Shared metric tags whose summary B lacks the selected stat.
    stat_missing_b: Vec<String>,
}

impl UnmatchedMetrics {
    fn between(
        summary_a: &Value,
        summary_b: &Value,
        stats_a: &BTreeMap<String, Stat>,
        stats_b: &BTreeMap<String, Stat>,
    ) -> Self {
        let tags_a = metric_tags(summary_a);
        let tags_b = metric_tags(summary_b);
        let mut unmatched = Self::default();
        for tag in tags_a.union(&tags_b) {
            match (tags_a.contains(tag), tags_b.contains(tag)) {
                (true, false) => unmatched.only_a.push((*tag).to_owned()),
                (false, true) => unmatched.only_b.push((*tag).to_owned()),
                _ => {
                    if !stats_a.contains_key(*tag) {
                        unmatched.stat_missing_a.push((*tag).to_owned());
                    }
                    if !stats_b.contains_key(*tag) {
                        unmatched.stat_missing_b.push((*tag).to_owned());
                    }
                }
            }
        }
        unmatched
    }
}

/// Every line printed after the table that is not the workload note: per-side
/// run status, whether run status withheld a verdict, and the unmatched
/// metrics. Empty when there is nothing to disclose, so a clean pair renders
/// exactly as before.
fn disclosure_lines(
    stat: &str,
    health: &[RunHealth; 2],
    rows: &[Comparison],
    unmatched: &UnmatchedMetrics,
) -> Vec<String> {
    let mut lines = Vec::new();
    for (side, run) in ["A", "B"].into_iter().zip(health) {
        let facts = run.describe();
        if !facts.is_empty() {
            lines.push(format!("Run status {side}: {}.", facts.join("; ")));
        }
    }
    if rows
        .iter()
        .any(|row| matches!(row.verdict, Verdict::RunIncomplete | Verdict::RunInvalid))
    {
        lines.push(
            "Performance verdicts withheld: a run was cancelled, incomplete, \
             unverifiable or declares runtime submission-invalid reasons. Numeric \
             deltas remain available."
                .to_owned(),
        );
    }
    let stat_display = crate::tui::text::escape_control(stat);
    for (label, tags) in [
        ("Not compared: metrics only in A", &unmatched.only_a),
        ("Not compared: metrics only in B", &unmatched.only_b),
    ] {
        if !tags.is_empty() {
            lines.push(format!(
                "{label}: {}.",
                disclosed_list(tags.iter().map(String::as_str), ", ")
            ));
        }
    }
    for (side, tags) in [
        ("A", &unmatched.stat_missing_a),
        ("B", &unmatched.stat_missing_b),
    ] {
        if !tags.is_empty() {
            lines.push(format!(
                "Not compared: shared metrics lacking the \"{stat_display}\" stat in {side}: {}.",
                disclosed_list(tags.iter().map(String::as_str), ", ")
            ));
        }
    }
    lines
}

/// Comparison-direction lookup keyed by the metric's summary spelling.
///
/// The catalog direction is the default. Metrics in
/// [`NEUTRAL_COMPARISON_TAGS`] are overridden to
/// [`PlotMetricDirection::Neutral`] here — and only here — because "no
/// preferred direction" is a *comparison* judgment about a workload metric, not
/// a change to the metric's catalog definition. The catalog's
/// `larger_is_better` flag also drives SLO thresholds
/// (`SloThreshold::from_display`) and plot direction, so giving these metrics a
/// neutral catalog direction would silently change threshold pass/fail
/// semantics for them. This map is consumed only by [`run_into`].
fn direction_by_tag() -> BTreeMap<&'static str, PlotMetricDirection> {
    let mut directions: BTreeMap<&'static str, PlotMetricDirection> = CATALOG
        .iter()
        .map(|spec| (spec.tag.as_str(), plot_direction_for(&spec.def)))
        .collect();
    for &tag in NEUTRAL_COMPARISON_TAGS {
        directions.insert(tag, PlotMetricDirection::Neutral);
    }
    directions
}

/// Metrics whose value reports the *shape of the work the run was asked to do*
/// — the request content — rather than the system's performance on it.
///
/// This is **evidence**, not a policy list. It is deliberately not the
/// mechanism that withholds a verdict: [`NEUTRAL_COMPARISON_TAGS`] neutralizes
/// individual rows, and a fixed list of those is always incomplete. Here the
/// values are folded into [`WorkloadShape`]; a disagreement makes the *whole
/// comparison* ineligible for a performance verdict. Coverage is exactly this enumeration plus the
/// declaration: a shape signal outside it is not observed, so the gate must not
/// be described as catching every possible workload metric.
///
/// Only *semantic* input shape is listed — quantities the dataset fixes, which
/// cannot change with the endpoint or tokenizer under comparison. Deliberately
/// excluded:
///
/// - token-derived shape (`input_sequence_length`, `usage_tool_use_prompt_tokens`):
///   the same text tokenizes differently across models, so a cross-model
///   comparison would be withheld for a tokenizer difference rather than a
///   workload difference. `input_sequence_length` instead carries no preferred
///   direction at all (see [`NEUTRAL_COMPARISON_TAGS`]);
/// - transport volume (`http_req_data_sent`, `http_req_chunks_sent`): includes
///   request headers, so two different endpoints differ without doing different
///   work;
/// - output shape (`output_sequence_length`, `output_token_count`, …): the
///   system's result, and the declared workload already pins it when a run
///   declares one.
const WORKLOAD_SHAPE_TAGS: &[&str] = &["audio_duration", "num_images"];

/// The work a run performed, as its summary export declares and observes it.
///
/// The export declares the workload in `input_config`: the native contract
/// carries `datasets` (dataset type, prompt ISL/OSL, file path, …), and older
/// exports carry the legacy `input` block. It reports the observed request
/// shape in [`WORKLOAD_SHAPE_TAGS`]. Both are captured so
/// [`workload_equivalence`] can decide whether two runs did the same work.
#[derive(Debug)]
struct WorkloadShape<'a> {
    /// Normalized declaration (`input_config.datasets`, else the legacy
    /// `input_config.input` translated into that shape), or `None` when the
    /// summary declares no workload.
    ///
    /// Native declarations borrow the summary, including corpus-sized inline
    /// records. Only the small legacy synthetic projection needs ownership.
    /// Dataset order is significant; object key order is not.
    declared: Option<Cow<'a, Value>>,
    /// Whether [`Self::declared`] binds every file-backed dataset to the
    /// content that was loaded. `false` means the declaration names a path but
    /// says nothing about the bytes behind it, so equal declarations do not
    /// establish equal work. Only nonempty inline records currently bind a
    /// file dataset: the exporter has no path-content digest contract.
    content_bound: bool,
    /// Cross-generation differences can reflect sparse/defaulted export views,
    /// not different work. Unresolved legacy differences remain unknown.
    is_legacy: bool,
    /// Observed request-shape means and whether the export certifies a constant
    /// shape. A sampled mean alone cannot establish a workload difference.
    observed: BTreeMap<String, ObservedShape>,
}

/// An observed mean is constant evidence only when the export's dispersion
/// and the declared generation policy do not contradict that interpretation.
#[derive(Debug)]
struct ObservedShape {
    mean: Option<f64>,
    is_constant: bool,
}

impl<'a> WorkloadShape<'a> {
    /// Extract the workload shape a summary export declares and observes.
    fn from_summary(summary: &'a Value) -> Self {
        let declared = summary.get("input_config").and_then(normalize_declaration);
        let content_bound = declared
            .as_deref()
            .is_some_and(declaration_is_content_bound);
        let mut observed = BTreeMap::new();
        for &tag in WORKLOAD_SHAPE_TAGS {
            let Some(entry) = summary.get(tag).and_then(Value::as_object) else {
                continue;
            };
            let Some(raw) = entry.get("avg") else {
                continue;
            };
            let mean = raw.as_f64().filter(|value| value.is_finite());
            // A one-request sample has std == 0 even when its authored audio
            // length distribution varies. Sample dispersion cannot overrule it.
            let has_declared_variation = tag == "audio_duration"
                && declared
                    .as_deref()
                    .and_then(Value::as_array)
                    .is_some_and(|datasets| datasets.iter().any(audio_length_declares_variation));
            let is_constant = !has_declared_variation
                && entry.get("std").and_then(Value::as_f64) == Some(0.0)
                && ["min", "max"]
                    .iter()
                    .all(|key| entry.get(*key).is_none_or(|value| value.as_f64() == mean));
            observed.insert(tag.to_owned(), ObservedShape { mean, is_constant });
        }
        Self {
            declared,
            content_bound,
            is_legacy: summary
                .get("input_config")
                .is_some_and(|config| config.get("datasets").is_none_or(Value::is_null)),
            observed,
        }
    }
}

/// Whether a dataset's authored audio length distribution can vary between
/// samples.
///
/// `stddev` is only the normal-distribution spelling. The accepted model also
/// has log-normal (`median`), multimodal (`peaks`) and empirical (`points`)
/// forms that are stochastic without a `stddev` member, so a one-request
/// sample's `std: 0` cannot be read as a fixed shape for them. `min`/`max` are
/// clamps, not variation: a materialized zero-`stddev` normal stays constant.
fn audio_length_declares_variation(dataset: &Value) -> bool {
    let Some(length) = dataset.pointer("/audio/length").and_then(Value::as_object) else {
        return false;
    };
    if length
        .get("stddev")
        .and_then(Value::as_f64)
        .is_some_and(|stddev| stddev != 0.0)
    {
        return true;
    }
    ["median", "peaks", "points"]
        .iter()
        .any(|member| length.get(*member).is_some_and(|value| !value.is_null()))
}

/// The semantic workload declaration a summary carries, normalized across the
/// native and legacy export shapes.
///
/// Native exports declare `input_config.datasets`, an ordered array of typed
/// dataset objects. Older exports declare a flat `input_config.input` object
/// whose `prompt.input_tokens`/`output_tokens` are the synthetic ISL/OSL
/// distributions and whose `dataset_sampling_strategy`/`random_seed` are the
/// dataset's sampling policy. Both describe the same work, so the legacy block
/// is translated into the native dataset array before comparing; otherwise an
/// equivalent pair compares an array against an object and reports a mismatch.
fn normalize_declaration(config: &Value) -> Option<Cow<'_, Value>> {
    if let Some(datasets) = config.get("datasets").filter(|value| !value.is_null()) {
        return Some(Cow::Borrowed(datasets));
    }
    let input = config.get("input").filter(|value| !value.is_null())?;
    legacy_input_as_datasets(input).map(Cow::Owned)
}

/// Translate a legacy `input_config.input` block into the native dataset array
/// it is equivalent to.
///
/// Only a fully understood synthetic block can establish equivalence. Unknown
/// members (including request `extra` values with no dataset-level mapping)
/// must not disappear under a manufactured synthetic type. Empty `extra` is
/// harmless; nonempty `extra` and future input/prompt members remain unknown.
fn legacy_input_as_datasets(input: &Value) -> Option<Value> {
    let input = input.as_object()?;
    if input.keys().any(|key| {
        !matches!(
            key.as_str(),
            "prompt" | "dataset_sampling_strategy" | "random_seed" | "extra"
        )
    }) || input.get("extra").is_some_and(|extra| {
        !extra.is_null()
            && !extra.as_array().is_some_and(Vec::is_empty)
            && !extra.as_object().is_some_and(serde_json::Map::is_empty)
    }) {
        return None;
    }
    let prompt = input.get("prompt")?.as_object()?;
    if prompt.is_empty()
        || prompt
            .keys()
            .any(|key| !matches!(key.as_str(), "input_tokens" | "output_tokens"))
    {
        return None;
    }
    let mut dataset = serde_json::Map::new();
    dataset.insert("name".to_owned(), Value::String("main".to_owned()));
    dataset.insert("type".to_owned(), Value::String("synthetic".to_owned()));
    let mut prompts = serde_json::Map::new();
    for (legacy, native) in [("input_tokens", "isl"), ("output_tokens", "osl")] {
        if let Some(value) = prompt.get(legacy).filter(|value| {
            value
                .get("mean")
                .and_then(Value::as_f64)
                .is_some_and(f64::is_finite)
        }) {
            prompts.insert(native.to_owned(), value.clone());
        } else if prompt.contains_key(legacy) {
            return None;
        }
    }
    dataset.insert("prompts".to_owned(), Value::Object(prompts));
    for (legacy, native) in [
        ("dataset_sampling_strategy", "sampling"),
        ("random_seed", "random_seed"),
    ] {
        if let Some(value) = input.get(legacy).filter(|value| !value.is_null()) {
            dataset.insert(native.to_owned(), value.clone());
        }
    }
    Some(Value::Array(vec![Value::Object(dataset)]))
}

/// Whether a normalized declaration binds every file-backed dataset to the
/// content that was loaded.
///
/// Synthetic declarations generate their content from the declaration itself,
/// so the declaration is the identity. Public declarations name a catalog entry
/// whose upstream source floats; the export carries no resolved commit or
/// digest, so equal declarations do not establish equal corpus bytes.
/// Path-backed `file` and `agent_tasks` declarations cannot certify the loaded
/// content. Only a file's nonempty inline records (row list or supported object
/// form) supply content identity today; counts, sizes, and unsupported digest
/// member spellings are not content evidence.
fn declaration_is_content_bound(declared: &Value) -> bool {
    let Some(datasets) = declared.as_array() else {
        // Normalization always yields the dataset array (the legacy `input`
        // object is translated into it), so a non-array declaration is
        // malformed. It states no dataset shape, file-backed or otherwise, so
        // it cannot establish content binding.
        return false;
    };
    !datasets.is_empty() && datasets.iter().all(dataset_is_content_bound)
}

/// Whether one dataset declaration binds a file-backed source to its content.
fn dataset_is_content_bound(dataset: &Value) -> bool {
    match dataset.get("type").and_then(Value::as_str) {
        // Synthetic content is generated from the declaration itself, so the
        // declaration is the content identity.
        Some("synthetic") => true,
        // A public declaration names a catalog entry and floats on its upstream
        // source; the export carries no resolved commit or digest. Equal
        // declarations therefore do not establish equal corpus bytes.
        Some("public") => false,
        Some("file") => {
            dataset.get("path").is_none_or(Value::is_null)
                && dataset
                    .get("records")
                    .is_some_and(|records| records_bind_content(dataset, records))
        }
        // Includes `agent_tasks.source.instructions`, the older `path` shape,
        // and unknown dataset kinds: no exported content binding is defined.
        _ => false,
    }
}

/// Whether a file dataset's inline `records` member is nonempty content.
///
/// Row lists are arrays; `random_pool` uses a dictionary of nonempty pools and
/// the object-document formats (`aiperf_trace`, `otel_genai`) use one nonempty
/// object. Empty, malformed (neither array nor object), all-empty pool maps,
/// and path-backed declarations do not bind content. The payload is never
/// normalized or rewritten.
fn records_bind_content(dataset: &Value, records: &Value) -> bool {
    match records {
        Value::Array(rows) => !rows.is_empty(),
        Value::Object(document) => match dataset.get("format").and_then(Value::as_str) {
            Some("random_pool") => document
                .values()
                .any(|pool| pool.as_array().is_some_and(|rows| !rows.is_empty())),
            Some("aiperf_trace" | "otel_genai") => !document.is_empty(),
            _ => false,
        },
        _ => false,
    }
}

/// Compare dataset objects in place, excluding only the file/synthetic entry
/// count that the CLI backfills from request volume. Public `entries` can cap
/// a corpus selection and is not discarded. Never filter inside inline records.
///
/// `Some(false)` means equal, `Some(true)` means a proved difference, and `None`
/// means unresolved producer sparsity. An unresolved member takes precedence
/// over differences in other members: together they do not prove different work.
fn dataset_declarations_differ(a: &Value, b: &Value, lone: bool) -> Option<bool> {
    let (Some(a), Some(b)) = (a.as_object(), b.as_object()) else {
        return None;
    };
    let kind = a.get("type").and_then(Value::as_str);
    let same_kind = a.get("type") == b.get("type");
    let ignore_entries = same_kind && matches!(kind, Some("file" | "synthetic"));
    let default_name = Value::String("main".to_owned());
    // Config-v2 defaults to sequential, NOT the shuffle seen in old Python
    // fixtures. Only this actual default can match an omitted native member.
    let default_sampling = Value::String("sequential".to_owned());
    let mut differs = false;
    for key in a.keys().chain(b.keys().filter(|key| !a.contains_key(*key))) {
        if ignore_entries && key == "entries" {
            continue;
        }
        let default = match key.as_str() {
            "name" if lone && matches!(kind, Some("synthetic" | "file")) => Some(&default_name),
            "sampling" if same_kind => Some(&default_sampling),
            _ => None,
        };
        let (Some(left), Some(right)) = (a.get(key).or(default), b.get(key).or(default)) else {
            return None;
        };
        match key.as_str() {
            // Content must be compared literally: do not normalize numbers,
            // field names, or defaults inside a user's inline records.
            "records" => differs |= left != right,
            "prompts" | "osl" => match shared_values_differ(left, right, true) {
                Some(true) => differs = true,
                Some(false) => {}
                None => return None,
            },
            _ if left.is_null() != right.is_null() => return None,
            _ => differs |= left != right,
        }
    }
    Some(differs)
}

/// Whether two declared values differ in a value both sides state.
///
/// `None` means the difference is unresolved rather than proved: a key present
/// on only one side, a null/omitted asymmetry, or a JSON type change. An array
/// length mismatch is a proved difference (`Some(true)`), not an unresolved one.
/// That distinction is what lets a legacy/native pair report a proved
/// shared-value difference as different work while leaving producer
/// sparsity or a version default conservatively unknown. `stddev_default`
/// applies the materializer's zero default to a mean-bearing distribution.
fn shared_values_differ(a: &Value, b: &Value, stddev_default: bool) -> Option<bool> {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) => {
            let equal = a == b
                || (a.is_f64() != b.is_f64()
                    && a.as_f64()
                        .zip(b.as_f64())
                        .is_some_and(|(a, b)| a == b && a.abs() < 9_007_199_254_740_992.0));
            Some(!equal)
        }
        (Value::Object(a), Value::Object(b)) => {
            let zero = Value::from(0.0);
            let mut differs = false;
            for key in a.keys().chain(b.keys().filter(|key| !a.contains_key(*key))) {
                let default = (stddev_default
                    && key == "stddev"
                    && a.contains_key("mean")
                    && b.contains_key("mean"))
                .then_some(&zero);
                let (Some(left), Some(right)) = (a.get(key).or(default), b.get(key).or(default))
                else {
                    return None;
                };
                differs |= shared_values_differ(left, right, stddev_default)?;
            }
            Some(differs)
        }
        (Value::Array(a), Value::Array(b)) => {
            if a.len() != b.len() {
                return Some(true);
            }
            let mut differs = false;
            for (left, right) in a.iter().zip(b) {
                differs |= shared_values_differ(left, right, stddev_default)?;
            }
            Some(differs)
        }
        (Value::Null, Value::Null) => Some(false),
        (Value::Null, _) | (_, Value::Null) => None,
        (a, b) if std::mem::discriminant(a) == std::mem::discriminant(b) => Some(a != b),
        // A JSON type change is a representation/version difference, not
        // proved different work.
        _ => None,
    }
}

/// Dataset array order remains meaningful; object equality already ignores key
/// insertion order. No sorted copies of a potentially corpus-sized tree are needed.
fn declarations_differ(a: &Value, b: &Value) -> Option<bool> {
    let (Some(a), Some(b)) = (a.as_array(), b.as_array()) else {
        return None;
    };
    if a.len() != b.len() {
        return Some(true);
    }
    let mut differs = false;
    for (left, right) in a.iter().zip(b) {
        match dataset_declarations_differ(left, right, a.len() == 1) {
            Some(true) => differs = true,
            Some(false) => {}
            None => return None,
        }
    }
    Some(differs)
}

/// Whether two declarations are fully understood and differ in a prompt value
/// both sides state.
///
/// This is the narrow legacy/native case where a difference *is* proved: both
/// declarations normalized to the same dataset kind, the prompt distributions
/// have the same key shape, and at least one shared prompt value differs. A key
/// present on only one side (after the same defaults
/// [`dataset_declarations_differ`] applies) is unresolved producer sparsity or a
/// version default, and a non-prompt difference can reflect a producer
/// generation rather than different work, so both return `false` and the caller
/// stays [`WorkloadEquivalence::Unknown`].
fn declarations_prove_a_difference(a: &Value, b: &Value) -> bool {
    let (Some(a), Some(b)) = (a.as_array(), b.as_array()) else {
        return false;
    };
    !a.is_empty()
        && a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(left, right)| dataset_proves_a_difference(left, right, a.len() == 1))
}

/// One dataset pair for [`declarations_prove_a_difference`]. Mirrors
/// [`dataset_declarations_differ`]'s defaults and semantic comparisons.
///
/// Only a proved difference in the fully understood prompt distributions is
/// recognized as different work. Every other key (sampling order, seed,
/// dataset name, inline records, …) and every unresolved key-presence or
/// type asymmetry stays conservatively `Unknown`: those values can differ
/// across producer generations without proving a different workload.
fn dataset_proves_a_difference(a: &Value, b: &Value, lone: bool) -> bool {
    let (Some(a), Some(b)) = (a.as_object(), b.as_object()) else {
        return false;
    };
    if a.get("type") != b.get("type") {
        return false;
    }
    let kind = a.get("type").and_then(Value::as_str);
    let ignore_entries = matches!(kind, Some("file" | "synthetic"));
    let default_name = Value::String("main".to_owned());
    let default_sampling = Value::String("sequential".to_owned());
    let mut prompts_differ = false;
    for key in a.keys().chain(b.keys().filter(|key| !a.contains_key(*key))) {
        if ignore_entries && key == "entries" {
            continue;
        }
        let default = match key.as_str() {
            "name" if lone && matches!(kind, Some("synthetic" | "file")) => Some(&default_name),
            "sampling" => Some(&default_sampling),
            _ => None,
        };
        let (Some(left), Some(right)) = (a.get(key).or(default), b.get(key).or(default)) else {
            // Present on one side only and not defaulted: unresolved sparsity.
            return false;
        };
        if key == "prompts" {
            match shared_values_differ(left, right, true) {
                Some(true) => prompts_differ = true,
                Some(false) => {}
                // A nested key/element present on one side only, a null
                // asymmetry, or a type change is unresolved.
                None => return false,
            }
        } else if left != right {
            // A non-prompt difference is not a proved workload difference.
            return false;
        }
    }
    prompts_differ
}

/// Whether two summaries establish that their runs did the same work.
///
/// This is the guarantee behind every performance verdict: a `better`/`worse`
/// answer is only meaningful on equivalent work, so [`Comparison::new`]
/// downgrades those verdicts whenever this is not [`Self::Equivalent`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WorkloadEquivalence {
    /// Both summaries declare the same workload, bind every source to its
    /// content, and report the same observed request shape. A public
    /// declaration never reaches this state because the export carries no
    /// resolved source identity. The export cannot distinguish an explicit
    /// file/synthetic `entries` cap from request-count backfill, so that member
    /// cannot disprove equivalence.
    Equivalent,
    /// The evidence present shows the runs did different work: fully stated
    /// native declarations differ, a proved shared-value difference exists
    /// across legacy/native generations, or a constant workload-shape metric differs.
    Mismatch,
    /// Equivalence cannot be established: at least one summary does not declare
    /// its workload, a public declaration carries no resolved content identity,
    /// a file-backed declaration carries no content identity, a workload-shape
    /// metric is reported by only one side or only as a sampled mean, a native
    /// declaration has unresolved key-presence/null/type asymmetry, or a
    /// legacy/native declaration differs outside the fully understood prompt
    /// distributions (conservatively unresolved).
    Unknown,
}

/// Compare two workload shapes. Fail closed: anything that is not positive
/// evidence of equivalence is [`WorkloadEquivalence::Unknown`] or
/// [`WorkloadEquivalence::Mismatch`].
fn workload_equivalence(a: &WorkloadShape<'_>, b: &WorkloadShape<'_>) -> WorkloadEquivalence {
    // A differing constant shape (std == 0) proves mismatch even without a
    // declaration (the num_images 1-vs-8 case). Sampled means do not: different
    // sample sizes/seeds can move them under the same declared distribution.
    let mut tags: BTreeSet<&str> = a.observed.keys().map(String::as_str).collect();
    tags.extend(b.observed.keys().map(String::as_str));
    let mut observed_unknown = false;
    for tag in tags {
        match (a.observed.get(tag), b.observed.get(tag)) {
            (Some(left), Some(right)) => match (left.mean, right.mean) {
                (Some(left_mean), Some(right_mean)) if left_mean == right_mean => {}
                (Some(_), Some(_)) if left.is_constant && right.is_constant => {
                    return WorkloadEquivalence::Mismatch;
                }
                // Different sampled means (or unavailable means) do not prove
                // different workloads. No arbitrary tolerance manufactures
                // equivalence either: retain the honest Unknown.
                _ => observed_unknown = true,
            },
            _ => observed_unknown = true,
        }
    }
    if !a.content_bound || !b.content_bound {
        return WorkloadEquivalence::Unknown;
    }
    match (a.declared.as_deref(), b.declared.as_deref()) {
        (Some(left), Some(right)) => match declarations_differ(left, right) {
            Some(false) => {
                if observed_unknown {
                    WorkloadEquivalence::Unknown
                } else {
                    WorkloadEquivalence::Equivalent
                }
            }
            // Two native declarations with fully stated, different values prove
            // different work. Sparse/null/type-asymmetric declarations do not.
            Some(true) if !a.is_legacy && !b.is_legacy => WorkloadEquivalence::Mismatch,
            Some(true) | None => {
                // A fully understood, shared-value difference across producer
                // generations is proved different work. Unresolved differences
                // stay conservatively Unknown in both native and legacy pairs.
                if (a.is_legacy || b.is_legacy) && declarations_prove_a_difference(left, right) {
                    WorkloadEquivalence::Mismatch
                } else {
                    WorkloadEquivalence::Unknown
                }
            }
        },
        _ => WorkloadEquivalence::Unknown,
    }
}

/// Run-level bookkeeping metrics whose magnitudes scale with the run's size,
/// duration, or offered load rather than its quality: comparing a
/// 10-request run against a 100-request run must not declare the smaller one
/// "better". These report "not comparable" regardless of the catalog
/// direction. The policy classes, deliberately:
///
/// - run duration and the run window's timestamps;
/// - request and event counters (`*_count`, `*_requests`, clamped records): they scale
///   with request volume exactly like error counts; their rate/percentage
///   variants stay comparable;
/// - run-wide token/asset totals, client-computed (`total_isl`, `total_osl`,
///   `total_output_tokens`, …) and server-usage (`total_usage_*`): a heavier
///   run is not a better one;
/// - GPU energy and power sample totals: they scale with run duration and
///   device count; the per-request / per-token / per-watt ratios carry the
///   efficiency quality signal;
/// - effective concurrency (overall and per-phase): offered load shape.
///
/// Just as deliberately, these stay comparable: per-second throughput rates
/// (`total_token_throughput`, `effective_*_throughput`, …) — normalization
/// removes the run size; per-request output distributions (`usage_total_tokens`,
/// `output_token_count`, …) — the matched-workload comparison surface; ratios
/// and percentages (`energy_per_*`, `good_request_fraction`,
/// `request_error_rate`, `*_diff_pct`); latency distributions and gauges.
/// `input_sequence_length` is the exception among per-request distributions: it
/// is workload shape, so it carries no preferred direction
/// ([`NEUTRAL_COMPARISON_TAGS`]).
const NOT_COMPARABLE_TAGS: &[&str] = &[
    "amd_total_gpu_energy",
    "amd_total_gpu_power",
    "benchmark_duration",
    "completed_request_count",
    "context_overflow_count",
    "effective_concurrency",
    "effective_decode_concurrency",
    "effective_prefill_concurrency",
    "error_request_count",
    "good_request_count",
    "max_response_timestamp",
    "min_request_timestamp",
    "network_adjusted_clamped_records",
    "nvidia_total_gpu_energy",
    "nvidia_total_gpu_power",
    "osl_mismatch_count",
    "osl_mismatch_full_length_count",
    "request_count",
    "spec_decode_zero_step_requests",
    "total_accepted_draft_tokens",
    "total_draft_tokens",
    "total_error_isl",
    "total_gpu_energy",
    "total_gpu_power",
    "total_isl",
    "total_num_images",
    "total_osl",
    "total_output_tokens",
    "total_reasoning_tokens",
    "total_spec_decode_steps",
    "total_usage_accepted_prediction_tokens",
    "total_usage_completion_audio_tokens",
    "total_usage_completion_tokens",
    "total_usage_prompt_audio_seconds",
    "total_usage_prompt_audio_tokens",
    "total_usage_prompt_cache_miss_tokens",
    "total_usage_prompt_cache_read_tokens",
    "total_usage_prompt_cache_write_tokens",
    "total_usage_prompt_tokens",
    "total_usage_reasoning_tokens",
    "total_usage_rejected_prediction_tokens",
    "total_usage_tool_use_prompt_tokens",
    "total_usage_total_tokens",
    "usage_discrepancy_count",
];

/// [`NOT_COMPARABLE_TAGS`] as a set. `Verdict::classify` runs once per compared
/// metric row, so membership is a hash lookup rather than a scan of the array.
static NOT_COMPARABLE_TAG_SET: LazyLock<HashSet<&'static str>> =
    LazyLock::new(|| NOT_COMPARABLE_TAGS.iter().copied().collect());

/// Stats whose magnitude scales with the run's sampled volume rather than its
/// quality, so they carry no better/worse verdict whatever the metric is.
///
/// [`NOT_COMPARABLE_TAGS`] exempts run-load *metrics*; this exempts run-load
/// *stats*, which reach the same magnitudes through a different door:
///
/// - `sum` is the total of a distribution over every sampled request, so a run
///   with ten times the requests has ten times the `sum`;
/// - `count` is how many requests were sampled, so it grows with the run.
///
/// `--stat sum` on `request_latency` across a 100-request and a 1000-request
/// run therefore produced a `+900%` delta labelled "worse" — the exact reading
/// run-load comparison exists to prevent, arriving through the stat axis instead of the
/// metric axis. The row is still printed with both values, the delta and the
/// change; only the quality verdict is withheld, because the numbers are real
/// and only their interpretation is unsupported.
///
/// The distributional stats (`avg`, `min`, `max`, `std`, `p1`, `p5`, `p10`,
/// `p25`, `p50`, `p75`, `p90`, `p95`, `p99`) are scale-free and keep their
/// direction-aware verdict.
const RUN_VOLUME_STATS: &[&str] = &["count", "sum"];

/// Metrics that describe the *shape of the workload* rather than the quality of
/// the system serving it, so a change in them is not better or worse.
///
/// The catalog has no way to say "no preferred direction": `Definition` carries
/// a bare `larger_is_better: bool`, so [`plot_direction_for`] answers
/// `SmallerIsBetter` for every unflagged metric. That default is right for the
/// latency distributions it was written for and wrong for these: `num_images`
/// is how many images the request carried, `audio_duration` is how long the
/// input audio was, `http_req_data_sent` is how many bytes the request body
/// held. A run that sent more images per request is not a worse run, but
/// `compare` printed `worse` for it.
///
/// The list is explicit rather than "every unflagged metric" on purpose. The
/// 110 unflagged catalog metrics are overwhelmingly latency, jitter, and
/// per-request token distributions, where a smaller value genuinely is better;
/// a blanket rule would strip the verdict from `request_latency`,
/// `time_to_first_token`, and `inter_chunk_latency` — the metrics `compare`
/// exists for. Each entry below is a metric whose magnitude is set by what the
/// user asked the server to do, not by how well the server did it.
///
/// Deliberately absent, and comparable as before: the normalised quality
/// signals derived from these same quantities — `image_latency`,
/// `energy_per_request`, `energy_per_total_token`,
/// `spec_decode_draft_acceptance_rate`, and the `*_per_*` ratios. They divide
/// the workload out, so the direction is real.
///
/// The last two are `EXPERIMENTAL` and therefore hidden from the default
/// summary surface; they are listed because `compare` reads whatever the export
/// contains, and an export produced with experimental metrics admitted carries
/// them. `thinking_efficiency` is `reasoning_tokens / output_tokens`
/// (`accumulator.rs`), i.e. how much of the answer was reasoning — a workload
/// shape, not a quality score.
const NEUTRAL_COMPARISON_TAGS: &[&str] = &[
    // Request input shape. `input_sequence_length` is `larger_is_better` in
    // the catalog, but a larger input is more work the user asked for, not a
    // better run — its catalog direction must not surface as a verdict.
    "audio_duration",
    "input_sequence_length",
    "num_images",
    "usage_tool_use_prompt_tokens",
    // Model output shape: how much work the answer took, not how good it was.
    "spec_decode_accepted_draft_tokens",
    "spec_decode_draft_tokens",
    "spec_decode_steps",
    "tool_call_count",
    "tool_payload_tokens",
    // Transport volume: bytes and chunks moved, not latency.
    "http_req_chunks_received",
    "http_req_chunks_sent",
    "http_req_data_received",
    "http_req_data_sent",
    // Offered load shape.
    "tokens_in_flight",
    // Power draw. The efficiency ratios (`energy_per_*`) carry the signal.
    "amd_average_gpu_power",
    "average_gpu_power",
    "nvidia_average_gpu_power",
    // Experimental; reachable only when experimental metrics are admitted.
    "overall_thinking_efficiency",
    "thinking_efficiency",
];

/// The comparison policy a row is classified under.
///
/// Established once per pair of summaries: the selected stat, the metric's
/// resolved preferred direction, and whether the two runs' workload shape is
/// established as equivalent. Bundled so [`Comparison::new`] stays a readable
/// constructor rather than an eight-argument call.
#[derive(Debug, Clone, Copy)]
struct RowPolicy<'a> {
    /// The stat being compared (`avg`, `p99`, `sum`, …).
    stat: &'a str,
    /// The metric's preferred direction, already resolved through
    /// [`direction_by_tag`].
    direction: Option<PlotMetricDirection>,
    /// Whether the two runs did the same work (see [`WorkloadEquivalence`]).
    workload: WorkloadEquivalence,
    /// Whether both runs' declared status admits a verdict (see [`RunHealth`]).
    run: RunAdmissibility,
}

/// One metric's diff between the two summaries.
struct Comparison {
    tag: String,
    /// Unit declared by summary A.
    unit: String,
    /// Unit declared by summary B. Retained rather than discarded: a row whose
    /// two files disagree must show *both*, or B's raw value is printed under
    /// A's unit and reads as a magnitude comparison that does not exist.
    right_unit: String,
    left: Option<f64>,
    right: Option<f64>,
    /// `right - left`, retained even when the subtraction overflows: the *sign*
    /// of an overflowed difference is exact (see [`Comparison::new`]), so the
    /// verdict stays honest even though the magnitude is not a measurement. May
    /// therefore be non-finite; the renderer withholds it as `-`.
    delta: Option<f64>,
    /// Percent change, unset only when the left value is zero. May be
    /// non-finite when the ratio itself overflows from two finite inputs; that
    /// is not a percentage, so the renderer withholds it as `-`. No producer
    /// filters it — the finiteness guard lives once, at the render boundary.
    percent: Option<f64>,
    verdict: Verdict,
}

impl Comparison {
    /// Build a comparison, deriving the percent change and the verdict from the
    /// metric's preferred direction.
    ///
    /// Both values are finite (a non-finite stat reaches here as `None`), but
    /// their arithmetic can still overflow. Two cases are handled without
    /// inventing a reading:
    ///
    /// - `right - left` of two opposite-sign extremes (`-1e308` against
    ///   `1e308`) is `±inf`. The delta is *retained* anyway, because the sign of
    ///   an overflowed subtraction is exact, so [`Verdict::classify`] still
    ///   reads an honest direction; only the magnitude is withheld by the
    ///   renderer.
    /// - the percent change is undefined when the left value is zero, and is
    ///   derived from the ratio form when the delta itself overflowed. For
    ///   `-1e308` to `1e308` the delta is infinite but the change is exactly
    ///   `+200.00%`: `right / |left|` is at most about `1.8e16` whenever the
    ///   subtraction overflows, so the change stays representable (about
    ///   `1.8e18%` at worst) where the delta does not.
    ///
    /// Neither field is filtered here: a non-finite delta or percent is kept as
    /// computed, and the single finiteness guard in the renderer withholds it.
    /// A producer filter would be invisible from the rendered table (it renders
    /// `-` either way), so the guard is pinned only where it is observable.
    ///
    /// When the two files declare different units for the same metric, the raw
    /// values are not on a common scale: a delta and a percent change computed
    /// across them are meaningless (50 ms against 0.05 s would read as a
    /// 99.9% improvement). The row is still reported so the metric does not
    /// vanish, both units are retained so the rendered row labels each value
    /// with its own unit, and the delta, change, and verdict are withheld.
    ///
    /// When either side is present-but-unavailable (JSON `null`), there is no
    /// number to diff: the row is still reported so the metric does not vanish,
    /// but its delta, change, and verdict are withheld.
    ///
    /// `policy` carries the pair-level context: the selected stat (the run-load
    /// policy applies to the stat as well as the metric — `sum` and `count`
    /// scale with the run's volume, see [`RUN_VOLUME_STATS`]) and the
    /// workload-equivalence established by [`workload_equivalence`]. A
    /// `better`/`worse` verdict is only emitted when the workload is
    /// [`WorkloadEquivalence::Equivalent`]; otherwise the delta and change are
    /// still printed but the quality verdict is replaced by
    /// [`Verdict::WorkloadMismatch`] or [`Verdict::WorkloadUnknown`].
    fn new(
        tag: String,
        unit: String,
        right_unit: &str,
        left: Option<f64>,
        right: Option<f64>,
        policy: RowPolicy<'_>,
    ) -> Self {
        if unit != right_unit {
            return Comparison {
                tag,
                unit,
                right_unit: right_unit.to_owned(),
                left,
                right,
                delta: None,
                percent: None,
                verdict: Verdict::UnitMismatch,
            };
        }
        let (delta, percent, verdict) = match (left, right) {
            (Some(left), Some(right)) => {
                let delta = right - left;
                // A finite pair can still overflow the percentage: `delta /
                // left.abs() * 100` is `+inf` when `left` is orders of
                // magnitude smaller than `delta`. `+inf%` is not a percentage,
                // so it is kept as computed and withheld by the renderer.
                //
                // When the *subtraction* is what overflowed, the ratio form is
                // the exact, finite arithmetic: `delta / |left|` is
                // algebraically `right / |left| - signum(left)`, and both
                // magnitudes must sum past `f64::MAX` for the delta to overflow,
                // so the ratio stays small enough to be representable. Using it
                // only in that regime keeps the precise `delta` form for the
                // ordinary case (the ratio form loses the small difference
                // between two nearly equal values).
                let percent = (left != 0.0).then(|| {
                    if delta.is_finite() {
                        delta / left.abs() * 100.0
                    } else {
                        (right / left.abs() - left.signum()) * 100.0
                    }
                });
                // The delta is retained even when it overflows: `right - left`
                // of two finite opposite-sign extremes (`-1e308` against
                // `1e308`) is `±inf`, whose *sign* is still exact, so
                // `Verdict::classify` reads an honest direction. The magnitude
                // is not a measurement, and the renderer withholds it (`-`)
                // rather than printing `+inf`/`-inf`.
                (
                    Some(delta),
                    percent,
                    Verdict::classify(&tag, policy.stat, delta, policy.direction)
                        .withheld_unless_admissible(policy.run, policy.workload),
                )
            }
            _ => (None, None, Verdict::Unavailable),
        };
        Comparison {
            tag,
            unit,
            right_unit: right_unit.to_owned(),
            left,
            right,
            delta,
            percent,
            verdict,
        }
    }

    /// The rendered unit cell. Matching units render exactly as they did before
    /// both units were retained — one unit, shared by both values. A mismatched
    /// row renders both in A/B column order (`s / ms`), so `0.05` stays under
    /// `s` and `60` under `ms` instead of both appearing under a single unit.
    fn unit_cell(&self) -> String {
        if self.unit == self.right_unit {
            self.unit.clone()
        } else {
            format!("{} / {}", self.unit, self.right_unit)
        }
    }
}

/// Direction-aware outcome of a single metric change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Verdict {
    Better,
    Worse,
    Same,
    /// No preferred direction, or the metric is not in the catalog.
    ///
    /// Reached two ways: a tag the catalog does not know (`direction` is
    /// `None`), and a known workload-shape metric that
    /// [`NEUTRAL_COMPARISON_TAGS`] overrides to
    /// [`PlotMetricDirection::Neutral`] in [`direction_by_tag`]. Both render an
    /// empty verdict cell, which is the honest answer: the numbers moved, and
    /// `compare` has no basis to call the movement good or bad.
    ///
    /// A zero delta still reads `Same` — that is a statement about the two
    /// values, not a quality judgment, and it matches the pre-existing
    /// behaviour for a metric with no preferred direction.
    Neutral,
    /// Run-load bookkeeping (duration, counts, token/energy totals,
    /// concurrency): magnitude differences carry no quality signal.
    NotComparable,
    /// One side carries the selected stat as a present-but-non-finite value
    /// (JSON `null`), so no delta or quality verdict can be derived.
    Unavailable,
    /// The two files declare different units for the same metric, so their
    /// values are not on a common scale and no delta or verdict is meaningful.
    UnitMismatch,
    /// The two runs did different work (their declared workloads or observed
    /// request shapes disagree), so a performance delta is not attributable to
    /// the system. The numbers are real; only the quality judgment is withheld.
    WorkloadMismatch,
    /// The two runs' workload shape cannot be established as equivalent
    /// (a summary does not declare its workload, or reports a workload-shape
    /// metric the other does not), so no performance verdict is admissible.
    WorkloadUnknown,
    /// At least one run was cancelled, is incomplete (`is_complete: false` or an
    /// `incomplete_reason`), or declares malformed status metadata, so its
    /// numbers do not describe a finished run and carry no performance verdict.
    RunIncomplete,
    /// At least one run declares `runtime_submission_invalid_reasons`, so its
    /// results are not admissible as a valid submission and carry no verdict.
    RunInvalid,
}

impl Verdict {
    /// Classify a delta against the metric's preferred direction. Tags in
    /// [`NOT_COMPARABLE_TAGS`] and stats in [`RUN_VOLUME_STATS`] always
    /// classify `NotComparable` — even on a zero delta, where "same" would
    /// imply the runs used equal load.
    fn classify(tag: &str, stat: &str, delta: f64, direction: Option<PlotMetricDirection>) -> Self {
        if NOT_COMPARABLE_TAG_SET.contains(tag) || RUN_VOLUME_STATS.contains(&stat) {
            return Verdict::NotComparable;
        }
        if delta == 0.0 {
            return Verdict::Same;
        }
        match direction {
            Some(PlotMetricDirection::LargerIsBetter) => {
                if delta > 0.0 {
                    Verdict::Better
                } else {
                    Verdict::Worse
                }
            }
            Some(PlotMetricDirection::SmallerIsBetter) => {
                if delta < 0.0 {
                    Verdict::Better
                } else {
                    Verdict::Worse
                }
            }
            Some(PlotMetricDirection::Neutral) | None => Verdict::Neutral,
        }
    }

    /// Apply the run-status and workload-equivalence guarantees: a
    /// `better`/`worse` verdict is a claim about a finished, admissible pair of
    /// runs on equivalent work, so it is replaced when either is not
    /// established. Run status outranks workload: an unfinished run is the
    /// stronger reason to withhold.
    ///
    /// Every other verdict survives untouched. `Same` is a statement about the
    /// two values, not a quality judgment; `Neutral`, `NotComparable`,
    /// `Unavailable`, and `UnitMismatch` already withhold the quality verdict
    /// for their own reasons.
    fn withheld_unless_admissible(
        self,
        run: RunAdmissibility,
        workload: WorkloadEquivalence,
    ) -> Self {
        match (self, run, workload) {
            (Verdict::Better | Verdict::Worse, RunAdmissibility::Incomplete, _) => {
                Verdict::RunIncomplete
            }
            (Verdict::Better | Verdict::Worse, RunAdmissibility::Invalid, _) => Verdict::RunInvalid,
            (Verdict::Better | Verdict::Worse, _, WorkloadEquivalence::Mismatch) => {
                Verdict::WorkloadMismatch
            }
            (Verdict::Better | Verdict::Worse, _, WorkloadEquivalence::Unknown) => {
                Verdict::WorkloadUnknown
            }
            (verdict, _, _) => verdict,
        }
    }

    /// Short label for the verdict column.
    fn label(self) -> &'static str {
        match self {
            Verdict::Better => "better",
            Verdict::Worse => "worse",
            Verdict::Same => "same",
            Verdict::Neutral => "",
            Verdict::NotComparable => "not comparable",
            Verdict::Unavailable => "unavailable",
            Verdict::UnitMismatch => "unit mismatch",
            Verdict::WorkloadMismatch => "workload mismatch",
            Verdict::WorkloadUnknown => "workload unknown",
            Verdict::RunIncomplete => "run incomplete",
            Verdict::RunInvalid => "run invalid",
        }
    }
}

/// Print the comparison table to `sink`. Numeric columns are right-aligned;
/// the verdict cell is colored (green/red/dim) when `color` is set by the
/// shared `aiperf_core::terminal::color` policy, which mirrors anstream's automatic
/// choice (`NO_COLOR` outranking `CLICOLOR_FORCE`, then `CLICOLOR`/`TERM`/`CI`
/// and the TTY); rich console logging owns a separate policy.
///
/// `color` is the whole decision, in both directions: only the cells carry a
/// style, and the table is told not to consult its own probe. `comfy_table`
/// styles only when it believes its stream is a tty, so left to itself it would
/// drop the SGR that `CLICOLOR_FORCE` enabled on a pipe — the opposite of the
/// `config validate` stderr diagnostics, which honour the same policy off a
/// tty — and on a tty it would style against a policy that said no.
///
/// Metric tags, units, the input paths, and the `--stat` name all reach a cell
/// or the report heading. A tag or unit comes from the summary export (a
/// server-discovered model id or a hand-edited tag), and `--stat` is an
/// unrestricted user string that `collect_stats` looks up verbatim — so the
/// selected key can itself contain a control character. A raw control character
/// would break the table (`\n`) or drive the terminal (`\x1b`), so every
/// non-numeric display value is escaped before it is rendered.
fn print_report(
    [file_a, file_b]: [&Path; 2],
    stat: &str,
    rows: &[Comparison],
    workload: WorkloadEquivalence,
    disclosures: &[String],
    color: bool,
    sink: &mut impl Write,
) -> anyhow::Result<()> {
    use comfy_table::{Cell, CellAlignment, ContentArrangement, Table};

    let escape = crate::tui::text::escape_control;
    // `stat` stays the raw lookup key (it already selected the values above);
    // only its display form is escaped, once, for the headers and the heading.
    let stat_display = escape(stat);

    let mut table = Table::new();
    table
        .load_preset(comfy_table::presets::UTF8_FULL_CONDENSED)
        .set_content_arrangement(ContentArrangement::Dynamic)
        .set_header(vec![
            "Metric",
            "Unit",
            &format!("A ({stat_display})"),
            &format!("B ({stat_display})"),
            "Delta",
            "Change",
            "Verdict",
        ]);
    // The shared policy already decided, so the table must never decide again.
    // `should_style()` is `enforce_styling || is_tty()`, and `is_tty()` is a
    // bare `stdout.is_terminal()` probe that knows nothing of `NO_COLOR`,
    // `CLICOLOR_FORCE`, `CLICOLOR`, `TERM` or `CI`. Gating this call on `color`
    // would leave that probe in charge whenever the policy says *no*: on a tty
    // with `NO_COLOR=1`, `should_style()` would be `true` and any future styled
    // cell would print SGR against the policy's answer. Enforcing
    // unconditionally removes the probe from the decision entirely — the cells
    // carry the decision (`verdict_cell`), and an unstyled cell is returned
    // untouched by `style_line`, so a `color: false` render stays byte-identical.
    table.enforce_styling();

    for row in rows {
        table.add_row(vec![
            Cell::new(escape(&row.tag)),
            Cell::new(escape(&row.unit_cell())),
            Cell::new(fmt_value(row.left)).set_alignment(CellAlignment::Right),
            Cell::new(fmt_value(row.right)).set_alignment(CellAlignment::Right),
            Cell::new(fmt_delta(row.delta)).set_alignment(CellAlignment::Right),
            Cell::new(fmt_change(row.percent)).set_alignment(CellAlignment::Right),
            verdict_cell(row.verdict, color),
        ]);
    }

    let note = if rows.iter().any(|row| {
        matches!(
            row.verdict,
            Verdict::WorkloadMismatch | Verdict::WorkloadUnknown
        )
    }) {
        workload_note(workload)
    } else {
        ""
    };
    aiperf_core::terminal::output::emit_into(
        sink,
        &format!(
            "\nComparison ({stat_display})\nA: {}\nB: {}\n{table}\n{note}\n{}",
            escape(&file_a.display().to_string()),
            escape(&file_b.display().to_string()),
            // Each line is already escaped and bounded by `disclosure_lines`.
            disclosures.iter().fold(String::new(), |mut out, line| {
                out.push_str(line);
                out.push('\n');
                out
            })
        ),
    )?;
    Ok(())
}

/// One line explaining why performance verdicts were withheld for the pair, or
/// an empty string when they were admissible. The verdict cells already say
/// `workload mismatch`/`workload unknown`; this names the evidence that is
/// missing or disagreeing so the reader can act on it.
fn workload_note(workload: WorkloadEquivalence) -> &'static str {
    match workload {
        WorkloadEquivalence::Equivalent => "",
        WorkloadEquivalence::Mismatch => {
            "Performance verdicts withheld: the two runs did different work \
             (their declared workloads or constant observed request shapes disagree)."
        }
        WorkloadEquivalence::Unknown => {
            "Performance verdicts withheld: the two runs' workload shape cannot \
             be established as equivalent. input_config.datasets or legacy \
             input_config.input is missing, empty, unsupported, or incomplete; \
             a public dataset declaration carries no resolved content identity \
             (its source floats upstream and the export has no commit or digest); \
             a file-backed source lacks content identity (path-backed file and \
             agent_tasks exports have no content digest contract, so matching \
             paths or request counts cannot certify content; only nonempty inline \
             file records bind local content); observed shape is sampled or \
             unavailable; or a legacy/native declaration differs outside the \
             fully understood prompt distributions (for example in sampling \
             order, seed, key presence, or version defaults), which is \
             conservatively unresolved. Numeric deltas remain available."
        }
    }
}

/// The verdict label, colored to match its meaning when `color` is enabled.
fn verdict_cell(verdict: Verdict, color: bool) -> comfy_table::Cell {
    use comfy_table::{Attribute, Cell, CellAlignment, Color};

    let cell = Cell::new(verdict.label()).set_alignment(CellAlignment::Right);
    if !color {
        return cell;
    }
    match verdict {
        Verdict::Better => cell.fg(Color::Green).add_attribute(Attribute::Bold),
        Verdict::Worse => cell.fg(Color::Red).add_attribute(Attribute::Bold),
        Verdict::Same
        | Verdict::Neutral
        | Verdict::NotComparable
        | Verdict::Unavailable
        | Verdict::UnitMismatch
        | Verdict::WorkloadMismatch
        | Verdict::WorkloadUnknown
        | Verdict::RunIncomplete
        | Verdict::RunInvalid => cell.fg(Color::DarkGrey),
    }
}

/// The marker every absent or unrepresentable numeric cell renders as.
const UNAVAILABLE_CELL: &str = "-";

/// Render a numeric cell, or the unavailable marker.
///
/// A non-finite value is not a measurement. Both overflow paths in
/// [`Comparison::new`] start from two *finite* inputs and produce a non-finite
/// intermediate: `right - left` for opposite-sign extremes, and
/// `delta / left.abs() * 100` for extreme ratios. `inf`/`+inf` in a numeric
/// column reads as a reading when it is the absence of one, so the finiteness
/// check lives here — at the single point every numeric cell passes through —
/// rather than in each producer, where the next added cell can forget it.
/// [`Comparison::new`] therefore keeps those values as computed, and this is the
/// only guard; [`fmt_value`], [`fmt_delta`] and [`fmt_change`] all route through
/// it, each pinned by its own direct test.
///
/// `signed` renders a leading `+` for positive values, which the delta and
/// change columns need so direction reads at a glance.
///
/// `decimals` fixes the fractional digits and `suffix` is appended verbatim,
/// which lets the change column keep its `+20.00%` shape while still passing
/// through this guard. `decimals: None` uses the integral/four-decimal rule
/// for a stat or delta.
fn fmt_measurement(
    value: Option<f64>,
    signed: bool,
    decimals: Option<usize>,
    suffix: &str,
) -> String {
    let Some(value) = value.filter(|value| value.is_finite()) else {
        return UNAVAILABLE_CELL.to_owned();
    };
    if let Some(decimals) = decimals {
        return if signed {
            format!("{value:+.decimals$}{suffix}")
        } else {
            format!("{value:.decimals$}{suffix}")
        };
    }
    let integral = value == value.trunc() && value.abs() < 1e15;
    match (integral, signed) {
        (true, true) => format!("{value:+.0}{suffix}"),
        (true, false) => format!("{value:.0}{suffix}"),
        (false, true) => format!("{value:+.4}{suffix}"),
        (false, false) => format!("{value:.4}{suffix}"),
    }
}

/// Format a stat value: integral values without a fraction, others to four
/// decimals. An unavailable or non-finite value renders as `-`.
fn fmt_value(value: Option<f64>) -> String {
    fmt_measurement(value, false, None, "")
}

/// Format a delta, always signed so the direction reads at a glance. An
/// unavailable or non-finite delta renders as `-`.
fn fmt_delta(value: Option<f64>) -> String {
    fmt_measurement(value, true, None, "")
}

/// Format a percent change, always signed and to two decimals. An unavailable
/// or non-finite change renders as `-`; the finiteness guard is the same one
/// every other numeric cell uses.
fn fmt_change(percent: Option<f64>) -> String {
    fmt_measurement(percent, true, Some(2), "%")
}

#[cfg(test)]
mod tests;
