// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! SPEED-Bench report generation from AIPerf run directories.
//!
//! Point `aiperf speed-bench-report` at one or more `aiperf profile` output
//! directories to produce an acceptance matrix in the SPEED-Bench paper format.
//!
//! Acceptance numbers come from one of three sources, tried in this order
//! (`--source` pins one explicitly):
//!
//! 1. **Per-request records** (`profile_export.jsonl`) -- the engine-neutral
//!    `spec_decode_acceptance` struct on each request, written at the default
//!    `--export-level records`. Highest fidelity, and the only source that can
//!    split a *single* run into several columns: SPEED-Bench runs stamp each
//!    record with its row's category via `metadata.source_kind`, so one run
//!    over an aggregate split (`speed_bench_qualitative`) yields the full
//!    matrix.
//! 2. **Summarized per-request metrics** (`profile_export_aiperf.json`) -- the
//!    same per-request data, already reduced by AIPerf to run-level scalars.
//!    Same provenance as `records`, coarser granularity. One column per run;
//!    the only source available when the run was exported at `--export-level
//!    summary`.
//! 3. **Server scrape** (`server_metrics_export.json`) -- Prometheus counters
//!    sampled from the server during the run. One column per run, whole-server
//!    scope. The portable path: the only one that works for engines with no
//!    per-request acceptance reporting.
//!
//! `records`, `summary`, and the **counter** branch of `server` (vLLM's
//! `vllm:spec_decode_*` totals) all compute the same token-weighted quantities,
//! so their columns are directly comparable: acceptance length is
//! `1 + accepted / steps` and acceptance rate is `accepted / drafted`, both
//! summed over the run rather than averaged per request.
//!
//! Engines that expose acceptance as a *gauge* rather than counters (SGLang's
//! `sglang:spec_accept_length`, the TRT-LLM equivalent, `vllm:spec_decode_*`
//! mean/rate gauges where a build exposes them, and the fuzzy fallback) are
//! read as the unweighted mean of the scrape samples -- a time-average, in
//! which an idle interval counts as much as a busy one. Those cells are not
//! volume-weighted and should not be compared value-for-value against the
//! token-weighted ones. The gauges are checked first, so on a vLLM build that
//! publishes both, the gauge wins over the counter branch.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use aiperf_core::cpython_compat::repr::value_is_truthy;
use aiperf_core::fsio::artifact_file::BoundedReadError;
use aiperf_results::export::crlf_csv_writer;
use serde_json::Value;

use crate::MAX_SUMMARY_EXPORT_BYTES;

const PROFILE_JSON: &str = "profile_export_aiperf.json";
const PROFILE_JSONL: &str = "profile_export.jsonl";
const SERVER_METRICS_JSON: &str = "server_metrics_export.json";
const CATEGORY_PREFIXES: &[&str] = &["speed_bench_", "spec_al_"];

/// Cap on one `profile_export.jsonl` line. Records carry per-request metrics
/// and metadata, never payloads, so legitimate lines are kilobytes; the cap
/// keeps a corrupt or hostile file from being slurped unboundedly. A longer
/// line is skipped like an unparseable one.
const MAX_RECORD_LINE_BYTES: usize = 16 * 1024 * 1024;

/// Independent server-export read budget: full projected config plus 64 MiB of
/// series/envelope data. Series cardinality, not scrape count, determines that
/// payload; this is a bounded-memory policy, not a producer-side maximum or a
/// claim that all cardinalities fit. A refusal is reported, never a zero value.
const MAX_SERVER_METRICS_BYTES: u64 =
    aiperf_core::model::report::export_config::PROJECTED_CONFIG_LIMITS.max_bytes as u64
        + 64 * 1024 * 1024;

const QUALITATIVE_CATEGORIES: &[&str] = &[
    "coding",
    "humanities",
    "math",
    "multilingual",
    "qa",
    "rag",
    "reasoning",
    "roleplay",
    "stem",
    "summarization",
    "writing",
];
const THROUGHPUT_TIERS: &[&str] = &["low_entropy", "mixed", "high_entropy"];
const SPEC_AL_BENCHMARKS: &[&str] = &["gsm8k", "math500", "mtbench", "humaneval", "mbpp"];

const ACCEPT_LENGTH_METRICS: &[&str] = &[
    "sglang:spec_accept_length",
    "vllm:spec_decode_mean_accepted_length",
    "trtllm:spec_accept_length",
];
const ACCEPT_RATE_METRICS: &[&str] = &[
    "sglang:spec_accept_rate",
    "vllm:spec_decode_draft_acceptance_rate",
    "trtllm:spec_accept_rate",
];

/// The subset of `--metric` values derived from acceptance counters;
/// throughput is a whole-run rate and never routes through the per-request
/// path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AcceptanceMetric {
    /// `1 + accepted / steps`, summed over the run or category.
    AcceptLength,
    /// `accepted / drafted`, summed over the run or category.
    AcceptRate,
}

impl AcceptanceMetric {
    /// Run-level summary-export tag that already carries the token-weighted
    /// per-request acceptance for this metric, used when the run was exported
    /// at `--export-level summary` (no per-request JSONL to read).
    fn summary_tag(self) -> &'static str {
        match self {
            Self::AcceptLength => "spec_decode_token_weighted_acceptance_length",
            Self::AcceptRate => "spec_decode_overall_draft_acceptance_rate",
        }
    }
}

/// The `--metric` selection for the whole report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Metric {
    /// A per-request acceptance metric.
    Acceptance(AcceptanceMetric),
    /// Output token throughput for the whole run.
    Throughput,
}

impl Metric {
    fn parse(value: &str) -> anyhow::Result<Self> {
        match value {
            "accept_length" => Ok(Self::Acceptance(AcceptanceMetric::AcceptLength)),
            "accept_rate" => Ok(Self::Acceptance(AcceptanceMetric::AcceptRate)),
            "throughput" => Ok(Self::Throughput),
            _ => Err(aiperf_core::terminal::output::usage_error(format!(
                "invalid --metric {value:?}: expected accept_length, accept_rate, or throughput"
            ))),
        }
    }
}

/// The `--source` selection: which acceptance evidence a run's columns come
/// from. `auto` walks records, then summary, then server, taking the first
/// that yields anything.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MetricSource {
    /// Highest-fidelity available source, resolved per run directory.
    Auto,
    /// Per-request records only (`profile_export.jsonl`).
    Records,
    /// Run-level summarized per-request metrics only (`profile_export_aiperf.json`).
    Summary,
    /// Server scrape only (`server_metrics_export.json`).
    Server,
}

impl MetricSource {
    fn parse(value: &str) -> anyhow::Result<Self> {
        match value {
            "auto" => Ok(Self::Auto),
            "records" => Ok(Self::Records),
            "summary" => Ok(Self::Summary),
            "server" => Ok(Self::Server),
            _ => Err(aiperf_core::terminal::output::usage_error(format!(
                "invalid --source {value:?}: expected auto, records, summary, or server"
            ))),
        }
    }
}

/// Why one record's acceptance counters were rejected as malformed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MalformedAcceptance {
    /// A counter was missing or not a nonnegative integer.
    NonInteger,
    /// Accepted drafts exceeded drafted proposals (the rate would exceed 1.0).
    AcceptedExceedsDrafted,
}

/// Summed acceptance counters for one category within one run.
///
/// The totals are `u128`, not `u64`: each record's counters are validated as
/// `u64`, but a run sums them across every request, and the upstream oracle
/// accumulates Python `int`s of unbounded width. Summing in `u64` panics in a
/// debug build (`attempt to add with overflow`) and silently wraps in a
/// release build, reporting a wrong acceptance number instead of the oracle's
/// value. `u128` holds any realistic run's total (overflow would need 2^64
/// records) without changing the per-record validation.
#[derive(Debug, Default)]
struct AcceptanceTotals {
    /// Accepted draft tokens, excluding the always-accepted bonus token.
    accepted: u128,
    /// Proposed draft tokens counted toward acceptance.
    drafted: u128,
    /// Speculative verification steps.
    steps: u128,
}

impl AcceptanceTotals {
    /// Fold one request's acceptance record into the totals.
    ///
    /// Validates all three counters before mutating any of them: incrementing
    /// one at a time would let a bad second field abort partway and leave the
    /// first already applied, silently inflating the category. `as_u64`
    /// accepts only nonnegative JSON integers, rejecting bools, floats,
    /// strings, and negatives in one check -- matching the upstream
    /// `type(...) is int` gate, which rejects bools too.
    fn add(&mut self, spec: &Value) -> Result<(), MalformedAcceptance> {
        let counter = |key: &str| spec.get(key).and_then(Value::as_u64);
        let (Some(accepted), Some(drafted), Some(steps)) = (
            counter("num_accepted_draft_tokens"),
            counter("num_draft_tokens"),
            counter("num_spec_steps"),
        ) else {
            return Err(MalformedAcceptance::NonInteger);
        };
        // Accepting more drafts than were proposed yields a rate above 1.0 --
        // a wrong number rather than a missing one, so reject the record
        // outright.
        if accepted > drafted {
            return Err(MalformedAcceptance::AcceptedExceedsDrafted);
        }
        self.accepted += u128::from(accepted);
        self.drafted += u128::from(drafted);
        self.steps += u128::from(steps);
        Ok(())
    }

    /// Token-weighted acceptance length or rate; `None` when undefined.
    fn value(&self, metric: AcceptanceMetric) -> Option<f64> {
        match metric {
            AcceptanceMetric::AcceptRate if self.drafted > 0 => {
                Some(self.accepted as f64 / self.drafted as f64)
            }
            AcceptanceMetric::AcceptLength if self.steps > 0 => {
                Some(1.0 + self.accepted as f64 / self.steps as f64)
            }
            _ => None,
        }
    }
}

/// `a or b` with Python semantics: `a` when truthy, else `b` unchecked.
fn python_or<'a>(a: Option<&'a Value>, b: Option<&'a Value>) -> Option<&'a Value> {
    match a {
        Some(v) if value_is_truthy(v) => Some(v),
        _ => b,
    }
}

fn find_run_dirs(paths: &[PathBuf]) -> Vec<PathBuf> {
    let mut run_dirs = Vec::new();
    for p in paths {
        if !p.is_dir() {
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "Warning: {} is not a directory, skipping\n",
                p.display()
            ));
            continue;
        }
        if p.join(PROFILE_JSON).exists() {
            run_dirs.push(p.clone());
        } else {
            match std::fs::read_dir(p) {
                Ok(rd) => {
                    let mut children: Vec<PathBuf> = rd
                        .filter_map(|entry| match entry {
                            Ok(entry) => Some(entry.path()),
                            Err(error) => {
                                let _ = aiperf_core::terminal::output::emit_err(&format!(
                                    "Warning: failed to read an entry beneath {}: {error}\n",
                                    p.display()
                                ));
                                None
                            }
                        })
                        .collect();
                    children.sort();
                    for child in children {
                        if child.is_dir() && child.join(PROFILE_JSON).exists() {
                            run_dirs.push(child);
                        }
                    }
                }
                Err(error) => {
                    let _ = aiperf_core::terminal::output::emit_err(&format!(
                        "Warning: failed to list {}: {error}\n",
                        p.display()
                    ));
                }
            }
        }
    }
    run_dirs
}

/// Why a JSON artifact did not load. Kept typed so a caller can say whether the
/// artifact is absent or present-but-unreadable instead of conflating them.
#[derive(Debug)]
enum ArtifactLoadError {
    /// Nothing exists at the path, so there was nothing to read.
    NotFound,
    /// The path exists but the bytes could not be read or decoded. The message
    /// names the path and the concrete cause.
    Unreadable(String),
}

impl std::fmt::Display for ArtifactLoadError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotFound => formatter.write_str("artifact is absent"),
            Self::Unreadable(message) => formatter.write_str(message),
        }
    }
}

/// Load a summary artifact under its read budget. Callers report the concrete
/// refusal rather than relabelling unreadable or invalid artifacts as absent.
fn load_json(path: &Path) -> Result<Value, ArtifactLoadError> {
    load_json_with_limit(path, MAX_SUMMARY_EXPORT_BYTES)
}

/// Read one JSON artifact with an explicit budget, retaining its refusal cause
/// and distinguishing an absent artifact from an unreadable one.
fn load_json_with_limit(path: &Path, limit: u64) -> Result<Value, ArtifactLoadError> {
    let bytes = match aiperf_core::fsio::artifact_file::read_stream_bounded(path, limit) {
        Ok(bytes) => bytes,
        Err(BoundedReadError::Open(error)) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(ArtifactLoadError::NotFound);
        }
        Err(error) => {
            return Err(ArtifactLoadError::Unreadable(format!(
                "failed to read {}: {error}",
                path.display()
            )));
        }
    };
    serde_json::from_slice(&bytes).map_err(|error| {
        ArtifactLoadError::Unreadable(format!("failed to read {}: {error}", path.display()))
    })
}

fn extract_category(profile: &Value) -> Option<String> {
    let datasets = profile.get("input_config")?.get("datasets")?.as_array()?;
    for entry in datasets {
        // Custom/file datasets (e.g. SPEED-Bench) serialize their selector
        // under `datasets[].format`; public datasets (e.g. the spec_al_*
        // HuggingFace benchmarks) serialize it under `datasets[].dataset`. A
        // truthy non-string selector skips the entry entirely rather than
        // falling through, matching the upstream `or` + isinstance gate.
        let name = python_or(entry.get("format"), entry.get("dataset")).and_then(Value::as_str);
        if let Some(name) = name {
            for prefix in CATEGORY_PREFIXES {
                if let Some(cat) = name.strip_prefix(prefix) {
                    return Some(cat.to_string());
                }
            }
        }
    }
    None
}

fn extract_model(profile: &Value) -> String {
    profile
        .get("input_config")
        .and_then(|c| c.get("models"))
        .and_then(|m| m.get("items"))
        .and_then(Value::as_array)
        .and_then(|items| {
            items.iter().find_map(|e| {
                e.get("name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
            })
        })
        .unwrap_or_else(|| "unknown".to_string())
}

fn metric_stat(metrics: &Value, name: &str, stat: &str) -> Option<f64> {
    metrics
        .get(name)?
        .get("series")?
        .as_array()?
        .first()?
        .get("stats")?
        .get(stat)?
        .as_f64()
}

fn extract_accept_length(server: &Value) -> Option<f64> {
    let metrics = server.get("metrics")?;
    for name in ACCEPT_LENGTH_METRICS {
        if let Some(v) = metric_stat(metrics, name, "avg") {
            return Some(v);
        }
    }
    let accepted = metric_stat(metrics, "vllm:spec_decode_num_accepted_tokens", "total");
    let drafts = metric_stat(metrics, "vllm:spec_decode_num_drafts", "total");
    if let (Some(a), Some(d)) = (accepted, drafts)
        && d > 0.0
    {
        return Some(a / d + 1.0);
    }
    // Fuzzy fallback for engines we don't know by name yet. Require all three
    // of "spec", "accept", "length" in the metric name so we don't pick up
    // unrelated metrics like "request_acceptance_total_length".
    if let Some(obj) = metrics.as_object() {
        for (name, data) in obj {
            let lower = name.to_lowercase();
            if lower.contains("spec")
                && lower.contains("accept")
                && lower.contains("length")
                && let Some(v) = data
                    .get("series")
                    .and_then(Value::as_array)
                    .and_then(|s| s.first())
                    .and_then(|s| s.get("stats"))
                    .and_then(|s| s.get("avg"))
                    .and_then(Value::as_f64)
            {
                return Some(v);
            }
        }
    }
    None
}

fn extract_accept_rate(server: &Value) -> Option<f64> {
    let metrics = server.get("metrics")?;
    for name in ACCEPT_RATE_METRICS {
        if let Some(v) = metric_stat(metrics, name, "avg") {
            return Some(v);
        }
    }
    let accepted = metric_stat(metrics, "vllm:spec_decode_num_accepted_tokens", "total");
    let draft_tokens = metric_stat(metrics, "vllm:spec_decode_num_draft_tokens", "total");
    if let (Some(a), Some(d)) = (accepted, draft_tokens)
        && d > 0.0
    {
        return Some(a / d);
    }
    None
}

/// Extracts output-token-throughput `avg` from a flat v1-format `speed_bench_report.json`.
/// The flat shape skips anything lacking it; explicit schema validation at read
/// time would fail instead of silently skipping.
fn extract_throughput(profile: &Value) -> Option<f64> {
    profile.get("output_token_throughput")?.get("avg")?.as_f64()
}

/// Extract run-level per-request acceptance from the summary export.
///
/// Reads the token-weighted scalars AIPerf derives from the per-request
/// records, so the value matches what the records path computes for the same
/// run. Acceptance rate is stored as a percentage and returned as a 0..1
/// fraction to match the server-scrape path.
fn extract_summary_acceptance(profile: &Value, metric: AcceptanceMetric) -> Option<f64> {
    let entry = profile.get(metric.summary_tag())?;
    if !entry.is_object() {
        return None;
    }
    // A hand-edited or third-party export can carry a string or bool here,
    // which would reach the `{:.2}` formatting path and poison the report.
    let value = entry.get("avg")?.as_f64()?;
    Some(match metric {
        AcceptanceMetric::AcceptRate => value / 100.0,
        AcceptanceMetric::AcceptLength => value,
    })
}

/// Parse one records-export line and hand object records to `f`.
///
/// Silently skips blank and unparseable lines: a truncated final line is
/// normal for a run that was interrupted, and one bad record should not sink
/// the report.
fn parse_record_line(line: &[u8], f: &mut impl FnMut(Value)) {
    if line.iter().all(|b| b.is_ascii_whitespace()) {
        return;
    }
    let Ok(record) = serde_json::from_slice::<Value>(line) else {
        return;
    };
    if record.is_object() {
        f(record);
    }
}

/// Invoke `f` for each parsed object line of the run's per-request records
/// export, streaming the file instead of loading it whole.
///
/// An absent file simply means this run has no records source; the caller's
/// resolution chain names whatever source actually wins. Lines longer than
/// [`MAX_RECORD_LINE_BYTES`] are skipped like unparseable ones (see the cap's
/// rationale).
fn for_each_record(run_dir: &Path, mut f: impl FnMut(Value)) {
    let path = run_dir.join(PROFILE_JSONL);
    let Ok(file) = std::fs::File::open(&path) else {
        return;
    };
    let mut reader = BufReader::new(file);
    let mut line: Vec<u8> = Vec::new();
    // True once the current logical line crossed the byte cap; its remaining
    // bytes are discarded through the terminating newline.
    let mut dropping = false;
    loop {
        let available = match reader.fill_buf() {
            Ok(available) => available,
            Err(e) => {
                let _ = aiperf_core::terminal::output::emit_err(&format!(
                    "Warning: failed to read {}: {e}\n",
                    path.display()
                ));
                return;
            }
        };
        if available.is_empty() {
            if !dropping {
                parse_record_line(&line, &mut f);
            }
            return;
        }
        match available.iter().position(|b| *b == b'\n') {
            Some(pos) => {
                if !dropping {
                    line.extend_from_slice(&available[..pos]);
                    if line.len() <= MAX_RECORD_LINE_BYTES {
                        parse_record_line(&line, &mut f);
                    }
                }
                line.clear();
                dropping = false;
                reader.consume(pos + 1);
            }
            None => {
                if !dropping {
                    let remaining = MAX_RECORD_LINE_BYTES - line.len();
                    if available.len() > remaining {
                        line.clear();
                        dropping = true;
                    } else {
                        line.extend_from_slice(available);
                    }
                }
                let consumed = available.len();
                reader.consume(consumed);
            }
        }
    }
}

/// The category one record contributes to: its `metadata.source_kind` when
/// that is a non-empty string, else the run's fallback category. `None` skips
/// the record: a present-but-truthy non-string `source_kind` has no category
/// meaning (matching the upstream `or` + isinstance gate).
fn record_category(metadata: &Value, fallback_category: &str) -> Option<String> {
    match metadata.get("source_kind") {
        Some(kind) if value_is_truthy(kind) => kind.as_str().map(str::to_string),
        _ => Some(fallback_category.to_string()),
    }
}

/// Build a {category: value} mapping from one run's per-request records.
///
/// Records are grouped by `metadata.source_kind`, which SPEED-Bench runs set
/// to the row's category -- so a single run over an aggregate split produces
/// one entry per category. Runs whose loader sets no `source_kind` (the
/// `spec_al_*` public datasets, for instance) fall back to the run's own
/// dataset-derived category and produce a single entry.
///
/// Warmup records and error records are excluded: both are written to the same
/// JSONL but neither contributes to any other reported number.
fn acceptance_from_records(
    run_dir: &Path,
    metric: AcceptanceMetric,
    fallback_category: &str,
) -> BTreeMap<String, f64> {
    let mut totals: BTreeMap<String, AcceptanceTotals> = BTreeMap::new();
    let mut skipped = 0_u64;
    for_each_record(run_dir, |record| {
        let Some(spec) = record
            .get("spec_decode_acceptance")
            .filter(|v| v.is_object())
        else {
            return;
        };
        // Error records are exported with whatever partial acceptance data they
        // carried, but the metrics accumulator excludes them from the
        // spec-decode totals. Skipping them here keeps `records` agreeing with
        // `summary` on any run that had failures. A JSON null error counts as
        // absent.
        if record.get("error").is_some_and(|e| !e.is_null()) {
            return;
        }
        let Some(metadata) = record.get("metadata").filter(|v| v.is_object()) else {
            return;
        };
        let is_warmup = ["benchmark_phase", "phase_kind"]
            .iter()
            .any(|key| metadata.get(key).and_then(Value::as_str) == Some("warmup"));
        if is_warmup {
            return;
        }
        let Some(category) = record_category(metadata, fallback_category) else {
            return;
        };
        if totals.entry(category).or_default().add(spec).is_err() {
            skipped += 1;
        }
    });
    if skipped > 0 {
        let _ = aiperf_core::terminal::output::emit_err(&format!(
            "Warning: {}: skipped {skipped} malformed acceptance record(s); \
             reported values cover the remainder\n",
            run_dir.display()
        ));
    }
    totals
        .into_iter()
        .filter_map(|(category, total)| total.value(metric).map(|v| (category, v)))
        .collect()
}

/// Read whole-run acceptance from the scraped server metrics export.
fn acceptance_from_server(
    run_dir: &Path,
    metric: AcceptanceMetric,
    run_category: &str,
) -> BTreeMap<String, Option<f64>> {
    let path = run_dir.join(SERVER_METRICS_JSON);
    let server = match load_json_with_limit(&path, MAX_SERVER_METRICS_BYTES) {
        Ok(server) => server,
        // An absent scrape is the ordinary case: many runs never enable server
        // metrics. Say so plainly instead of describing a failed read.
        Err(ArtifactLoadError::NotFound) => {
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "Warning: no {SERVER_METRICS_JSON} in {}\n",
                run_dir.display()
            ));
            return BTreeMap::new();
        }
        Err(error) => {
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "Warning: {error}; server acceptance unavailable\n"
            ));
            return BTreeMap::new();
        }
    };
    let value = match metric {
        AcceptanceMetric::AcceptLength => extract_accept_length(&server),
        AcceptanceMetric::AcceptRate => extract_accept_rate(&server),
    };
    match value {
        Some(v) => BTreeMap::from([(run_category.to_string(), Some(v))]),
        None => BTreeMap::new(),
    }
}

/// Resolve one run's acceptance columns from the highest-fidelity source.
///
/// `auto` walks per-request records, then the run-level per-request metrics,
/// then the server scrape, taking the first that yields anything.
fn acceptance_values(
    run_dir: &Path,
    profile: &Value,
    metric: AcceptanceMetric,
    source: MetricSource,
    run_category: &str,
) -> BTreeMap<String, Option<f64>> {
    let mut values: BTreeMap<String, Option<f64>> = BTreeMap::new();
    let mut resolved = "none";
    // build_report gates on a recognized dataset selector before calling this:
    // find_run_dirs accepts any directory holding a profile export, so without
    // that an unrelated run sharing the parent directory would contribute its
    // own source_kind values (weka_main, ...) as SPEED-Bench categories.
    if matches!(source, MetricSource::Auto | MetricSource::Records) {
        values = acceptance_from_records(run_dir, metric, run_category)
            .into_iter()
            .map(|(category, value)| (category, Some(value)))
            .collect();
        if !values.is_empty() {
            resolved = "records";
        }
    }
    if values.is_empty()
        && matches!(source, MetricSource::Auto | MetricSource::Summary)
        && let Some(summarized) = extract_summary_acceptance(profile, metric)
    {
        values = BTreeMap::from([(run_category.to_string(), Some(summarized))]);
        resolved = "summary";
    }
    if values.is_empty() && matches!(source, MetricSource::Auto | MetricSource::Server) {
        values = acceptance_from_server(run_dir, metric, run_category);
        if !values.is_empty() {
            resolved = "server";
        }
    }
    // Under an explicit --source the provenance is already unambiguous; under
    // auto it is chosen per run directory, so a matrix assembled from several
    // runs can mix sources. Name the winner so that mixing is auditable rather
    // than invisible -- gauge-based server cells in particular are not
    // comparable value-for-value with token-weighted ones.
    if source == MetricSource::Auto {
        let _ = aiperf_core::terminal::output::emit_err(&format!(
            "{}: acceptance from {resolved}\n",
            run_dir.display()
        ));
    }
    // A run whose category is known but has no acceptance data anywhere still
    // contributes an empty cell, so the matrix shows which runs are missing
    // numbers instead of dropping them.
    if values.is_empty() {
        values.insert(run_category.to_string(), None);
    }
    values
}

type ReportMatrix = BTreeMap<String, BTreeMap<String, Option<f64>>>;

/// `{model: {category: value}}` matrix and pre-suppression presence (`build_report`).
///
/// A run directory usually contributes one column, but a SPEED-Bench run read
/// from per-request records contributes one column per category present in it.
fn build_report(
    run_dirs: &[PathBuf],
    metric: Metric,
    source: MetricSource,
) -> (ReportMatrix, bool) {
    let mut results: BTreeMap<String, BTreeMap<String, Option<f64>>> = BTreeMap::new();
    let mut present = BTreeSet::new();
    let mut skipped = 0;
    for run_dir in run_dirs {
        let profile = match load_json(&run_dir.join(PROFILE_JSON)) {
            Ok(profile) => profile,
            // Absent is not unreadable: say the artifact is missing rather than
            // reporting a failed read for a file that was never there.
            Err(ArtifactLoadError::NotFound) => {
                let _ = aiperf_core::terminal::output::emit_err(&format!(
                    "Warning: no {PROFILE_JSON} in {}, skipping\n",
                    run_dir.display()
                ));
                continue;
            }
            Err(error) => {
                let _ = aiperf_core::terminal::output::emit_err(&format!(
                    "Warning: {error}; skipping run\n"
                ));
                skipped += 1;
                continue;
            }
        };
        // An empty suffix (`speed_bench_` with nothing after it) is not a
        // category; the upstream falsy gate skips such a run entirely.
        let Some(run_category) = extract_category(&profile).filter(|c| !c.is_empty()) else {
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "Warning: cannot determine category from {}, skipping\n",
                run_dir.display()
            ));
            continue;
        };
        let model = extract_model(&profile);
        let values: BTreeMap<String, Option<f64>> = match metric {
            Metric::Acceptance(acceptance) => {
                acceptance_values(run_dir, &profile, acceptance, source, &run_category)
            }
            // Throughput is a rate over the whole run, so it cannot be split
            // per category inside a mixed run -- every category shares the same
            // window and the same server. One column per run, always.
            Metric::Throughput => BTreeMap::from([(run_category, extract_throughput(&profile))]),
        };
        let model_data = results.entry(model.clone()).or_default();
        for (category, value) in values {
            // A non-finite value is reported as absent, not rendered: AIPerf
            // emits explicit finite numbers, and `{:.2}` would otherwise write
            // `inf`/`NaN` into the CSV and the table. `inf` is reachable from
            // finite inputs on the server-scrape path (`accepted / drafts`
            // overflows when `drafts` is denormal-tiny), so filtering only
            // `NaN` is not enough.
            let key = (model.clone(), category.clone());
            if value.is_some_and(|v| !v.is_nan()) {
                present.insert(key);
            } else {
                present.remove(&key);
            }
            if value.is_some_and(|v| !v.is_finite()) {
                let _ = aiperf_core::terminal::output::emit_err(&format!(
                    "Warning: {}: category {category}: non-finite value suppressed; Overall covers finite categories only\n",
                    run_dir.display()
                ));
            }
            model_data.insert(category, value.filter(|v| v.is_finite()));
        }
    }
    if skipped > 0 {
        let _ = aiperf_core::terminal::output::emit_err(&format!(
            "Warning: skipped {skipped} run(s) with unreadable {PROFILE_JSON}\n"
        ));
    }
    (results, !present.is_empty())
}

fn detect_columns(results: &BTreeMap<String, BTreeMap<String, Option<f64>>>) -> Vec<String> {
    let all: BTreeSet<&String> = results.values().flat_map(|m| m.keys()).collect();
    let subset_of = |set: &[&str]| all.iter().all(|c| set.contains(&c.as_str()));
    let filtered = |order: &[&str]| -> Vec<String> {
        order
            .iter()
            .filter(|c| all.contains(&c.to_string()))
            .map(|c| c.to_string())
            .collect()
    };
    if subset_of(QUALITATIVE_CATEGORIES) {
        filtered(QUALITATIVE_CATEGORIES)
    } else if subset_of(THROUGHPUT_TIERS) {
        filtered(THROUGHPUT_TIERS)
    } else if subset_of(SPEC_AL_BENCHMARKS) {
        filtered(SPEC_AL_BENCHMARKS)
    } else {
        all.into_iter().cloned().collect()
    }
}

fn fmt2(v: Option<f64>) -> String {
    v.map(|x| format!("{x:.2}")).unwrap_or_default()
}

/// Macro-average of the categories present for one model; `None` when the model
/// has no value in any column, or when any input is non-finite.
///
/// `Overall` is computed at render time and is never a key in the per-model
/// dict, so the CSV and the table must derive it the same way or they disagree.
/// The pinned oracle is `statistics.mean` -- the exact rational mean rounded
/// once -- and the CSV is compared byte-exactly, so no intermediate rounding may
/// reach the emitted two decimals:
///
/// - summation is Neumaier-compensated, so `sum + correction` carries the exact
///   total to within a rounding of its last bits;
/// - the division residual `sum - quotient * count` is recovered with a fused
///   multiply-add, so the correction applied to `quotient` is exact rather than
///   itself rounded. The mean is compensated and accurate to about one ulp --
///   not guaranteed correctly rounded -- which is what the emitted two decimals
///   need. Dividing the already-rounded total instead double-rounds: the
///   ordinary three-category cells `[0.036, 0.119, 0.37]` mean exactly `0.175`,
///   which prints `0.17`, but `(sum + correction) / count` prints `0.18`;
/// - scaling happens only when the absolute sum could overflow, and the factor
///   is a power of two, so it is exact and the mean keeps the oracle's value.
///   Scaling also keeps opposite-sign finite extremes from overflowing an
///   intermediate delta.
fn overall(values: &[f64]) -> Option<f64> {
    if values.is_empty() || values.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let count = values.len() as f64;
    let largest = values.iter().map(|v| v.abs()).fold(0.0, f64::max);
    // The guard must cover the whole sequential sum, not one value: `count`
    // additions each near `largest` reach about `count * largest`, so the
    // threshold is `f64::MAX / (count * 2.0)` -- half the overflow bound, which
    // leaves room for the final additions' rounding. A threshold of
    // `f64::MAX / count` sits above the point where scaling must begin: for
    // `count` >= 17 cells at `next_down(f64::MAX / count)` the sum reached `inf`
    // even though the exact mean is finite, so `Overall` silently became `-`.
    // `>=`, not `>`: the threshold can round up to exactly `largest`, and
    // skipping the scale there lets the sum reach the overflow midpoint.
    // Dropping the mantissa leaves `2^floor(log2(largest))`, a power of two (so
    // dividing by it and multiplying back are exact) that is no larger than
    // `largest` (so every scaled value is below 2 and the scaled sum stays
    // bounded).
    let scale = if largest >= f64::MAX / (count * 2.0) {
        f64::from_bits((largest.to_bits() >> 52) << 52)
    } else {
        1.0
    };
    let mut sum: f64 = 0.0;
    let mut correction = 0.0;
    for value in values {
        let value = value / scale;
        let next = sum + value;
        correction += if sum.abs() >= value.abs() {
            (sum - next) + value
        } else {
            (value - next) + sum
        };
        sum = next;
    }
    let quotient = sum / count;
    // Exact `sum - quotient * count` in one rounding, so the mean below carries
    // the exact total instead of a re-rounded quotient.
    let residual = (-quotient).mul_add(count, sum);
    let mean = (quotient + (residual + correction) / count) * scale;
    mean.is_finite().then_some(mean)
}

/// Serialize the acceptance matrix as RFC 4180 CSV.
///
/// Written through [`crlf_csv_writer`], the single owner of the CSV dialect and
/// quoting rule every CSV sink built through `aiperf_results::export` shares. Minimal
/// quoting matches Python's `csv.writer`. A model name or
/// category containing a delimiter, double quote, or line break is quoted
/// rather than emitted raw, preserving its cell boundary. Unlike the table's
/// terminal-safe control-character escaping, CSV preserves those bytes inside
/// quotes.
fn write_csv(
    results: &BTreeMap<String, BTreeMap<String, Option<f64>>>,
    columns: &[String],
    output: &Path,
) -> anyhow::Result<()> {
    let write_error =
        |e: &dyn std::fmt::Display| anyhow::anyhow!("write {}: {e}", output.display());
    let mut writer = crlf_csv_writer(Vec::new());

    let mut header: Vec<&str> = Vec::with_capacity(columns.len() + 2);
    header.push("Model");
    header.extend(columns.iter().map(String::as_str));
    header.push("Overall");
    writer.write_record(&header).map_err(|e| write_error(&e))?;

    for (model, data) in results {
        let mut values = Vec::new();
        let mut cells: Vec<String> = Vec::with_capacity(columns.len() + 2);
        cells.push(model.clone());
        for col in columns {
            let v = data.get(col).copied().flatten();
            cells.push(fmt2(v));
            if let Some(x) = v {
                values.push(x);
            }
        }
        let mean = overall(&values);
        cells.push(fmt2(mean));
        writer.write_record(&cells).map_err(|e| write_error(&e))?;
    }

    let bytes = writer.into_inner().map_err(|e| write_error(&e))?;
    std::fs::write(output, bytes).map_err(|e| write_error(&e))?;
    aiperf_core::terminal::output::emit(&format!("CSV written to {}\n", output.display()))?;
    Ok(())
}

fn print_table(
    results: &BTreeMap<String, BTreeMap<String, Option<f64>>>,
    columns: &[String],
) -> anyhow::Result<()> {
    aiperf_core::terminal::output::emit(&render_table(results, columns))?;
    Ok(())
}

/// The acceptance matrix as text: a `Model` column, one column per category,
/// and `Overall`, with every cell right-aligned in its column.
///
/// Widths are measured in terminal cells *after* escaping, and with a
/// sequence-aware measure: a CJK model name, a combining accent, and
/// right-to-left text all occupy a different number of cells than they have
/// scalars or bytes. Padding by either of those shifts the numeric columns away
/// from the header, so every width and every pad comes from
/// [`aiperf::tui::text::display_width`].
///
/// Escaping follows the shared terminal policy: printable text (wide, combining
/// and non-joiner emoji glyphs included) is unchanged, while a ZWJ or any other
/// format character is escaped visibly. A ZWJ emoji such as `👨‍👩‍👧` therefore
/// renders and measures as `👨\u{200d}👩\u{200d}👧` (2 + 8 + 2 + 8 + 2 = 22
/// cells), not as one glyph.
fn render_table(
    results: &BTreeMap<String, BTreeMap<String, Option<f64>>>,
    columns: &[String],
) -> String {
    // Model names and category selectors come from the run's export, which can
    // carry a server-discovered model id (`GET /v1/models`). A raw control
    // character would break the row (`\n`) or drive the terminal (`\x1b`), so
    // every non-numeric cell is escaped before it is measured or padded.
    let escape = crate::tui::text::escape_control;
    let display_width = crate::tui::text::display_width;
    let mut header = vec!["Model".to_string()];
    header.extend(columns.iter().map(|column| escape(column)));
    header.push("Overall".to_string());
    let mut widths: Vec<usize> = header.iter().map(|h| display_width(h).max(8)).collect();
    widths[0] = widths[0].max(
        results
            .keys()
            .map(|model| display_width(&escape(model)))
            .max()
            .unwrap_or(8),
    );

    // `format!("{s:>w$}")` pads by scalar count, not by cells, so a wide glyph
    // would still come up short. Pad explicitly to the cell deficit.
    let rjust = |s: &str, w: usize| {
        let pad = w.saturating_sub(display_width(s));
        format!("{}{s}", " ".repeat(pad))
    };
    let cells: Vec<String> = header
        .iter()
        .zip(&widths)
        .map(|(h, w)| rjust(h, *w))
        .collect();
    let mut out = format!("{}\n", cells.join("  "));
    out.push_str(&format!(
        "{}\n",
        widths
            .iter()
            .map(|w| "-".repeat(*w))
            .collect::<Vec<_>>()
            .join("  ")
    ));
    for (model, data) in results {
        let mut row = vec![escape(model)];
        let mut values = Vec::new();
        for col in columns {
            let v = data.get(col).copied().flatten();
            row.push(
                v.map(|x| format!("{x:.2}"))
                    .unwrap_or_else(|| "-".to_string()),
            );
            if let Some(x) = v {
                values.push(x);
            }
        }
        let mean = overall(&values)
            .map(|mean| format!("{mean:.2}"))
            .unwrap_or_else(|| "-".to_string());
        row.push(mean);
        let line: Vec<String> = row.iter().zip(&widths).map(|(c, w)| rjust(c, *w)).collect();
        out.push_str(&format!("{}\n", line.join("  ")));
    }
    out
}

/// Whether a hyphen-leading argv token binds as a `--paths` value under the
/// oracle's grammar — cyclopts `is_option_like` (locked 4.23.2):
/// a hyphen-leading token is NOT option-like
/// (it binds) iff Python's `complex()` parses it (except the literal `-j`),
/// or `int(token, 0)` parses it (base-prefixed integers like `-0x10`), or it
/// is slice notation (`-2:`). Anything else (`-1..2`, `--format`) is
/// option-like and never binds.
fn binds_as_paths_value(token: &str) -> bool {
    if !token.starts_with('-') {
        return true;
    }
    is_python_number_like(token) || is_python_slice_like(token)
}

/// Python `complex()` accepts the decimal float grammar plus an imaginary
/// `j` suffix; `int(token, 0)` additionally accepts base-prefixed integers.
/// Underscores between digits are valid in both grammars.
fn is_python_number_like(token: &str) -> bool {
    let token = token.trim();
    if token.eq_ignore_ascii_case("-j") {
        return false;
    }
    let body = token.strip_suffix(['j', 'J']).unwrap_or(token);
    let normalized = strip_python_digit_underscores(body);
    if !normalized.is_empty() && normalized.parse::<f64>().is_ok() {
        return true;
    }
    let unsigned = normalized.strip_prefix(['-', '+']).unwrap_or(&normalized);
    let (radix, digits) = match unsigned
        .get(..2)
        .map(|prefix| prefix.to_ascii_lowercase())
        .as_deref()
    {
        Some("0x") => (16, &unsigned[2..]),
        Some("0o") => (8, &unsigned[2..]),
        Some("0b") => (2, &unsigned[2..]),
        _ => return false,
    };
    !digits.is_empty() && u64::from_str_radix(digits, radix).is_ok()
}

/// Python allows single underscores between digits in numeric literals.
fn strip_python_digit_underscores(token: &str) -> String {
    let bytes = token.as_bytes();
    let mut out = String::with_capacity(token.len());
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'_'
            && i > 0
            && i + 1 < bytes.len()
            && bytes[i - 1].is_ascii_digit()
            && bytes[i + 1].is_ascii_digit()
        {
            continue;
        }
        out.push(b as char);
    }
    out
}

/// Python slice notation (cyclopts `_slice`): two or
/// three colon-separated fields, each empty or a base-10 integer.
fn is_python_slice_like(token: &str) -> bool {
    let parts: Vec<&str> = token.split(':').collect();
    (2..=3).contains(&parts.len())
        && parts.iter().all(|part| {
            part.trim().is_empty()
                || strip_python_digit_underscores(part.trim())
                    .parse::<i64>()
                    .is_ok()
        })
}

/// Bind one `--paths` value with the oracle's cyclopts list coercion
/// (locked 4.23.2): a token whose
/// trimmed text starts with `[` MUST parse as a JSON list (malformed JSON
/// and non-list JSON are refusals, never a literal path); an empty list
/// binds the empty list explicitly; elements convert with Python's `str()`
/// (booleans capitalize); a null element is a refusal. Any other token binds
/// as one literal path.
fn push_paths_value(named: &mut Vec<PathBuf>, empty: &mut bool, value: &str) -> anyhow::Result<()> {
    let trimmed = value.trim_start();
    if !trimmed.starts_with('[') {
        named.push(PathBuf::from(value));
        return Ok(());
    }
    let parsed = serde_json::from_str::<serde_json::Value>(trimmed).map_err(|_| {
        aiperf_core::terminal::output::usage_error(format!(
            "--paths value {value:?} starts with '[' but is not a valid JSON list"
        ))
    })?;
    let serde_json::Value::Array(items) = parsed else {
        return Err(aiperf_core::terminal::output::usage_error(format!(
            "--paths value {value:?} starts with '[' but is not a JSON list"
        )));
    };
    if items.is_empty() {
        *empty = true;
        return Ok(());
    }
    for item in items {
        match item {
            serde_json::Value::String(text) => named.push(PathBuf::from(text)),
            serde_json::Value::Bool(flag) => {
                named.push(PathBuf::from(if flag { "True" } else { "False" }));
            }
            serde_json::Value::Null => {
                return Err(aiperf_core::terminal::output::usage_error(format!(
                    "--paths value {value:?} contains a null element, which cannot name a path"
                )));
            }
            other => named.push(PathBuf::from(other.to_string())),
        }
    }
    Ok(())
}

/// The oracle's cyclopts boolean spellings (locked 4.23.2),
/// case-insensitive; anything else is a
/// coercion refusal.
fn parse_empty_paths_flag(value: &str) -> anyhow::Result<bool> {
    match value.to_ascii_lowercase().as_str() {
        "yes" | "y" | "1" | "true" | "t" => Ok(true),
        "no" | "n" | "0" | "false" | "f" => Ok(false),
        _ => Err(aiperf_core::terminal::output::usage_error(format!(
            "--empty-paths value {value:?} is not a boolean spelling \
             (true/false, yes/no, 1/0, t/f, y/n)"
        ))),
    }
}

/// Split the oracle's named forms of the positional `PATHS` off the raw argv.
///
/// The pinned oracle's cyclopts surface (locked cyclopts 4.23.2) binds the
/// `paths` list positionally OR by name: each `--paths` occurrence binds
/// EXACTLY ONE value (`--paths A B` leaves B unbound and is rejected;
/// `--paths A --paths` is rejected for the value-less occurrence), the
/// `=` form binds one token, a trimmed token starting with `[` is JSON-list
/// coerced (every element contributes; `[]` binds the list explicitly
/// empty; malformed or non-list JSON is refused), hyphen-leading values bind
/// only through cyclopts' number/slice recognition, and `--empty-paths`
/// (plus its `=<bool>` spellings) binds the list empty while a false
/// spelling is a no-op. Clap cannot spell one argument both positionally
/// and by name, and the canonical surface rejects a duplicate `paths`
/// long, so this leaf pre-parses the named forms before the canonical
/// surface sees the argv.
///
/// The port is deliberately approximate at the pathological tail:
/// complex-with-imaginary spellings (`-1+2j`), underscore-bearing
/// base-prefixed integers (`-0x_FF`), bignum-range integers, and
/// Python-repr serialization of non-scalar JSON elements diverge from
/// Python AIPerf; a known limitation for exotic coercions.
///
/// Returns the residual argv (named forms removed), the values bound through
/// `--paths`, and whether an empty binding was requested. A `--` terminator
/// ends named-form recognition: later tokens stay positional even when they
/// spell `--paths` (the battery's `dashdash` row pins `--` forwarding). A
/// value-less `--paths` is a usage error unless help is being requested
/// (the GNU help-wins convention `wants_help_anywhere` documents).
fn split_named_paths(args: &[String]) -> anyhow::Result<(Vec<String>, Vec<PathBuf>, bool)> {
    let help = crate::common::clap_output::wants_help_anywhere(args);
    let mut rest = Vec::with_capacity(args.len());
    let mut named: Vec<PathBuf> = Vec::new();
    let mut empty = false;
    let mut after_dashdash = false;
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if after_dashdash {
            rest.push(arg.clone());
            i += 1;
            continue;
        }
        if arg == "--" {
            after_dashdash = true;
            rest.push(arg.clone());
            i += 1;
            continue;
        }
        if arg == "--empty-paths" {
            empty = true;
            i += 1;
            continue;
        }
        if let Some(value) = arg.strip_prefix("--empty-paths=") {
            if parse_empty_paths_flag(value)? {
                empty = true;
            }
            i += 1;
            continue;
        }
        if arg == "--paths" {
            i += 1;
            // Exactly one value per occurrence; a second plain token stays
            // positional and the mixed-form check in run() rejects it.
            match args.get(i) {
                Some(value) if binds_as_paths_value(value) => {
                    push_paths_value(&mut named, &mut empty, value)?;
                    i += 1;
                }
                _ if help => {}
                _ => {
                    return Err(aiperf_core::terminal::output::usage_error(
                        "--paths requires a value for each occurrence",
                    ));
                }
            }
            continue;
        }
        if let Some(value) = arg.strip_prefix("--paths=") {
            push_paths_value(&mut named, &mut empty, value)?;
            i += 1;
            continue;
        }
        rest.push(arg.clone());
        i += 1;
    }
    Ok((rest, named, empty))
}

/// Run `aiperf speed-bench-report <paths...> [--output P] [--format F] [--metric M] [--source S]`.
pub fn run(args: &[String]) -> anyhow::Result<i32> {
    let (args, named_paths, empty_paths) = split_named_paths(args)?;
    let Some(args) = crate::command_line::parse_canonical::<
        crate::canonical_options::commands::CanonicalSpeedBenchReportArgs,
    >("aiperf speed-bench-report", &args)?
    else {
        return Ok(0);
    };
    let mut paths = args.paths;
    // The oracle binds `paths` once: positionally OR by name. Mixing the
    // forms leaves the positionals unbound there ("Unused Tokens" usage
    // rejection); the native policy rejects the mix as a usage error too.
    if empty_paths && (!paths.is_empty() || !named_paths.is_empty()) {
        return Err(aiperf_core::terminal::output::usage_error(
            "an empty PATHS binding (--empty-paths or --paths=[]) cannot be combined with PATHS values",
        ));
    }
    if !named_paths.is_empty() && !paths.is_empty() {
        return Err(aiperf_core::terminal::output::usage_error(
            "PATHS given both positionally and via --paths",
        ));
    }
    if !named_paths.is_empty() {
        paths = named_paths;
    }
    let output = args
        .output
        .unwrap_or_else(|| PathBuf::from("speed_bench_report.csv"));
    let format = args.format.unwrap_or_else(|| "both".to_string());
    let metric = args.metric.unwrap_or_else(|| "accept_length".to_string());
    let source = args.source.unwrap_or_else(|| "auto".to_string());
    let metric = Metric::parse(&metric)?;
    let source = MetricSource::parse(&source)?;
    if !matches!(format.as_str(), "csv" | "table" | "both") {
        return Err(aiperf_core::terminal::output::usage_error(format!(
            "invalid --format {format:?}: expected csv, table, or both"
        )));
    }

    // Missing required <PATHS> is an argv-alone rejection: usage exit 2 —
    // unless `--empty-paths` bound the list empty explicitly, which the
    // oracle accepts at argv and rejects at runtime with its generic
    // no-run-directories error.
    if paths.is_empty() {
        if empty_paths {
            let _ = aiperf_core::terminal::output::emit_err(
                "Error: no aiperf run directories found.\n",
            );
            return Ok(1);
        }
        return Err(aiperf_core::terminal::output::usage_error(
            "speed-bench-report requires at least one run directory",
        ));
    }

    let run_dirs = find_run_dirs(&paths);
    if run_dirs.is_empty() {
        // Name what was scanned; a bare "none found" leaves
        // the user guessing whether the path was wrong or the runs are
        // missing their export files.
        let _ = aiperf_core::terminal::output::emit_err(&format!(
            "Error: no aiperf run directories found under {}.\n",
            paths
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ));
        return Ok(1);
    }
    aiperf_core::terminal::output::emit(&format!("Found {} run directories.\n", run_dirs.len()))?;
    // Presence precedes finite-only rendering: an extracted infinite ratio is
    // degraded data, not a missing run. Preserve the oracle's successful exit.
    let (results, has_value) = build_report(&run_dirs, metric, source);
    if !has_value {
        let _ =
            aiperf_core::terminal::output::emit_err("Error: no SPEED-Bench results extracted.\n");
        return Ok(1);
    }
    let columns = detect_columns(&results);
    if format == "table" || format == "both" {
        print_table(&results, &columns)?;
    }
    if format == "csv" || format == "both" {
        write_csv(&results, &columns, &output)?;
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A summary export larger than the cap is refused with a warning that
    /// names the file, the size found and the limit, and yields no value —
    /// instead of being slurped whole.
    #[test]
    fn load_json_refuses_a_file_over_the_byte_cap() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("wrong-artifact.json");
        let body = r#"{"request_throughput": {"unit": "requests/sec", "avg": 1.0}}"#;
        std::fs::write(&path, body).expect("write");
        let limit = (body.len() - 1) as u64;
        let error = load_json_with_limit(&path, limit).expect_err("a file over the cap is refused");
        let error = error.to_string();
        assert!(error.contains("wrong-artifact.json"), "{error}");
        assert!(error.contains(&format!("{} bytes", body.len())), "{error}");
        assert!(error.contains(&format!("{limit}-byte limit")), "{error}");
    }

    /// An absent artifact is a distinct outcome from an unreadable one: callers
    /// word it as missing rather than reporting a failed read.
    #[test]
    fn load_json_reports_an_absent_artifact_as_not_found() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("absent.json");
        assert!(matches!(
            load_json_with_limit(&path, 1024),
            Err(ArtifactLoadError::NotFound)
        ));
    }

    /// The workflow a regular-file-only reader would refuse: a summary export
    /// fed from a process substitution is a FIFO and must still load.
    #[cfg(unix)]
    #[test]
    fn load_json_accepts_a_fifo() {
        use std::io::Write;
        let dir = tempfile::tempdir().expect("tempdir");
        let fifo = dir.path().join("summary.fifo");
        let name = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
        let writer_path = fifo.clone();
        let writer = std::thread::spawn(move || {
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .open(&writer_path)
                .unwrap();
            file.write_all(br#"{"request_throughput": {"unit": "requests/sec", "avg": 2.0}}"#)
                .unwrap();
        });
        let value = load_json(&fifo).expect("a FIFO summary export must load");
        assert_eq!(value["request_throughput"]["avg"], 2.0);
        writer.join().unwrap();
    }

    fn spec(accepted: u64, drafted: u64, steps: u64) -> Value {
        json!({
            "num_accepted_draft_tokens": accepted,
            "num_draft_tokens": drafted,
            "num_spec_steps": steps,
        })
    }

    fn acceptance_record(metadata: Value, accepted: u64, drafted: u64, steps: u64) -> Value {
        json!({
            "spec_decode_acceptance": spec(accepted, drafted, steps),
            "metadata": metadata,
        })
    }

    /// Construct a `{metrics: {name: {series: [{stats}]}}}` server export.
    fn server_metric(name: &str, stats: Value) -> Value {
        json!({"metrics": {name: {"series": [{"stats": stats}]}}})
    }

    fn write_records(run_dir: &Path, lines: &[String]) {
        std::fs::create_dir_all(run_dir).expect("mkdir");
        std::fs::write(run_dir.join(PROFILE_JSONL), lines.join("\n") + "\n").expect("write jsonl");
    }

    fn profile_json(model: &str, selector: &str) -> String {
        json!({
            "input_config": {
                "models": {"items": [{"name": model}]},
                "datasets": [{"format": selector}],
            }
        })
        .to_string()
    }

    fn write_profile(run_dir: &Path, profile: &str) {
        std::fs::create_dir_all(run_dir).expect("mkdir");
        std::fs::write(run_dir.join(PROFILE_JSON), profile).expect("write profile");
    }

    #[test]
    fn totals_validate_all_counters_before_mutating() {
        let mut totals = AcceptanceTotals::default();
        totals.add(&spec(2, 4, 2)).expect("valid record");
        // A float counter is rejected and must not leave earlier fields applied.
        let bad = json!({
            "num_accepted_draft_tokens": 5,
            "num_draft_tokens": 6,
            "num_spec_steps": 1.5,
        });
        assert_eq!(
            totals.add(&bad),
            Err(MalformedAcceptance::NonInteger),
            "float counter"
        );
        let boolean = json!({
            "num_accepted_draft_tokens": true,
            "num_draft_tokens": 6,
            "num_spec_steps": 1,
        });
        assert_eq!(
            totals.add(&boolean),
            Err(MalformedAcceptance::NonInteger),
            "bool counter"
        );
        let negative = json!({
            "num_accepted_draft_tokens": 1,
            "num_draft_tokens": 2,
            "num_spec_steps": -1,
        });
        assert_eq!(
            totals.add(&negative),
            Err(MalformedAcceptance::NonInteger),
            "negative counter"
        );
        let missing = json!({"num_accepted_draft_tokens": 1});
        assert_eq!(
            totals.add(&missing),
            Err(MalformedAcceptance::NonInteger),
            "missing counter"
        );
        assert_eq!(
            totals.add(&spec(5, 4, 1)),
            Err(MalformedAcceptance::AcceptedExceedsDrafted),
            "accepted above drafted"
        );
        assert_eq!(totals.accepted, 2);
        assert_eq!(totals.drafted, 4);
        assert_eq!(totals.steps, 2);
    }

    #[test]
    fn totals_values_are_token_weighted() {
        let mut totals = AcceptanceTotals::default();
        assert_eq!(totals.value(AcceptanceMetric::AcceptLength), None);
        assert_eq!(totals.value(AcceptanceMetric::AcceptRate), None);
        totals.add(&spec(3, 6, 2)).expect("valid");
        assert_eq!(totals.value(AcceptanceMetric::AcceptLength), Some(2.5));
        assert_eq!(totals.value(AcceptanceMetric::AcceptRate), Some(0.5));
    }

    /// Asymmetric counters distinguish the correct widened rate (0.5) from
    /// release-mode u64 wrapping (~1.0), as well as debug-mode overflow.
    #[test]
    fn totals_do_not_overflow_on_large_counters() {
        let mut totals = AcceptanceTotals::default();
        let max = u64::MAX;
        totals.add(&spec(max, max, max)).expect("first record");
        totals.add(&spec(0, max, 0)).expect("second record");
        assert_eq!(
            totals.value(AcceptanceMetric::AcceptLength),
            Some(2.0),
            "accepted/steps is 1.0, so length is 2.0"
        );
        // A u64 release build wraps only the denominator, yielding ~1, not 0.5.
        assert_eq!(totals.value(AcceptanceMetric::AcceptRate), Some(0.5));
    }

    #[test]
    fn records_aggregate_unequal_weight_categories() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Per-request averaging would give (3.0 + 1.3333) / 2 = 2.1667;
        // token weighting gives 1 + 3/4 = 1.75.
        write_records(
            dir.path(),
            &[
                acceptance_record(json!({"source_kind": "coding"}), 2, 4, 1).to_string(),
                acceptance_record(json!({"source_kind": "coding"}), 1, 3, 3).to_string(),
                acceptance_record(json!({"source_kind": "math"}), 1, 4, 2).to_string(),
            ],
        );
        let lengths =
            acceptance_from_records(dir.path(), AcceptanceMetric::AcceptLength, "qualitative");
        assert_eq!(lengths.len(), 2);
        assert!((lengths["coding"] - 1.75).abs() < 1e-12, "{lengths:?}");
        assert!((lengths["math"] - 1.5).abs() < 1e-12, "{lengths:?}");
        let rates =
            acceptance_from_records(dir.path(), AcceptanceMetric::AcceptRate, "qualitative");
        assert!((rates["coding"] - 3.0 / 7.0).abs() < 1e-12, "{rates:?}");
        assert!((rates["math"] - 0.25).abs() < 1e-12, "{rates:?}");
    }

    #[test]
    fn records_skip_warmup_error_malformed_and_unattributable() {
        let dir = tempfile::tempdir().expect("tempdir");
        let lines = vec![
            acceptance_record(json!({"source_kind": "coding"}), 1, 2, 1).to_string(),
            // Warmup by phase or phase kind never contributes.
            acceptance_record(
                json!({"source_kind": "coding", "benchmark_phase": "warmup"}),
                9,
                9,
                9,
            )
            .to_string(),
            acceptance_record(
                json!({"source_kind": "coding", "phase_kind": "warmup"}),
                9,
                9,
                9,
            )
            .to_string(),
            // Error records are excluded; an explicit JSON null error counts as absent.
            json!({
                "spec_decode_acceptance": spec(9, 9, 9),
                "error": {"code": 500},
                "metadata": {"source_kind": "coding"},
            })
            .to_string(),
            json!({
                "spec_decode_acceptance": spec(1, 4, 2),
                "error": null,
                "metadata": {"source_kind": "math"},
            })
            .to_string(),
            // Non-dict spec or metadata never contribute.
            json!({"spec_decode_acceptance": "nope", "metadata": {}}).to_string(),
            json!({"spec_decode_acceptance": spec(9, 9, 9), "metadata": "oops"}).to_string(),
            // Malformed counters count as skipped (warning asserted in e2e).
            json!({
                "spec_decode_acceptance": {
                    "num_accepted_draft_tokens": 1.5,
                    "num_draft_tokens": 2,
                    "num_spec_steps": 1,
                },
                "metadata": {"source_kind": "coding"},
            })
            .to_string(),
            // A truthy non-string source_kind has no category meaning.
            acceptance_record(json!({"source_kind": 5}), 9, 9, 9).to_string(),
            // Falsy source_kind values fall back to the run category.
            acceptance_record(json!({"source_kind": ""}), 5, 10, 5).to_string(),
            acceptance_record(json!({}), 0, 2, 1).to_string(),
            // Blank, unparseable, and non-dict lines are silently skipped.
            String::new(),
            "   ".to_string(),
            "not json at all".to_string(),
            "[1, 2, 3]".to_string(),
        ];
        write_records(dir.path(), &lines);
        let lengths = acceptance_from_records(dir.path(), AcceptanceMetric::AcceptLength, "misc");
        assert_eq!(lengths.len(), 3, "{lengths:?}");
        assert!((lengths["coding"] - 2.0).abs() < 1e-12, "{lengths:?}");
        assert!((lengths["math"] - 1.5).abs() < 1e-12, "{lengths:?}");
        // Fallback bucket: (5,10,5) + (0,2,1) = (5,12,6).
        assert!(
            (lengths["misc"] - (1.0 + 5.0 / 6.0)).abs() < 1e-12,
            "{lengths:?}"
        );
        let rates = acceptance_from_records(dir.path(), AcceptanceMetric::AcceptRate, "misc");
        assert!((rates["misc"] - 5.0 / 12.0).abs() < 1e-12, "{rates:?}");
    }

    #[test]
    fn records_skip_oversized_lines() {
        let dir = tempfile::tempdir().expect("tempdir");
        let oversized = "x".repeat(MAX_RECORD_LINE_BYTES + 8);
        write_records(
            dir.path(),
            &[
                oversized,
                acceptance_record(json!({"source_kind": "coding"}), 1, 2, 1).to_string(),
            ],
        );
        let lengths =
            acceptance_from_records(dir.path(), AcceptanceMetric::AcceptLength, "qualitative");
        assert_eq!(lengths.len(), 1);
        assert!((lengths["coding"] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn summary_acceptance_reads_run_level_scalars() {
        let profile = json!({
            "spec_decode_token_weighted_acceptance_length": {"avg": 3.25},
            "spec_decode_overall_draft_acceptance_rate": {"avg": 56.25},
        });
        assert_eq!(
            extract_summary_acceptance(&profile, AcceptanceMetric::AcceptLength),
            Some(3.25)
        );
        assert_eq!(
            extract_summary_acceptance(&profile, AcceptanceMetric::AcceptRate),
            Some(0.5625)
        );
        // Integer averages are accepted too.
        let integer = json!({"spec_decode_token_weighted_acceptance_length": {"avg": 3}});
        assert_eq!(
            extract_summary_acceptance(&integer, AcceptanceMetric::AcceptLength),
            Some(3.0)
        );
        // Strings, bools, missing averages, and non-dict entries yield nothing.
        let stringy = json!({"spec_decode_token_weighted_acceptance_length": {"avg": "3.25"}});
        assert_eq!(
            extract_summary_acceptance(&stringy, AcceptanceMetric::AcceptLength),
            None
        );
        let boolean = json!({"spec_decode_token_weighted_acceptance_length": {"avg": true}});
        assert_eq!(
            extract_summary_acceptance(&boolean, AcceptanceMetric::AcceptLength),
            None
        );
        let bare = json!({"spec_decode_token_weighted_acceptance_length": {}});
        assert_eq!(
            extract_summary_acceptance(&bare, AcceptanceMetric::AcceptLength),
            None
        );
        let scalar = json!({"spec_decode_token_weighted_acceptance_length": 3.25});
        assert_eq!(
            extract_summary_acceptance(&scalar, AcceptanceMetric::AcceptLength),
            None
        );
    }

    #[test]
    fn source_resolution_prefers_records_then_summary_then_server() {
        let dir = tempfile::tempdir().expect("tempdir");
        let run = dir.path().join("modelA-coding");
        std::fs::create_dir_all(&run).expect("mkdir");
        let mut profile: Value =
            serde_json::from_str(&profile_json("modelA", "speed_bench_coding")).expect("profile");
        profile["spec_decode_token_weighted_acceptance_length"] = json!({"avg": 3.25});
        std::fs::write(run.join(PROFILE_JSON), profile.to_string()).expect("write profile");
        write_records(
            &run,
            &[acceptance_record(json!({"source_kind": "coding"}), 1, 2, 1).to_string()],
        );
        std::fs::write(
            run.join(SERVER_METRICS_JSON),
            json!({"metrics": {"sglang:spec_accept_length": {"series": [{"stats": {"avg": 3.75}}]}}})
                .to_string(),
        )
        .expect("write server metrics");

        let by_source = |source: MetricSource| {
            build_report(
                std::slice::from_ref(&run),
                Metric::Acceptance(AcceptanceMetric::AcceptLength),
                source,
            )
            .0
        };
        let cell = |source: MetricSource| by_source(source)["modelA"]["coding"];
        assert_eq!(cell(MetricSource::Records), Some(2.0));
        assert_eq!(cell(MetricSource::Summary), Some(3.25));
        assert_eq!(cell(MetricSource::Server), Some(3.75));
        assert_eq!(cell(MetricSource::Auto), Some(2.0), "auto takes records");
    }

    #[test]
    fn forced_records_on_summary_only_run_contributes_empty_cell() {
        let dir = tempfile::tempdir().expect("tempdir");
        let run = dir.path().join("modelA-coding");
        let mut profile: Value =
            serde_json::from_str(&profile_json("modelA", "speed_bench_coding")).expect("profile");
        profile["spec_decode_token_weighted_acceptance_length"] = json!({"avg": 3.25});
        write_profile(&run, &profile.to_string());
        let (results, _) = build_report(
            std::slice::from_ref(&run),
            Metric::Acceptance(AcceptanceMetric::AcceptLength),
            MetricSource::Records,
        );
        assert_eq!(results["modelA"]["coding"], None);
    }

    #[test]
    fn gauge_wins_over_counters_on_the_server_path() {
        let server = json!({
            "metrics": {
                "sglang:spec_accept_length": {"series": [{"stats": {"avg": 3.75}}]},
                "sglang:spec_accept_rate": {"series": [{"stats": {"avg": 0.8}}]},
                "vllm:spec_decode_num_accepted_tokens": {"series": [{"stats": {"total": 100.0}}]},
                "vllm:spec_decode_num_drafts": {"series": [{"stats": {"total": 10.0}}]},
                "vllm:spec_decode_num_draft_tokens": {"series": [{"stats": {"total": 50.0}}]},
            }
        });
        assert_eq!(extract_accept_length(&server), Some(3.75));
        assert_eq!(extract_accept_rate(&server), Some(0.8));
        // Without the gauges the vLLM counter ratios are used.
        let counters_only = json!({
            "metrics": {
                "vllm:spec_decode_num_accepted_tokens": {"series": [{"stats": {"total": 100.0}}]},
                "vllm:spec_decode_num_drafts": {"series": [{"stats": {"total": 10.0}}]},
                "vllm:spec_decode_num_draft_tokens": {"series": [{"stats": {"total": 50.0}}]},
            }
        });
        assert_eq!(extract_accept_length(&counters_only), Some(11.0));
        assert_eq!(extract_accept_rate(&counters_only), Some(2.0));
    }

    // Ports of upstream test_extract_accept_length_fuzzy_fallback_*: the
    // engine-agnostic scan requires all three of "spec", "accept", "length".
    #[test]
    fn accept_length_fuzzy_fallback_matches_spec_metric() {
        let server = server_metric("custom_engine_spec_accept_length", json!({"avg": 1.8}));
        assert_eq!(extract_accept_length(&server), Some(1.8));
    }

    #[test]
    fn accept_length_fuzzy_fallback_ignores_non_spec_metric() {
        // Mentions accept+length but is not a speculative-decoding metric.
        let server = server_metric("request_acceptance_total_length", json!({"avg": 99.0}));
        assert_eq!(extract_accept_length(&server), None);
    }

    // Ports of upstream test_extract_accept_length_vllm_zero_drafts_falls_through
    // and test_extract_accept_rate_zero_draft_tokens_returns_none: a zero
    // counter denominator skips the ratio branch in both server extractors.
    #[test]
    fn accept_length_zero_drafts_falls_through_to_none() {
        // Zero drafts falls through to the fuzzy scan, which matches neither
        // vLLM counter name ("length" appears in neither).
        let server = json!({
            "metrics": {
                "vllm:spec_decode_num_accepted_tokens": {"series": [{"stats": {"total": 100.0}}]},
                "vllm:spec_decode_num_drafts": {"series": [{"stats": {"total": 0.0}}]},
            }
        });
        assert_eq!(extract_accept_length(&server), None);
    }

    #[test]
    fn accept_rate_zero_draft_tokens_returns_none() {
        let server = json!({
            "metrics": {
                "vllm:spec_decode_num_accepted_tokens": {"series": [{"stats": {"total": 100.0}}]},
                "vllm:spec_decode_num_draft_tokens": {"series": [{"stats": {"total": 0.0}}]},
            }
        });
        assert_eq!(extract_accept_rate(&server), None);
    }

    // Ports of the non-qualitative upstream test_detect_columns_* branches.
    #[test]
    fn detect_columns_orders_throughput_tiers() {
        let results = BTreeMap::from([(
            "model-a".to_string(),
            BTreeMap::from([
                ("high_entropy".to_string(), Some(1.0)),
                ("low_entropy".to_string(), Some(2.0)),
                ("mixed".to_string(), Some(3.0)),
            ]),
        )]);
        assert_eq!(
            detect_columns(&results),
            vec!["low_entropy", "mixed", "high_entropy"]
        );
    }

    #[test]
    fn detect_columns_orders_spec_al_canonically() {
        // spec_al benchmarks render gsm8k -> mtbench -> humaneval -> mbpp,
        // not alphabetically.
        let results = BTreeMap::from([(
            "model-a".to_string(),
            BTreeMap::from([
                ("mbpp".to_string(), Some(1.0)),
                ("gsm8k".to_string(), Some(2.0)),
                ("mtbench".to_string(), Some(3.0)),
                ("humaneval".to_string(), Some(4.0)),
            ]),
        )]);
        assert_eq!(
            detect_columns(&results),
            vec!["gsm8k", "mtbench", "humaneval", "mbpp"]
        );
    }

    #[test]
    fn detect_columns_mixed_categories_fall_back_to_sorted() {
        // Mixing a qualitative category with a throughput tier defeats every
        // curated subset check, so the columns sort alphabetically.
        let results = BTreeMap::from([(
            "model-a".to_string(),
            BTreeMap::from([
                ("coding".to_string(), Some(1.0)),
                ("mixed".to_string(), Some(2.0)),
            ]),
        )]);
        assert_eq!(detect_columns(&results), vec!["coding", "mixed"]);
    }

    #[test]
    fn detect_columns_empty_results_returns_empty() {
        assert!(detect_columns(&BTreeMap::new()).is_empty());
    }

    #[test]
    fn throughput_is_one_whole_run_column() {
        let dir = tempfile::tempdir().expect("tempdir");
        let run = dir.path().join("modelA-qualitative");
        write_records(
            &run,
            &[
                acceptance_record(json!({"source_kind": "coding"}), 1, 2, 1).to_string(),
                acceptance_record(json!({"source_kind": "math"}), 1, 4, 2).to_string(),
            ],
        );
        let mut profile: Value =
            serde_json::from_str(&profile_json("modelA", "speed_bench_qualitative"))
                .expect("profile");
        profile["output_token_throughput"] = json!({"avg": 42.5});
        write_profile(&run, &profile.to_string());
        let (results, _) = build_report(
            std::slice::from_ref(&run),
            Metric::Throughput,
            MetricSource::Auto,
        );
        let model = &results["modelA"];
        assert_eq!(model.len(), 1, "throughput never splits per category");
        assert_eq!(model["qualitative"], Some(42.5));
    }

    #[test]
    fn run_without_acceptance_data_contributes_empty_cell() {
        let dir = tempfile::tempdir().expect("tempdir");
        let run = dir.path().join("modelA-coding");
        write_profile(&run, &profile_json("modelA", "speed_bench_coding"));
        let (results, _) = build_report(
            std::slice::from_ref(&run),
            Metric::Acceptance(AcceptanceMetric::AcceptLength),
            MetricSource::Auto,
        );
        assert_eq!(results["modelA"]["coding"], None);
    }

    #[test]
    fn empty_category_suffix_skips_the_run() {
        let dir = tempfile::tempdir().expect("tempdir");
        let run = dir.path().join("modelA-empty");
        write_profile(&run, &profile_json("modelA", "speed_bench_"));
        let (results, _) = build_report(
            std::slice::from_ref(&run),
            Metric::Acceptance(AcceptanceMetric::AcceptLength),
            MetricSource::Auto,
        );
        assert!(results.is_empty(), "{results:?}");
    }

    #[test]
    fn extract_category_matches_upstream_or_gate() {
        // A null or empty `format` falls through to `dataset`.
        let fallback = json!({
            "input_config": {"datasets": [{"format": null, "dataset": "spec_al_gsm8k"}]}
        });
        assert_eq!(extract_category(&fallback).as_deref(), Some("gsm8k"));
        // A truthy non-string selector skips the entry instead of falling through.
        let truthy = json!({
            "input_config": {"datasets": [{"format": 5, "dataset": "spec_al_gsm8k"}]}
        });
        assert_eq!(extract_category(&truthy), None);
        let empty = json!({
            "input_config": {"datasets": [{"format": "", "dataset": "spec_al_mtbench"}]}
        });
        assert_eq!(extract_category(&empty).as_deref(), Some("mtbench"));
    }

    #[test]
    fn csv_bytes_keep_empty_cells_and_mean_overall() {
        let dir = tempfile::tempdir().expect("tempdir");
        let out = dir.path().join("report.csv");
        let results = BTreeMap::from([(
            "modelA".to_string(),
            BTreeMap::from([
                ("coding".to_string(), Some(1.75)),
                ("math".to_string(), None),
            ]),
        )]);
        let columns = vec!["coding".to_string(), "math".to_string()];
        write_csv(&results, &columns, &out).expect("write csv");
        let bytes = std::fs::read(&out).expect("read csv");
        assert_eq!(
            bytes,
            b"Model,coding,math,Overall\r\nmodelA,1.75,,1.75\r\n".to_vec()
        );
    }

    /// A model name or category carrying the delimiter must be quoted, exactly
    /// as the oracle's `csv.writer` quotes it. Emitted raw, the comma splits the
    /// cell: the row gains a field, the row's values shift one column left, and
    /// `Overall` is read as the last category's value.
    #[test]
    fn csv_quotes_a_delimiter_bearing_model_and_category() {
        let dir = tempfile::tempdir().expect("tempdir");
        let out = dir.path().join("report.csv");
        let results = BTreeMap::from([(
            "llama-3.1-8b, fp16".to_string(),
            BTreeMap::from([("coding,extra".to_string(), Some(2.5))]),
        )]);
        let columns = vec!["coding,extra".to_string()];
        write_csv(&results, &columns, &out).expect("write csv");
        let bytes = std::fs::read(&out).expect("read csv");
        assert_eq!(
            bytes,
            b"Model,\"coding,extra\",Overall\r\n\"llama-3.1-8b, fp16\",2.50,2.50\r\n".to_vec()
        );
    }

    /// A double quote is doubled inside a quoted field, and a line break stays
    /// inside the quoted field instead of ending the record early.
    #[test]
    fn csv_quotes_embedded_quotes_and_line_breaks() {
        let dir = tempfile::tempdir().expect("tempdir");
        let out = dir.path().join("report.csv");
        let results = BTreeMap::from([(
            "say \"hi\"\nthere".to_string(),
            BTreeMap::from([("math".to_string(), Some(1.0))]),
        )]);
        let columns = vec!["math".to_string()];
        write_csv(&results, &columns, &out).expect("write csv");
        let bytes = std::fs::read(&out).expect("read csv");
        assert_eq!(
            bytes,
            b"Model,math,Overall\r\n\"say \"\"hi\"\"\nthere\",1.00,1.00\r\n".to_vec()
        );
    }

    /// `[1e308, 1e308]` sums to `inf` but means `1e308`, which is what the
    /// upstream `statistics.mean` returns. The renderer must report the finite
    /// mean, not `inf`.
    #[test]
    fn overall_does_not_overflow_for_large_finite_values() {
        assert_eq!(overall(&[1e308, 1e308]), Some(1e308));
        assert_eq!(overall(&[1e308, -1e308]), Some(0.0));
        for (values, expected) in [
            ([0.01, 0.08], "0.04"),
            ([0.17, 0.54], "0.36"),
            ([0.20, 0.89], "0.55"),
        ] {
            assert_eq!(fmt2(overall(&values)), expected, "{values:?}");
        }
        assert_eq!(overall(&[1.0, 2.0, 3.0]), Some(2.0));
        assert_eq!(overall(&[1.75]), Some(1.75));
        assert_eq!(overall(&[]), None);
    }

    /// `f64::MAX / 3.0` is exactly the overflow threshold, so a strict `>` guard
    /// would skip the scale and overflow the sum. Three same-model throughput
    /// cells at this magnitude must still report the finite mean.
    #[test]
    fn overall_scales_at_the_exact_overflow_threshold() {
        let third = f64::MAX / 3.0;
        assert_eq!(overall(&[third, third, third]), Some(third));
        assert_eq!(overall(&[f64::MAX, f64::MAX]), Some(f64::MAX));
    }

    /// A guard comparing against `f64::MAX / count` is one ulp short once that
    /// quotient rounds up: 17+ cells at `next_down(f64::MAX / count)` summed to
    /// `inf`, so `Overall` rendered as `-` even though the exact mean is the
    /// finite cell value that `statistics.mean` returns.
    #[test]
    fn overall_scales_many_columns_near_the_overflow_threshold() {
        for count in [17usize, 18, 20, 25] {
            let cell = (f64::MAX / count as f64).next_down();
            let values = vec![cell; count];
            assert_eq!(overall(&values), Some(cell), "{count} columns");
        }
    }

    /// `statistics.mean([0.036, 0.119, 0.37])` is exactly `0.175`, which prints
    /// `0.17`; dividing the rounded total prints `0.18`. Three ordinary
    /// acceptance-rate categories reach this through the records path.
    #[test]
    fn overall_rounds_three_categories_like_the_oracle() {
        assert_eq!(fmt2(overall(&[0.036, 0.119, 0.37])), "0.17");
        assert_eq!(overall(&[0.036, 0.119, 0.37]), Some(0.175));
    }

    /// A server-scrape ratio of two finite values can overflow to `inf`
    /// (`accepted / drafts` with a denormal-tiny `drafts`). AIPerf emits
    /// explicit finite numbers, so the cell must be reported absent rather
    /// than written as `inf` into the CSV or the table.
    #[test]
    fn non_finite_acceptance_is_reported_absent() {
        let dir = tempfile::tempdir().expect("tempdir");
        let run = dir.path();
        write_profile(run, &profile_json("m", "speed_bench_coding"));
        std::fs::write(
            run.join(SERVER_METRICS_JSON),
            json!({"metrics": {
                "vllm:spec_decode_num_accepted_tokens": {"series": [{"stats": {"total": 1e300}}]},
                "vllm:spec_decode_num_drafts": {"series": [{"stats": {"total": 1e-300}}]},
            }})
            .to_string(),
        )
        .expect("write server metrics");

        let (results, _) = build_report(
            std::slice::from_ref(&run.to_path_buf()),
            Metric::Acceptance(AcceptanceMetric::AcceptLength),
            MetricSource::Server,
        );
        assert_eq!(results["m"]["coding"], None, "{results:?}");

        let out = dir.path().join("report.csv");
        write_csv(&results, &["coding".to_string()], &out).expect("write csv");
        let text = std::fs::read_to_string(&out).expect("read csv");
        assert!(!text.contains("inf"), "no non-finite cell: {text:?}");
        assert_eq!(text, "Model,coding,Overall\r\nm,,\r\n");
    }

    fn argv(args: &[&str]) -> Vec<String> {
        args.iter().map(|a| a.to_string()).collect()
    }

    #[test]
    fn named_paths_binds_one_value_per_occurrence() {
        // The oracle's cyclopts binds exactly one value per `--paths`; a
        // second plain token stays positional (the mixed-form check in run()
        // rejects the combination, as the oracle rejects it).
        let (rest, named, empty) =
            split_named_paths(&argv(&["--paths", "a", "b", "--format", "csv"])).expect("split");
        assert_eq!(named, vec![PathBuf::from("a")]);
        assert!(!empty);
        assert_eq!(rest, argv(&["b", "--format", "csv"]));
    }

    #[test]
    fn named_paths_repeats_accumulate_and_equals_form_binds() {
        let (rest, named, empty) =
            split_named_paths(&argv(&["--paths", "a", "--paths=b", "--paths", "c"]))
                .expect("split");
        assert_eq!(
            named,
            vec![PathBuf::from("a"), PathBuf::from("b"), PathBuf::from("c")]
        );
        assert!(!empty);
        assert!(rest.is_empty());
    }

    #[test]
    fn named_paths_binds_hyphen_leading_negative_numbers() {
        // Cyclopts is_option_like (locked 4.23.2): decimal,
        // scientific, and base-prefixed numbers and slice notation bind;
        // range-like and flag-like tokens never do.
        for value in ["-1", "-1e3", "-0x10", "-2:", "-1.5"] {
            let (rest, named, _) = split_named_paths(&argv(&["--paths", value])).expect("split");
            assert_eq!(named, vec![PathBuf::from(value)], "value {value}");
            assert!(rest.is_empty());
        }
        for bad in ["-1..2", "--format", "-x"] {
            let error = split_named_paths(&argv(&["--paths", bad])).expect_err("usage error");
            assert!(
                aiperf_core::terminal::output::is_usage_error(&error),
                "token {bad}"
            );
        }
    }

    #[test]
    fn named_paths_json_list_coercion_matches_cyclopts() {
        // Strings bind as-is; numbers convert with Python str(); a null
        // element and malformed or non-list JSON are refusals; an empty list
        // binds the list explicitly empty (the runtime no-dirs refusal).
        let (_, named, _) = split_named_paths(&argv(&["--paths=[\"a\",\"b\"]"])).expect("split");
        assert_eq!(named, vec![PathBuf::from("a"), PathBuf::from("b")]);
        let (_, named, _) = split_named_paths(&argv(&["--paths=[1,2]"])).expect("split");
        assert_eq!(named, vec![PathBuf::from("1"), PathBuf::from("2")]);
        let (_, named, _) = split_named_paths(&argv(&["--paths=[true]"])).expect("split");
        assert_eq!(named, vec![PathBuf::from("True")]);
        let (_, named, empty) =
            split_named_paths(&argv(&["--paths=  [\"a\"]"])).expect("leading whitespace");
        assert_eq!(named, vec![PathBuf::from("a")]);
        assert!(!empty);
        let (_, named, empty) = split_named_paths(&argv(&["--paths=[]"])).expect("empty list");
        assert!(named.is_empty());
        assert!(empty);
        // Only `[`-leading tokens get the JSON-list coercion; a `{`-leading
        // token binds as one literal path (probed: the oracle warns
        // `{"a":1} is not a directory`).
        let (_, named, _) = split_named_paths(&argv(&["--paths={\"a\":1}"])).expect("split");
        assert_eq!(named, vec![PathBuf::from("{\"a\":1}")]);
        for bad in ["--paths=[bad", "--paths=[null]"] {
            let error = split_named_paths(&argv(&[bad])).expect_err("usage error");
            assert!(
                aiperf_core::terminal::output::is_usage_error(&error),
                "token {bad}"
            );
        }
    }

    #[test]
    fn empty_paths_boolean_spellings_match_cyclopts() {
        for spelling in ["true", "True", "1", "yes", "t"] {
            let (_, _, empty) =
                split_named_paths(&argv(&[format!("--empty-paths={spelling}").as_str()]))
                    .expect("split");
            assert!(empty, "spelling {spelling}");
        }
        for spelling in ["false", "False", "0", "no", "f"] {
            let (_, _, empty) =
                split_named_paths(&argv(&[format!("--empty-paths={spelling}").as_str()]))
                    .expect("split");
            assert!(!empty, "spelling {spelling}");
        }
        let error = split_named_paths(&argv(&["--empty-paths=maybe"])).expect_err("usage error");
        assert!(aiperf_core::terminal::output::is_usage_error(&error));
    }

    #[test]
    fn dashdash_ends_named_form_recognition() {
        let (rest, named, empty) =
            split_named_paths(&argv(&["run", "--", "--paths", "x"])).expect("split");
        assert!(named.is_empty());
        assert!(!empty);
        assert_eq!(rest, argv(&["run", "--", "--paths", "x"]));
    }

    #[test]
    fn empty_paths_flag_is_lifted_out_of_argv() {
        let (rest, named, empty) = split_named_paths(&argv(&["--empty-paths"])).expect("split");
        assert!(empty);
        assert!(named.is_empty());
        assert!(rest.is_empty());
    }

    #[test]
    fn value_less_named_paths_is_a_usage_error_unless_help_wins() {
        let error = split_named_paths(&argv(&["--paths"])).expect_err("usage error");
        assert!(aiperf_core::terminal::output::is_usage_error(&error));
        let (rest, named, _) = split_named_paths(&argv(&["--paths", "--help"])).expect("help wins");
        assert!(named.is_empty());
        assert_eq!(rest, argv(&["--help"]));
    }

    #[test]
    fn control_characters_in_a_model_name_do_not_break_or_drive_the_table() {
        // The model name comes from the run's export, which can carry a
        // server-discovered `GET /v1/models` id. A raw newline must not split
        // the row and a raw ESC must not reach the terminal.
        let mut results: BTreeMap<String, BTreeMap<String, Option<f64>>> = BTreeMap::new();
        results.insert(
            "evil\u{1b}[31mRED\u{1b}[0m".to_owned(),
            BTreeMap::from([("math".to_owned(), Some(55.5))]),
        );
        results.insert(
            "line1\nline2".to_owned(),
            BTreeMap::from([("math".to_owned(), Some(111.0))]),
        );
        let table = render_table(&results, &["math".to_owned()]);

        assert!(
            !table.contains('\u{1b}'),
            "no raw escape sequence may reach the terminal: {table:?}"
        );
        assert!(
            table.contains("evil\\u{1b}[31mRED\\u{1b}[0m"),
            "the escape is shown as visible text: {table:?}"
        );
        assert!(
            table.contains("line1\\nline2"),
            "a newline in a model name stays on one row: {table:?}"
        );
        // Header + separator + one row per model, and no row was split.
        assert_eq!(table.lines().count(), 4, "{table:?}");
    }

    #[test]
    fn wide_combining_zwj_and_rtl_model_names_keep_the_columns_aligned() {
        // A model name is not measured by bytes or by scalar count: `模型-A` is
        // 8 bytes, 4 scalars, and 6 terminal cells; a combining accent adds a
        // scalar but no cell; the ZWJ family emoji is five scalars that the
        // shared terminal policy escapes before measuring (each joiner becomes
        // the eight ASCII characters `\u{200d}`), so it is measured as the
        // 22-cell text `👨\u{200d}👩\u{200d}👧` (2 + 8 + 2 + 8 + 2). Padding by any
        // of those shifts the numeric columns away from the header, so every
        // line of the table must occupy the same number of cells.
        let display_width = crate::tui::text::display_width;
        let models = ["plain", "模型-A", "e\u{301}clair", "👨‍👩‍👧", "موديل"];
        let mut results: BTreeMap<String, BTreeMap<String, Option<f64>>> = BTreeMap::new();
        for (index, model) in models.iter().enumerate() {
            results.insert(
                (*model).to_owned(),
                BTreeMap::from([("math".to_owned(), Some(50.0 + index as f64))]),
            );
        }

        let table = render_table(&results, &["math".to_owned()]);
        let lines: Vec<&str> = table.lines().collect();
        assert_eq!(lines.len(), 2 + models.len(), "{table:?}");

        let expected = display_width(lines[0]);
        for line in &lines {
            assert_eq!(
                display_width(line),
                expected,
                "every line must occupy the same cells:\n{table}"
            );
        }

        // Column 0 is as wide as the widest escaped name, the 22-cell ZWJ text
        // (the "Model" header and the other names are narrower), so the
        // separator opens with 22 dashes and the numeric columns stay at 8.
        let model_width = 22;
        assert_eq!(
            lines[1],
            format!(
                "{}  {}  {}",
                "-".repeat(model_width),
                "-".repeat(8),
                "-".repeat(8)
            ),
            "column 0 widens to the escaped ZWJ name:\n{table}"
        );
        // The CJK name is preserved, not mangled or transliterated, and it is
        // padded by its cell deficit (22 - 6 = 16), not by its scalar count.
        let cjk_prefix = format!("{}模型-A", " ".repeat(model_width - 6));
        assert!(
            table.lines().any(|line| line.starts_with(&cjk_prefix)),
            "the CJK row is padded to its cell width:\n{table}"
        );
        // The ZWJ emoji is escaped, not drawn as one glyph: it fills column 0
        // exactly (22 cells, no pad) and shows each joiner as visible text.
        // The joiners are written escaped here so this literal has no ZWJ.
        let zwj_prefix = "\u{1F468}\\u{200d}\u{1F469}\\u{200d}\u{1F467}  ";
        assert!(
            table.lines().any(|line| line.starts_with(zwj_prefix)),
            "the ZWJ name is escaped and fills column 0 with no pad:\n{table}"
        );
        assert!(
            !table.contains('\u{200d}'),
            "no raw ZWJ reaches the table:\n{table}"
        );
        // The combining accent costs no cell: `e◌́clair` is six cells, so the
        // pad is 22 - 6 = 16.
        let accent_prefix = format!("{}e\u{301}clair", " ".repeat(model_width - 6));
        assert!(
            table.lines().any(|line| line.starts_with(&accent_prefix)),
            "the combining accent adds no cell:\n{table}"
        );
    }
}
