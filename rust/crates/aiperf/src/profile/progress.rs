// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded stderr presentation of the native profile session: terminal rows
//! on a TTY stderr, periodic one-line progress on a non-TTY stderr for the
//! simple presentation. The caller resolves the default presentation from
//! stdout's terminal status.

use std::collections::BTreeMap;
use std::io::IsTerminal;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

use aiperf_core::config::model::runtime::UiType;
use aiperf_core::fsio::number_format::{comma_fixed, comma_int, comma_u64};
use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_core::protocol::runner_v2::event::{
    ControlResultV2, GpuTelemetryV2, LiveMetricV2, LiveMetricsV2, MemoryInventoryV2,
    MetricsSnapshotV2, PhaseKindV2, PhaseProgressStatsV2, PhaseProgressV2, PhaseStateV2,
    SnapshotScopeV2, WorkerStatusV2,
};
use aiperf_core::protocol::runner_v2::{
    ControlCommandV2, ControlOutcomeV2, ControlRejectReasonV2, PhaseLifecycleStateV2,
};
use indicatif::{MultiProgress, ProgressBar, ProgressStyle};

use crate::live::view::LiveView;

/// Defensive bound on one forwarded child-stderr line, far above any real
/// diagnostic line. A line that trips it is marked with an ellipsis so
/// scrollback never clips silently.
const MAX_LOG_LINE_BYTES: usize = 4096;
/// Upper bound on the per-metric live row band below the snapshot row.
const METRIC_ROWS: usize = 8;
/// Minimum progress advance for the simple UI's non-TTY output.
///
/// @env type: f64 (finite, 0.01..=100)
/// @env default: const
/// @env description: Minimum percentage advance before a non-TTY simple progress update. Validated at profile, config validate, config expand, controller, and worker-group startup regardless of consumption; invalid values report the offending value and bounds.
pub(crate) const MIN_UPDATE_PERCENT_ENV: &str = "AIPERF_UI_MIN_UPDATE_PERCENT";
const DEFAULT_MIN_UPDATE_PERCENT: f64 = 1.0;

/// Load the oracle-bounded simple progress throttle before run preparation.
pub(crate) fn min_update_percent() -> Result<f64, aiperf_core::env::EnvError> {
    parse_min_update_percent(aiperf_core::env::read_raw(MIN_UPDATE_PERCENT_ENV)?)
}

fn parse_min_update_percent(raw: Option<String>) -> Result<f64, aiperf_core::env::EnvError> {
    let Some(raw) = raw else {
        return Ok(DEFAULT_MIN_UPDATE_PERCENT);
    };
    let rejected = || {
        aiperf_core::env::EnvError::new(
            MIN_UPDATE_PERCENT_ENV,
            format!("invalid value {raw:?}; expected a finite number in 0.01..=100"),
        )
    };
    let value = aiperf_core::env::parse_oracle_float(&raw).ok_or_else(rejected)?;
    if !value.is_finite() || !(0.01..=100.0).contains(&value) {
        return Err(rejected());
    }
    Ok(value)
}

/// The oracle's `AIPERF_UI_REALTIME_METRICS_ENABLED` opt-in
/// (`_UISettings.REALTIME_METRICS_ENABLED`): enable the
/// realtime metrics block despite the resolved UI type. This is the escape
/// hatch the InferenceX AgentX workflow sets so a redirected, long-running
/// profiling phase stays observable.
///
/// @env type: bool (Pydantic's twelve case-insensitive spellings)
/// @env default: scenario-dependent (false when no scenario default is supplied)
/// @env description: Enable the realtime metrics block despite the resolved UI type. Disabled when neither an explicit value nor a scenario default is supplied; Python AIPerf's `_realtime_metrics_publish_enabled` escape hatch for a redirected run with no other live consumer.
pub(crate) const REALTIME_METRICS_ENABLED_ENV: &str = "AIPERF_UI_REALTIME_METRICS_ENABLED";

/// Load the realtime-metrics opt-in before run preparation. An explicit
/// process value wins; otherwise `scenario_default` supplies the resolved
/// scenario's run-scoped value without mutating the parent environment.
pub(crate) fn realtime_metrics_enabled(
    scenario_default: Option<&str>,
) -> Result<bool, aiperf_core::env::EnvError> {
    let explicit = aiperf_core::env::read_raw(REALTIME_METRICS_ENABLED_ENV)?;
    let effective = explicit.or_else(|| scenario_default.map(str::to_owned));
    parse_realtime_metrics_enabled(effective)
}

fn parse_realtime_metrics_enabled(raw: Option<String>) -> Result<bool, aiperf_core::env::EnvError> {
    match raw {
        None => Ok(false),
        Some(raw) => aiperf_core::env::parse_python_bool(
            REALTIME_METRICS_ENABLED_ENV,
            &raw,
            aiperf_core::env::BoolValueRedaction::Expose,
        ),
    }
}

/// Whether the oracle's realtime block is armed for this session.
///
/// Mirrors the `AIPERF_UI_REALTIME_METRICS_ENABLED` leg of the oracle's
/// `RecordsManager._realtime_metrics_publish_enabled`: an explicit opt-in
/// opens the gate for a run whose resolved UI type is not the dashboard (the
/// dashboard renders the same metrics itself, so the oracle suppresses the log
/// block there). `--stats-interval 0` disables only the per-tick log block, so
/// an authored zero disarms this one while leaving the live event stream at the
/// per-UI cadence.
///
/// The oracle's other two legs — a bound `runtime.api_port` and a
/// Kubernetes-managed run — are not mirrored here. In the oracle those legs
/// open the shared publish gate, so an `--api-port` run and a Kubernetes pod
/// also print this block to their console logs as a side effect. Native
/// drops that visible log output: an `--api-port` run or a Kubernetes pod log
/// shows the block only when the explicit opt-in is also set. Their live
/// consumers (the local web surface and the operator's status projection)
/// read the live event stream directly and are unaffected.
pub(crate) fn realtime_block_armed(ui: UiType, enabled: bool, stats_interval: Option<f64>) -> bool {
    enabled && ui != UiType::Dashboard && stats_interval != Some(0.0)
}

// ---------------------------------------------------------------------------
// The oracle's realtime block
// ---------------------------------------------------------------------------

/// The oracle's `_LATENCY_PERCENTILES`: latency and interactivity rows report
/// `p95` in the third column.
const LATENCY_PERCENTILES: [&str; 4] = ["p50", "p75", "p95", "p99"];
/// The oracle's `_TOKEN_PERCENTILES`: sequence-length rows report `p90` there
/// (the agentic long tail is more interesting at `p90` for token counts).
const TOKEN_PERCENTILES: [&str; 4] = ["p50", "p75", "p90", "p99"];
/// The oracle's `_LATENCY_LINE_LABELS`: (row label, catalog tag).
const LATENCY_LINE_LABELS: [(&str, &str); 3] = [
    ("ttft", "time_to_first_token"),
    ("itl", "inter_token_latency"),
    ("e2e", "request_latency"),
];
/// The oracle's `_INTERACTIVITY_LABEL`.
const INTERACTIVITY_LABEL: (&str, &str) = ("intvty", "output_token_throughput_per_user");
/// The oracle's `_SEQ_LENGTH_LABELS`.
const SEQ_LENGTH_LABELS: [(&str, &str); 2] = [
    ("isl", "input_sequence_length"),
    ("osl", "output_sequence_length"),
];
/// The oracle's `_REALTIME_ROW_INDENT`.
const REALTIME_ROW_INDENT: usize = 2;
const NANOS_PER_SECOND: f64 = 1_000_000_000.0;

/// The minimum spacing between two realtime blocks for a live cadence of
/// `interval`: half the cadence. The oracle emits at most one block per
/// interval tick; native cadence tables arrive at least one interval apart,
/// so half an interval never drops one, while it suppresses the burst of
/// forced late-tail tables a completed phase publishes per late record.
pub(crate) fn realtime_block_min_spacing_ns(interval: std::time::Duration) -> i64 {
    i64::try_from(interval.as_nanos() / 2).unwrap_or(i64::MAX)
}

/// One present percentile of a live metric, or `None` when the metric is
/// absent or the percentile is not a finite number.
fn percentile_value(metric: &LiveMetricV2, name: &str) -> Option<f64> {
    match name {
        "p50" => metric.p50,
        "p75" => metric.p75,
        "p90" => metric.p90,
        "p95" => metric.p95,
        "p99" => metric.p99,
        _ => None,
    }
    .filter(|value| value.is_finite())
}

/// Python's `f"{int(round(value)):,}"`: banker's rounding into a
/// comma-grouped integer.
fn format_grouped_int(value: f64) -> String {
    comma_int(value.round_ties_even() as i64)
}

/// The oracle's `_format_ms`.
fn format_ms(value: Option<f64>) -> String {
    match value {
        None => "-".to_owned(),
        Some(value) if value < 1.0 => "<1ms".to_owned(),
        Some(value) => format!("{}ms", format_grouped_int(value)),
    }
}

/// The oracle's `_format_int`.
fn format_int(value: Option<f64>) -> String {
    match value {
        None => "-".to_owned(),
        Some(value) => format_grouped_int(value),
    }
}

/// The oracle's `_format_elapsed`.
fn format_elapsed(seconds: f64) -> String {
    let total = seconds as i64;
    if total < 3600 {
        format!("{:02}:{:02}", total / 60, total % 60)
    } else {
        let hours = total / 3600;
        let rest = total % 3600;
        format!("{hours}:{:02}:{:02}", rest / 60, rest % 60)
    }
}

/// Seconds from the phase start to `observed_at_ns` (scheduler wall time, not
/// the records end), or `None` before the phase starts.
fn phase_elapsed_time(stats: &PhaseProgressStatsV2, observed_at_ns: i64) -> Option<f64> {
    let start_ns = stats.start_ns?;
    Some(observed_at_ns.saturating_sub(start_ns).max(0) as f64 / NANOS_PER_SECOND)
}

/// The scheduler row: issued, in-flight and cancelled requests, the phase's
/// elapsed time against its expected duration, and a `draining` marker once
/// the duration timeout has fired and the phase waits on in-flight work.
/// These are native additions to the oracle's block: the record
/// counters alone cannot show a stall, a drain, or how much of a
/// duration-bounded run remains.
fn scheduler_row(indent: &str, stats: &PhaseProgressStatsV2, observed_at_ns: i64) -> String {
    let in_flight = stats
        .requests_sent
        .saturating_sub(stats.requests_completed)
        .saturating_sub(stats.requests_cancelled);
    let sent = match stats.total_expected_requests.filter(|total| *total > 0) {
        Some(total) => format!("{}/{}", comma_u64(stats.requests_sent), comma_u64(total)),
        None => comma_u64(stats.requests_sent),
    };
    let mut row = format!(
        "{indent}sent={sent}  in_flight={}  cancelled={}",
        comma_u64(in_flight),
        comma_u64(stats.requests_cancelled),
    );
    if let Some(elapsed) = phase_elapsed_time(stats, observed_at_ns) {
        row.push_str(&format!("  duration={}", format_elapsed(elapsed)));
        if let Some(expected) = stats
            .expected_duration_sec
            .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
        {
            row.push_str(&format!("/{}", format_elapsed(expected)));
        }
    }
    if stats.timeout_triggered {
        row.push_str("  draining");
    }
    row
}

/// The oracle's `PhaseRecordsStats.records_elapsed_time`: from the phase start
/// to the records end, or to `observed_at_ns` while the phase is still running.
fn records_elapsed_time(stats: &PhaseProgressStatsV2, observed_at_ns: i64) -> f64 {
    let Some(start_ns) = stats.start_ns else {
        return 0.0;
    };
    let end_ns = stats.records_end_ns.unwrap_or(observed_at_ns);
    (end_ns - start_ns) as f64 / NANOS_PER_SECOND
}

/// Render the oracle's per-tick realtime stats block
/// (`_render_realtime_block`), one line per row:
///
/// ```text
/// [realtime 00:49 profiling]
///   rps=14.2 (avg 13.1)  tput_in=1,097,271/s  tput_out=10,441/s  done=641 ok=641 err=0
///   sent=700  in_flight=59  cancelled=0  duration=00:49/30:00
///   ttft    p50=   30ms  p75=   48ms  p95=   106ms  p99=   155ms
///   itl     p50=    5ms  p75=    5ms  p95=     5ms  p99=     5ms
///   e2e     p50=2,241ms  p75=4,853ms  p95=13,526ms  p99=22,003ms
///   intvty  p50=    200  p75=    201  p95=     211  p99=     254  (1/tpot tok/s)
///   isl     p50= 67,234  p75= 97,141  p90= 179,564  p99= 384,325  (tokens)
///   osl     p50=    443  p75=    967  p90=   2,034  p99=   4,396  (tokens)
///   tot     in=53,555,186  out=509,605
/// ```
///
/// The `sent=` row is the native scheduler row ([`scheduler_row`]).
///
/// Returns `None` until the phase has issued a request or folded a record, so
/// the caller suppresses the block entirely before any work starts. Once work
/// has started it renders on every tick — including a stall with no new
/// completion — so the scheduler row keeps a stall or drain visible. Values
/// are already in
/// display units (the producer's `live_metrics` table is display-unit
/// converted), so the millisecond rows consume them as-is.
///
/// The oracle's `srv` row is absent: it renders only from a live server-metrics
/// snapshot, which the native parent does not receive on this event stream.
/// The oracle's `trace` row (`theoretical_prefix_cache_hit`) is absent too:
/// native computes that metric only for the final summary
/// (`compose_sidecars.rs`'s `PrefixCacheTotals::inject_summary`), so no live
/// table ever carries it.
fn render_realtime_block(
    metrics: &[LiveMetricV2],
    stats: &PhaseProgressStatsV2,
    observed_at_ns: i64,
    prev: Option<(u64, f64)>,
) -> Option<Vec<String>> {
    let total_records = stats.success_records.saturating_add(stats.error_records);
    if total_records == 0 && stats.requests_sent == 0 {
        return None;
    }
    let by_tag = |tag: &str| metrics.iter().find(|metric| metric.tag == tag);
    let average = |tag: &str| {
        by_tag(tag)
            .and_then(|metric| metric.avg)
            .filter(|v| v.is_finite())
    };

    let elapsed = records_elapsed_time(stats, observed_at_ns);

    let rps_avg_str =
        average("request_throughput").map_or_else(|| "-".to_owned(), |value| format!("{value:.1}"));
    let rps_delta_str = match prev {
        Some((prev_completed, prev_elapsed)) => {
            let delta_seconds = elapsed - prev_elapsed;
            let delta = if delta_seconds > 0.0 {
                total_records.saturating_sub(prev_completed) as f64 / delta_seconds
            } else {
                0.0
            };
            format!("{delta:.1}")
        }
        None => rps_avg_str.clone(),
    };
    let tput_in_str =
        average("input_token_throughput").map_or_else(|| "-".to_owned(), format_grouped_int);
    let tput_out_str =
        average("output_token_throughput").map_or_else(|| "-".to_owned(), format_grouped_int);

    let indent = " ".repeat(REALTIME_ROW_INDENT);

    // Build the percentile rows as (label, percentile names, rendered values,
    // suffix) first, so column widths come from the actual rendered values.
    let mut stat_rows: Vec<(&str, &[&str], Vec<String>, &str)> = Vec::new();
    for (label, tag) in LATENCY_LINE_LABELS {
        let metric = by_tag(tag);
        let values = LATENCY_PERCENTILES
            .iter()
            .map(|name| format_ms(metric.and_then(|metric| percentile_value(metric, name))))
            .collect();
        stat_rows.push((label, &LATENCY_PERCENTILES, values, ""));
    }
    let (interactivity_label, interactivity_tag) = INTERACTIVITY_LABEL;
    let metric = by_tag(interactivity_tag);
    stat_rows.push((
        interactivity_label,
        &LATENCY_PERCENTILES,
        LATENCY_PERCENTILES
            .iter()
            .map(|name| format_int(metric.and_then(|metric| percentile_value(metric, name))))
            .collect(),
        "(1/tpot tok/s)",
    ));
    // A sequence-length row is omitted entirely when its metric has no data,
    // rather than rendering a row of dashes.
    for (label, tag) in SEQ_LENGTH_LABELS {
        let metric = by_tag(tag);
        let values: Vec<String> = TOKEN_PERCENTILES
            .iter()
            .map(|name| format_int(metric.and_then(|metric| percentile_value(metric, name))))
            .collect();
        if values.iter().all(|value| value == "-") {
            continue;
        }
        stat_rows.push((label, &TOKEN_PERCENTILES, values, "(tokens)"));
    }

    let label_width = stat_rows
        .iter()
        .map(|(label, ..)| label.len())
        .max()
        .unwrap_or(0);
    let column_widths: Vec<usize> = (0..LATENCY_PERCENTILES.len())
        .map(|index| {
            stat_rows
                .iter()
                .map(|(_, _, values, _)| values[index].len())
                .max()
                .unwrap_or(0)
        })
        .collect();

    let mut lines = vec![format!("[realtime {} profiling]", format_elapsed(elapsed))];
    lines.push(format!(
        "{indent}rps={rps_delta_str} (avg {rps_avg_str})  \
         tput_in={tput_in_str}/s  tput_out={tput_out_str}/s  \
         done={} ok={} err={}",
        comma_u64(total_records),
        comma_u64(stats.success_records),
        comma_u64(stats.error_records),
    ));
    lines.push(scheduler_row(&indent, stats, observed_at_ns));
    for (label, percentiles, values, suffix) in &stat_rows {
        let cells = percentiles
            .iter()
            .zip(values)
            .enumerate()
            .map(|(index, (name, value))| {
                format!("{name}={value:>width$}", width = column_widths[index])
            })
            .collect::<Vec<_>>()
            .join("  ");
        let line = format!("{indent}{label:<label_width$}  {cells}");
        lines.push(if suffix.is_empty() {
            line
        } else {
            format!("{line}  {suffix}")
        });
    }
    let total_isl = average("total_isl");
    let total_osl = average("total_osl");
    if total_isl.is_some() || total_osl.is_some() {
        let in_str = total_isl.map_or_else(|| "-".to_owned(), format_grouped_int);
        let out_str = total_osl.map_or_else(|| "-".to_owned(), format_grouped_int);
        lines.push(format!(
            "{indent}{label:<label_width$}  in={in_str}  out={out_str}",
            label = "tot"
        ));
    }
    Some(lines)
}

#[derive(Default)]
struct PresentationState {
    phase: String,
    phase_state: String,
    snapshot: String,
    metrics: Vec<String>,
    has_phase_scoped_metrics: bool,
    cancel: &'static str,
    non_tty: Option<NonTtyProgress>,
    partial_line: String,
    escape: u8,
    /// What each terminal row currently displays, so an event that renders
    /// the same text skips the bar update (and its clone) entirely.
    rendered: RenderedRows,
    /// Latest phase progress observation per phase index, so the realtime
    /// block can render its counters at the live-metrics cadence.
    phase_progress: BTreeMap<u32, (PhaseKindV2, PhaseProgressStatsV2)>,
    /// Whether [`Self::phase_progress`] is retained: only for an armed
    /// realtime block, the one reader.
    retains_phase_progress: bool,
    /// The previous block, so the next tick can derive the delta request
    /// rate and skip an unchanged or too-early observation.
    prev_realtime: Option<PrevRealtimeBlock>,
}

/// The previous realtime block's observation.
#[derive(Clone, Copy)]
struct PrevRealtimeBlock {
    /// The profiling phase it described. The delta-rate baseline resets
    /// when this changes, matching the oracle's `_prev_realtime_phase_index`
    /// guard.
    phase_index: u32,
    /// Its completed record count (success plus error).
    total_records: u64,
    /// Its records-elapsed seconds.
    elapsed: f64,
    /// The live table's `observed_at_ns`.
    observed_at_ns: i64,
}

/// The last message pushed to each terminal row.
#[derive(Default)]
struct RenderedRows {
    phase: String,
    snapshot: String,
    metrics: Vec<String>,
}

/// Non-TTY periodic progress emission state for the phase currently on the
/// phase row: what the last emitted line carried, so a new line is printed
/// only once the display has advanced past the oracle's threshold.
struct NonTtyProgress {
    /// The oracle's bar key: the phase name, or "{phase} Grace Period" once
    /// the phase's timeout has triggered (the oracle's grace bar switch).
    phase_name: String,
    last_percent: f64,
}

fn lifecycle_label(state: PhaseLifecycleStateV2) -> &'static str {
    match state {
        PhaseLifecycleStateV2::Created => "created",
        PhaseLifecycleStateV2::Started => "started",
        PhaseLifecycleStateV2::SendingComplete => "sending_complete",
        PhaseLifecycleStateV2::Complete => "complete",
    }
}

impl PresentationState {
    fn on_phase(&mut self, event: &PhaseStateV2) {
        let name = sanitize_text(&event.phase_name, 80);
        self.phase_state = lifecycle_label(event.state).to_owned();
        self.phase = format!("phase {name} {}", self.phase_state);
    }

    /// The phase row: lifecycle state, request progress, and the oracle's
    /// request rate and ETA when known. On timeout the row switches to the
    /// oracle's grace key and measure: the
    /// "{phase} grace period" bar keyed on (completed+cancelled)/sent.
    fn on_progress(&mut self, event: &PhaseProgressV2) {
        let name = sanitize_text(&event.phase_name, 80);
        let stats = &event.stats;
        // Retain the phase's counters for an armed realtime block, which
        // renders them at the live-metrics cadence rather than this one.
        if self.retains_phase_progress {
            self.phase_progress
                .insert(event.phase_index, (event.phase_kind, stats.clone()));
        }
        let state = if self.phase_state.is_empty() {
            "started"
        } else {
            self.phase_state.as_str()
        };
        let mut row = if stats.timeout_triggered {
            format!("phase {name} grace period")
        } else {
            format!("phase {name} {state}")
        };
        if stats.timeout_triggered {
            // The oracle caps grace progress at the sent total
            // (`min(progress, self.total)`), so a drain overshoot never
            // prints past 100%.
            let finished = stats
                .requests_completed
                .saturating_add(stats.requests_cancelled)
                .min(stats.requests_sent);
            match stats.requests_sent {
                0 => row.push_str(&format!(" · {finished} requests")),
                sent => row.push_str(&format!(
                    " · {finished}/{sent} requests ({:.0}%)",
                    (finished as f64 / sent as f64 * 100.0).min(100.0)
                )),
            }
        } else {
            match stats.total_expected_requests.filter(|total| *total > 0) {
                Some(total) => row.push_str(&format!(
                    " · {}/{} requests ({:.0}%)",
                    stats.requests_completed,
                    total,
                    (stats.requests_completed as f64 / total as f64 * 100.0).min(100.0)
                )),
                None => row.push_str(&format!(" · {} requests", stats.requests_completed)),
            }
        }
        if let Some(rate) = stats.requests_per_second {
            row.push_str(&format!(" · {} req/s", format_live_value(rate)));
        }
        if let Some(eta) = stats.requests_eta_sec {
            row.push_str(&format!(" · ETA {eta:.0}s"));
        }
        self.phase = row;
    }

    /// The oracle's simple-UI non-TTY behavior: periodic one-line progress.
    /// Returns the phase row to print when this event advances the display —
    /// the first observation of a run or of a new phase or bar, or an advance
    /// of at least the configured minimum percentage in the oracle's throttle measure:
    /// - on timeout, the oracle switches to a "{Phase} Grace Period" bar
    ///   throttled on (completed+cancelled)/sent — the bar switch prints once
    ///   on the flip, then the grace measure throttles;
    /// - with a known `total_expected_requests` the bar throttles on
    ///   completed/total only — never the duration/session legs;
    /// - otherwise it throttles on `requests_progress_percent` (the highest
    ///   of request-completion, elapsed-duration, and session-completion
    ///   percentages, recomputed at the event's `observed_at_ns` — the same
    ///   instant the publisher derived the row's rate/ETA from), and when
    ///   that percent is unknown (no expectations at all) the oracle's
    ///   `update(None)` is silent — no completed-count fallback.
    ///
    /// `self.phase` must already be updated for this event
    /// ([`Self::on_progress`]).
    fn poll_non_tty_progress(
        &mut self,
        event: &PhaseProgressV2,
        min_update_percent: f64,
    ) -> Option<String> {
        let stats = &event.stats;
        let percent = if stats.timeout_triggered {
            match stats.requests_sent {
                // The oracle's grace bar with `total == 0` never updates.
                0 => None,
                sent => Some(
                    (stats
                        .requests_completed
                        .saturating_add(stats.requests_cancelled)
                        .min(sent) as f64
                        / sent as f64
                        * 100.0)
                        .min(100.0),
                ),
            }
        } else {
            match stats.total_expected_requests.filter(|total| *total != 0) {
                // The oracle computes `value = finished if expected is
                // not None else pct`, and `ProgressBar.update` caps at the
                // total.
                Some(total) => {
                    Some((stats.requests_completed as f64 / total as f64 * 100.0).min(100.0))
                }
                None => {
                    aiperf_engine::capture::execute::live_presentation::requests_progress_percent(
                        stats,
                        event.observed_at_ns,
                    )
                }
            }
        };
        // The oracle's grace branch is a different bar key; entering grace
        // must print immediately (the bar-switch analog), like a new phase.
        let effective_phase = if stats.timeout_triggered {
            format!("{} Grace Period", event.phase_name)
        } else {
            event.phase_name.clone()
        };
        let emit = match (&self.non_tty, percent) {
            (None, _) => true,
            (Some(last), _) if last.phase_name != effective_phase => true,
            (Some(last), Some(percent)) => percent >= last.last_percent + min_update_percent,
            (Some(_), None) => false,
        };
        if !emit {
            return None;
        }
        self.non_tty = Some(NonTtyProgress {
            phase_name: effective_phase,
            last_percent: percent.unwrap_or(0.0),
        });
        Some(format!("{}\n", self.phase))
    }

    /// Whether a run-scoped table should be ignored because this session
    /// already receives phase-scoped ones (the single-thread path publishes
    /// both at the same instant; alternating them would flicker).
    fn shadows(&mut self, scope: &SnapshotScopeV2) -> bool {
        match scope {
            SnapshotScopeV2::Phase { .. } => {
                self.has_phase_scoped_metrics = true;
                false
            }
            SnapshotScopeV2::Run => self.has_phase_scoped_metrics,
        }
    }

    fn on_snapshot(&mut self, event: &MetricsSnapshotV2) {
        let phase = match &event.scope {
            SnapshotScopeV2::Phase { phase_name, .. } => phase_name.as_str(),
            SnapshotScopeV2::Run => "run",
        };
        if matches!(event.scope, SnapshotScopeV2::Run) && self.has_phase_scoped_metrics {
            return;
        }
        let count = event
            .metrics
            .get("request_count")
            .copied()
            .flatten()
            .unwrap_or(0.0);
        self.snapshot = format!(
            "snapshot {}: {count:.0} requests completed · coverage {}/{} groups",
            sanitize_text(phase, 80),
            event.coverage.worker_groups_observed,
            event.coverage.worker_groups_expected,
        );
    }

    fn on_live_metrics(&mut self, event: &LiveMetricsV2) {
        if self.shadows(&event.scope) {
            return;
        }
        self.metrics = live_metric_rows(&event.metrics);
    }

    /// Render the oracle's realtime block for one `live_metrics` observation,
    /// or `None` when the block is disarmed (`min_spacing_ns` is `None`), the
    /// scope is not a profiling phase, the phase has not started work, or the
    /// previous block is less than `min_spacing_ns` old.
    ///
    /// The oracle reports the *profiling* phase's counters on every tick
    /// (`_report_realtime_inference_metrics_task` reads `CreditPhase.PROFILING`),
    /// so a warmup-scoped live table renders nothing here. Unlike the oracle's
    /// `_has_realtime_update`, a tick with no new completion still renders:
    /// its scheduler row and advancing elapsed time keep a stall or drain
    /// visible every interval.
    fn on_realtime_block(
        &mut self,
        event: &LiveMetricsV2,
        min_spacing_ns: Option<i64>,
    ) -> Option<Vec<String>> {
        let min_spacing_ns = min_spacing_ns?;
        let SnapshotScopeV2::Phase { phase_index, .. } = &event.scope else {
            return None;
        };
        let (kind, stats) = self.phase_progress.get(phase_index)?;
        if *kind != PhaseKindV2::Profiling {
            return None;
        }
        let previous = self
            .prev_realtime
            .filter(|previous| previous.phase_index == *phase_index);
        if previous.is_some_and(|previous| {
            event.observed_at_ns.saturating_sub(previous.observed_at_ns) < min_spacing_ns
        }) {
            return None;
        }
        let lines = render_realtime_block(
            &event.metrics,
            stats,
            event.observed_at_ns,
            previous.map(|previous| (previous.total_records, previous.elapsed)),
        )?;
        self.prev_realtime = Some(PrevRealtimeBlock {
            phase_index: *phase_index,
            total_records: stats.success_records.saturating_add(stats.error_records),
            elapsed: records_elapsed_time(stats, event.observed_at_ns),
            observed_at_ns: event.observed_at_ns,
        });
        Some(lines)
    }

    fn on_cancel_pending(&mut self) {
        self.cancel = "Cancelling… (press Ctrl-C again to skip drain)";
    }

    fn on_cancel_result(&mut self, event: &ControlResultV2) {
        if event.command != ControlCommandV2::Cancel {
            return;
        }
        self.cancel = match (event.outcome, event.reason) {
            (ControlOutcomeV2::Accepted | ControlOutcomeV2::AlreadyApplied, _) => self.cancel,
            (ControlOutcomeV2::Rejected, Some(ControlRejectReasonV2::TerminalStarted)) => {
                "cancelling (rejected: terminal_started)"
            }
            _ => return,
        };
    }

    fn on_force(&mut self) {
        self.cancel = "Skipping drain; saving partial results…";
    }

    /// Split a child-stderr chunk into completed lines, stripping ANSI escape
    /// sequences. Lines pass through whole; only a line beyond the defensive
    /// [`MAX_LOG_LINE_BYTES`] bound is cut, and then marked with an ellipsis
    /// rather than clipped silently.
    fn on_stderr(&mut self, bytes: &[u8]) -> Vec<String> {
        let mut completed = Vec::new();
        for character in String::from_utf8_lossy(bytes).chars() {
            if self.escape != 0 {
                match self.escape {
                    1 if character == '[' => self.escape = 2,
                    1 if character == ']' => self.escape = 3,
                    1 => self.escape = 0,
                    2 if ('@'..='~').contains(&character) => self.escape = 0,
                    3 if character == '\u{7}' => self.escape = 0,
                    3 if character == '\u{1b}' => self.escape = 4,
                    4 if character == '\\' => self.escape = 0,
                    4 => self.escape = 3,
                    _ => {}
                }
                continue;
            }
            if character == '\u{1b}' {
                self.escape = 1;
            } else if character == '\n' || character == '\r' {
                if !self.partial_line.is_empty() {
                    completed.push(std::mem::take(&mut self.partial_line));
                }
            } else if !character.is_control()
                && !aiperf_core::fsio::text::is_terminal_format_character(character)
            {
                if self.partial_line.len() + character.len_utf8() <= MAX_LOG_LINE_BYTES {
                    self.partial_line.push(character);
                } else if !self.partial_line.ends_with('…') {
                    self.partial_line.push('…');
                }
            }
        }
        completed
    }
}

fn sanitize_text(value: &str, max_bytes: usize) -> String {
    aiperf_core::fsio::text::strip_display_controls(value)
        .chars()
        .scan(0, |size, character| {
            *size += character.len_utf8();
            (*size <= max_bytes).then_some(character)
        })
        .collect()
}

/// Render the bounded per-metric live band from one `live_metrics` table:
/// catalog-resolvable tags carrying a finite average, in catalog
/// `display_order` (unordered tags last, header-name order within ties), at
/// most [`METRIC_ROWS`] rows. Values are already display-unit converted by the
/// producer, so each row prints the spec's display unit. Tags outside the
/// catalog (dynamic or forward-compatible) are skipped.
fn live_metric_rows(metrics: &[LiveMetricV2]) -> Vec<String> {
    let mut rows: Vec<(u32, &'static str, String)> = metrics
        .iter()
        .filter_map(|metric| {
            let spec =
                aiperf_core::model::metrics::catalog::spec_for(MetricTagId::resolve(&metric.tag)?);
            let value = metric.avg.filter(|value| value.is_finite())?;
            let unit = spec.display_unit().unwrap_or_else(|| spec.unit());
            let row = format!("{}: {} {unit}", spec.header(), format_live_value(value));
            Some((spec.display_order().unwrap_or(u32::MAX), spec.header(), row))
        })
        .collect();
    rows.sort_by(|left, right| left.0.cmp(&right.0).then_with(|| left.1.cmp(right.1)));
    rows.truncate(METRIC_ROWS);
    rows.into_iter().map(|(_, _, row)| row).collect()
}

/// Comma-grouped thousands with two decimals — the console exporter's
/// two-decimal visual language for metric values.
fn format_live_value(value: f64) -> String {
    comma_fixed(value, 2)
}

/// Injectable sink for the non-TTY progress lines; production leaves it
/// unset and the lines ride the bounded, sink-encoded stderr writer.
type ProgressLineSink = Arc<dyn Fn(&str) + Send + Sync>;

pub(super) struct RunProgress {
    bars: Option<ProgressBars>,
    /// Whether a session without terminal rows prints the oracle's non-TTY
    /// periodic progress lines (the simple presentation only).
    progress_lines: bool,
    /// The minimum spacing between realtime blocks when the oracle's
    /// realtime block is armed for this session; `None` when disarmed.
    realtime_block: Option<i64>,
    min_update_percent: f64,
    force_announced: AtomicBool,
    state: Mutex<PresentationState>,
    line_sink: Option<ProgressLineSink>,
    /// Injectable sink for the realtime block's console records; production
    /// leaves it unset and the rows ride `tracing`'s console sink.
    block_sink: Option<ProgressLineSink>,
}

struct ProgressBars {
    _multi: MultiProgress,
    phase: ProgressBar,
    snapshot: ProgressBar,
    metrics: Vec<ProgressBar>,
    cancel: ProgressBar,
}

impl RunProgress {
    /// Build stderr terminal rows for the presentation-effective mode. The
    /// caller applies stdout-only defaulting; an explicit simple mode can still
    /// render on terminal stderr with piped stdout. On a piped stderr the
    /// simple presentation prints the oracle's throttled one-line progress
    /// instead (tqdm's non-TTY output); the headless default and
    /// `UiType::None` stay silent. Logs retain their independent stdout sink.
    pub(super) fn new(presentation: UiType, min_update_percent: f64) -> Self {
        let bars = (presentation != UiType::None && std::io::stderr().is_terminal()).then(|| {
            let multi = MultiProgress::with_draw_target(indicatif::ProgressDrawTarget::stderr());
            let style = ProgressStyle::with_template("{msg}")
                .unwrap_or_else(|_| ProgressStyle::default_bar());
            let make = |multi: &MultiProgress| {
                let bar = multi.add(ProgressBar::new_spinner());
                bar.set_style(style.clone());
                bar
            };
            let phase = make(&multi);
            let snapshot = make(&multi);
            let metrics = (0..METRIC_ROWS).map(|_| make(&multi)).collect();
            let cancel = make(&multi);
            ProgressBars {
                _multi: multi,
                phase,
                snapshot,
                metrics,
                cancel,
            }
        });
        Self {
            bars,
            progress_lines: presentation == UiType::Simple,
            realtime_block: None,
            min_update_percent,
            force_announced: AtomicBool::new(false),
            state: Mutex::new(PresentationState::default()),
            line_sink: None,
            block_sink: None,
        }
    }

    /// Arm the oracle's realtime block for this session
    /// ([`realtime_block_armed`]) at the run's live cadence `interval`.
    /// Unarmed by default, so every existing caller keeps its current output
    /// byte-for-byte.
    pub(super) fn with_realtime_block(
        mut self,
        armed: bool,
        interval: std::time::Duration,
    ) -> Self {
        self.realtime_block = armed.then(|| realtime_block_min_spacing_ns(interval));
        self.state
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retains_phase_progress = armed;
        self
    }

    /// Test seam: capture the realtime block's records instead of emitting
    /// them through the process console sink.
    #[cfg(test)]
    fn with_realtime_block_sink(mut self, sink: ProgressLineSink) -> Self {
        self.block_sink = Some(sink);
        self
    }

    /// Emit one rendered realtime block as the oracle does: one console log
    /// record per line, so the rows never interleave with another service's
    /// write on the shared console stream. Terminal rows are suspended for the
    /// write so the block lands in scrollback above the live region.
    fn emit_realtime_block(&self, lines: &[String]) {
        if let Some(sink) = &self.block_sink {
            for line in lines {
                sink(line);
            }
            return;
        }
        let mut emit = || {
            for line in lines {
                tracing::info!("{line}");
            }
        };
        self.with_console_suspended(&mut emit);
    }

    /// Test seam: capture the non-TTY progress lines instead of writing them
    /// to the process's stderr (libtest cannot capture direct stderr writes,
    /// so the lines otherwise leak past the harness). Drops any bars so the
    /// non-TTY path is the one under test even when the test host's stderr
    /// IS a terminal.
    #[cfg(test)]
    fn with_progress_line_sink(mut self, sink: ProgressLineSink) -> Self {
        self.bars = None;
        self.line_sink = Some(sink);
        self
    }

    /// Emit one non-TTY progress line through the injected sink when set
    /// (tests), else the bounded stderr writer, which applies the same
    /// sink-encoding conversion as forwarded child output (PYTHONIOENCODING)
    /// and never panics or blocks indefinitely on a closed or stalled stderr.
    fn emit_progress_line(&self, line: &str) {
        match &self.line_sink {
            Some(sink) => sink(line),
            None => crate::logging::console::write_stderr_bounded(line),
        }
    }

    /// Apply `change` to the presentation state, then refresh the live rows
    /// when this session renders them. State advances even without bars so
    /// the non-TTY periodic progress path sees every event and control and
    /// terminal cleanup preserve the same lifecycle.
    ///
    /// A row whose text did not change is left alone: the event still reaches
    /// the state (and the non-TTY path), but the bar keeps the message it
    /// already shows instead of paying a clone and a redraw for identical
    /// output. The drawn rows are the same either way.
    fn update(&self, change: impl FnOnce(&mut PresentationState)) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Borrow the state itself, not the guard: the row refresh reads the
        // rendered rows and the state fields as disjoint places.
        let state = &mut *guard;
        change(state);
        let Some(bars) = &self.bars else { return };
        if state.rendered.phase != state.phase {
            bars.phase.set_message(state.phase.clone());
            state.rendered.phase.clone_from(&state.phase);
        }
        if state.rendered.snapshot != state.snapshot {
            bars.snapshot.set_message(state.snapshot.clone());
            state.rendered.snapshot.clone_from(&state.snapshot);
        }
        if state.rendered.metrics.len() != bars.metrics.len() {
            state
                .rendered
                .metrics
                .resize(bars.metrics.len(), String::new());
        }
        for (bar, (rendered, row)) in bars.metrics.iter().zip(
            state.rendered.metrics.iter_mut().zip(
                state
                    .metrics
                    .iter()
                    .chain(std::iter::repeat(&String::new())),
            ),
        ) {
            if rendered != row {
                bar.set_message(row.clone());
                rendered.clone_from(row);
            }
        }
        // The cancel row is deliberately never given a message — native
        // cancellation/force notices are not oracle output — so it is created
        // empty and stays empty; there is nothing to clear per event.
    }
}

impl LiveView for RunProgress {
    /// False when the presentation mode renders no terminal rows — stderr is
    /// not a TTY, or the presentation defaulted to `UiType::None`; callers
    /// treat both as plain-output sessions.
    fn is_rendering(&self) -> bool {
        self.bars.is_some()
    }

    fn with_console_suspended(&self, action: &mut dyn FnMut()) {
        match &self.bars {
            Some(bars) => bars._multi.suspend(action),
            None => action(),
        }
    }

    fn write_console_record(
        &self,
        writer: &mut dyn std::io::Write,
        bytes: &[u8],
    ) -> std::io::Result<()> {
        match &self.bars {
            Some(bars) => bars._multi.suspend(|| writer.write_all(bytes)),
            None => writer.write_all(bytes),
        }
    }

    fn on_phase_state(&self, event: &PhaseStateV2) {
        self.update(|state| state.on_phase(event));
    }

    fn on_phase_progress(&self, event: &PhaseProgressV2) {
        let mut progress_line = None;
        self.update(|state| {
            state.on_progress(event);
            // Without terminal rows (a piped stderr) the simple presentation
            // still reports periodic one-line progress, matching the oracle's
            // non-TTY simple mode. The headless default and
            // `UiType::None` stay silent (the oracle's `_apply_verbosity_and_ui`).
            if self.bars.is_none() && self.progress_lines {
                progress_line = state.poll_non_tty_progress(event, self.min_update_percent);
            }
        });
        // Written outside the state lock; no bars exist to suspend.
        if let Some(line) = progress_line {
            self.emit_progress_line(&line);
        }
    }

    fn on_metrics_snapshot(&self, event: &MetricsSnapshotV2) {
        self.update(|state| state.on_snapshot(event));
    }

    fn on_live_metrics(&self, event: &LiveMetricsV2) {
        let mut block = None;
        self.update(|state| {
            state.on_live_metrics(event);
            block = state.on_realtime_block(event, self.realtime_block);
        });
        // Written outside the state lock, like the non-TTY progress line.
        if let Some(lines) = block {
            self.emit_realtime_block(&lines);
        }
    }

    // The simple view renders no worker or GPU tables.
    fn on_worker_status(&self, _event: &WorkerStatusV2) {}

    fn on_gpu_telemetry(&self, _event: &GpuTelemetryV2) {}

    fn on_memory_inventory(&self, _event: &MemoryInventoryV2) {}

    fn on_control_result(&self, event: &ControlResultV2) {
        self.update(|state| state.on_cancel_result(event));
        self.with_console_suspended(&mut || {
            tracing::debug!(outcome = ?event.outcome, command = ?event.command, "control result");
        });
    }

    fn on_cancel_pending(&self) {
        self.update(PresentationState::on_cancel_pending);
    }

    fn on_force(&self) {
        if self.force_announced.swap(true, Ordering::SeqCst) {
            return;
        }
        self.update(PresentationState::on_force);
    }
    fn on_stderr(&self, bytes: &[u8]) {
        let mut completed = Vec::new();
        self.update(|state| completed = state.on_stderr(bytes));
        if let Some(bars) = &self.bars {
            // Forwarded lines print above the live region into scrollback —
            // exactly once, in order, at full length.
            for line in completed {
                bars.phase.println(line);
            }
        }
    }

    fn finish(&self, _success: bool) {
        if let Some(bars) = &self.bars {
            bars.phase.finish_and_clear();
            bars.snapshot.finish_and_clear();
            for bar in &bars.metrics {
                bar.finish_and_clear();
            }
            bars.cancel.finish_and_clear();
        }
    }
}

impl Drop for RunProgress {
    fn drop(&mut self) {
        self.finish(false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::protocol::runner_v2::RunEventKindV2;
    use aiperf_core::protocol::runner_v2::event::{PhaseProgressStatsV2, SnapshotCoverageV2};
    use aiperf_core::protocol::runner_v2::{PhaseKindV2, PhaseLifecycleStateV2};

    #[test]
    fn min_update_percent_matches_oracle_bounds_and_default() {
        assert_eq!(parse_min_update_percent(None).unwrap(), 1.0);
        for (raw, expected) in [
            ("0.01", 0.01),
            ("1.0", 1.0),
            (" 25 ", 25.0),
            ("100", 100.0),
            ("1e1", 10.0),
            ("+1", 1.0),
            (".01", 0.01),
            ("1_0", 10.0),
            ("+_1", 1.0),
            ("1_.0", 1.0),
            ("1e_1", 10.0),
        ] {
            assert_eq!(
                parse_min_update_percent(Some(raw.to_owned())).unwrap(),
                expected
            );
        }
        for raw in [
            "", "invalid", "0", "-1", "0.009", "100.01", "NaN", "inf", "-inf", "1e309", "１", "_1",
            "1_", "1__0", " 1_0", "1_0 ", " 1_0 ",
        ] {
            let error = parse_min_update_percent(Some(raw.to_owned())).unwrap_err();
            assert_eq!(error.var(), "AIPERF_UI_MIN_UPDATE_PERCENT");
            assert!(error.message().contains(&format!("{raw:?}")), "{error}");
            assert!(error.message().contains("0.01..=100"), "{error}");
        }
    }

    #[test]
    fn non_tty_progress_honors_configured_throttle_step() {
        let (mut view, captured) = non_tty_progress();
        view.min_update_percent = parse_min_update_percent(Some("25".to_owned())).unwrap();
        for completed in [0, 1, 24, 25, 49, 50, 99, 100] {
            view.on_phase_progress(&progress("profiling", completed, Some(100)));
        }
        let lines = captured.lock().unwrap();
        assert_eq!(lines.len(), 4);
        for (line, completed) in lines.iter().zip([0, 25, 50, 99]) {
            assert!(
                line.contains(&format!("{completed}/100 requests")),
                "{line}"
            );
        }
    }

    #[test]
    fn non_tty_override_applies_to_duration_grace_and_bar_changes() {
        let (mut view, captured) = non_tty_progress();
        view.min_update_percent = 25.0;
        for observed_at_ns in [
            0,
            2_400_000_000,
            2_500_000_000,
            4_900_000_000,
            5_000_000_000,
        ] {
            view.on_phase_progress(&duration_progress("profiling", observed_at_ns));
        }
        assert_eq!(captured.lock().unwrap().len(), 3);
        let mut grace = progress("profiling", 0, Some(1000));
        grace.stats.timeout_triggered = true;
        grace.stats.requests_sent = 100;
        view.on_phase_progress(&grace);
        for cancelled in [24, 25, 49, 50] {
            grace.stats.requests_cancelled = cancelled;
            view.on_phase_progress(&grace);
        }
        assert_eq!(captured.lock().unwrap().len(), 6);
        grace.stats.requests_sent = 0;
        view.on_phase_progress(&grace);
        assert_eq!(captured.lock().unwrap().len(), 6);
        view.on_phase_progress(&progress("next", 0, None));
        view.on_phase_progress(&progress("next", 99, None));
        assert_eq!(captured.lock().unwrap().len(), 7);
    }

    #[test]
    fn non_tty_override_applies_to_unknown_total_session_measure() {
        let (mut view, captured) = non_tty_progress();
        view.min_update_percent = 25.0;
        let mut event = progress("profiling", 0, None);
        event.stats.expected_num_sessions = Some(100);
        for completed in [0, 24, 25, 49, 50] {
            event.stats.completed_sessions = completed;
            view.on_phase_progress(&event);
        }
        assert_eq!(captured.lock().unwrap().len(), 3);
    }

    #[test]
    fn non_tty_override_accepts_minimum_and_maximum_steps() {
        for (threshold, total, below, at) in [(0.01, 10_000, 0, 1), (100.0, 100, 99, 100)] {
            let (mut view, captured) = non_tty_progress();
            view.min_update_percent = threshold;
            view.on_phase_progress(&progress("profiling", 0, Some(total)));
            view.on_phase_progress(&progress("profiling", below, Some(total)));
            assert_eq!(captured.lock().unwrap().len(), 1);
            view.on_phase_progress(&progress("profiling", at, Some(total)));
            assert_eq!(captured.lock().unwrap().len(), 2);
        }
    }

    #[test]
    fn non_tty_progress_env_override_reaches_raw_stderr() {
        const CHILD: &str = "AIPERF_TEST_PROGRESS_ENV_CHILD";
        const TEST_NAME: &str = concat!(
            "profile::progress::tests::",
            "non_tty_progress_env_override_reaches_raw_stderr"
        );
        if std::env::var_os(CHILD).is_none() {
            for (value, expected) in [
                (None, vec![0, 1, 24, 25, 49, 50, 99, 100]),
                (Some("25"), vec![0, 25, 50, 99]),
            ] {
                let mut command = std::process::Command::new(std::env::current_exe().unwrap());
                command
                    .args(["--exact", TEST_NAME, "--nocapture"])
                    .env(CHILD, "1")
                    .env_remove(MIN_UPDATE_PERCENT_ENV);
                if let Some(value) = value {
                    command.env(MIN_UPDATE_PERCENT_ENV, value);
                }
                let output = command.output().unwrap();
                assert!(
                    output.status.success(),
                    "{}",
                    String::from_utf8_lossy(&output.stdout)
                );
                let stderr = String::from_utf8(output.stderr).unwrap();
                let rows: Vec<_> = stderr
                    .lines()
                    .filter(|line| line.starts_with("phase profiling started · "))
                    .collect();
                assert_eq!(rows.len(), expected.len(), "{stderr}");
                for (row, completed) in rows.iter().zip(expected) {
                    assert!(row.contains(&format!("{completed}/100 requests")), "{row}");
                }
                assert!(
                    !stderr.contains('\r') && !stderr.contains('\u{1b}'),
                    "{stderr}"
                );
            }
            return;
        }
        let mut view = RunProgress::new(UiType::Simple, min_update_percent().unwrap());
        view.bars = None;
        for completed in [0, 1, 24, 25, 49, 50, 99, 100] {
            view.on_phase_progress(&progress("profiling", completed, Some(100)));
        }
    }

    #[test]
    fn repeated_force_is_announced_only_once() {
        let progress = RunProgress::new(UiType::None, 1.0);
        assert!(!progress.force_announced.load(Ordering::SeqCst));
        progress.on_force();
        progress.on_force();
        progress.on_force();
        assert!(progress.force_announced.load(Ordering::SeqCst));
    }

    #[test]
    fn headless_cancellation_only_changes_state_without_action_notices() {
        // Native cancel/force notices are not oracle output: a no-bars simple
        // session (whose progress lines do print) emits nothing for them.
        let (progress, captured) = non_tty_progress();
        progress.on_cancel_pending();
        progress.on_force();
        assert!(progress.force_announced.load(Ordering::SeqCst));
        assert!(!progress.is_rendering());
        assert!(captured.lock().unwrap().is_empty());
    }

    #[test]
    fn ui_none_suppresses_rows_regardless_of_terminal() {
        // The suppression must hold on any terminal state: `UiType::None` is an
        // explicit opt-out, not the headless fallback.
        assert!(!RunProgress::new(UiType::None, 1.0).is_rendering());
    }

    fn control_result(
        command: ControlCommandV2,
        outcome: ControlOutcomeV2,
        reason: Option<ControlRejectReasonV2>,
    ) -> ControlResultV2 {
        ControlResultV2 {
            protocol_version: 2,
            event: RunEventKindV2::ControlResult,
            sequence: 1,
            benchmark_id: "bm".to_owned(),
            command_id: "cmd".to_owned(),
            command,
            outcome,
            reason,
        }
    }

    #[test]
    fn pending_and_matching_results() {
        let mut state = PresentationState::default();
        state.on_cancel_pending();
        let pending = "Cancelling… (press Ctrl-C again to skip drain)";
        assert_eq!(state.cancel, pending);
        state.on_cancel_result(&control_result(
            ControlCommandV2::Cancel,
            ControlOutcomeV2::Accepted,
            None,
        ));
        assert_eq!(state.cancel, pending);
        state.on_cancel_result(&control_result(
            ControlCommandV2::Cancel,
            ControlOutcomeV2::AlreadyApplied,
            None,
        ));
        assert_eq!(state.cancel, pending);
        // A non-cancel command's result never changes the cancel row.
        state.on_cancel_result(&control_result(
            ControlCommandV2::EnableLiveGpuTelemetry,
            ControlOutcomeV2::Rejected,
            Some(ControlRejectReasonV2::TerminalStarted),
        ));
        assert_eq!(state.cancel, pending);
        state.on_cancel_result(&control_result(
            ControlCommandV2::Cancel,
            ControlOutcomeV2::Rejected,
            Some(ControlRejectReasonV2::TerminalStarted),
        ));
        assert_eq!(state.cancel, "cancelling (rejected: terminal_started)");
        state.on_force();
        assert_eq!(state.cancel, "Skipping drain; saving partial results…");
    }

    #[test]
    fn stderr_is_sanitized_and_split_into_lines() {
        let mut state = PresentationState::default();
        let completed = state.on_stderr(b"one\n\x1b[31mred\x1b[0m\x00\nthree\nfour\nfive\n");
        assert_eq!(completed, ["one", "red", "three", "four", "five"]);
        // A bidi override (Cf) and the Zl/Zp separators are not Cc, so a
        // Cc-only filter would forward them into the progress line.
        let mut state = PresentationState::default();
        let completed = state.on_stderr("a\u{202e}b\u{2028}c\u{2029}d\n".as_bytes());
        assert_eq!(completed, ["abcd"]);
    }

    #[test]
    fn stderr_lines_pass_through_whole_until_the_defensive_bound() {
        let mut state = PresentationState::default();
        // A realistic long diagnostic line is forwarded intact.
        let long = format!("elapsed_s=15.000055405 {}", "detail ".repeat(80));
        let completed = state.on_stderr(format!("{long}\n").as_bytes());
        assert_eq!(completed, [long]);
        // Only the defensive bound cuts, and then with an explicit marker.
        let _ = state.on_stderr(&vec![b'x'; MAX_LOG_LINE_BYTES + 128]);
        let completed = state.on_stderr(b"\n");
        assert_eq!(completed[0].len(), MAX_LOG_LINE_BYTES + '…'.len_utf8());
        assert!(completed[0].ends_with('…'));
        assert_eq!(completed[0].chars().filter(|c| *c == '…').count(), 1);
    }

    fn progress(phase_name: &str, completed_requests: u64, total: Option<u64>) -> PhaseProgressV2 {
        PhaseProgressV2 {
            protocol_version: 2,
            event: RunEventKindV2::PhaseProgress,
            sequence: 1,
            benchmark_id: "bm".to_owned(),
            phase_index: 1,
            phase_name: phase_name.to_owned(),
            phase_kind: PhaseKindV2::Profiling,
            revision: 0,
            observed_at_ns: 0,
            stats: PhaseProgressStatsV2 {
                // A started phase: the oracle's `requests_progress_percent`
                // returns `None` until `start_ns` is present.
                start_ns: Some(0),
                requests_completed: completed_requests,
                total_expected_requests: total,
                requests_per_second: Some(2.5),
                requests_eta_sec: Some(30.0),
                ..PhaseProgressStatsV2::default()
            },
        }
    }

    /// A duration-bounded phase progress observation at `observed_at_ns`
    /// nanoseconds past the phase start.
    fn duration_progress(phase_name: &str, observed_at_ns: i64) -> PhaseProgressV2 {
        let mut event = progress(phase_name, 0, None);
        event.observed_at_ns = observed_at_ns;
        event.stats.expected_duration_sec = Some(10.0);
        event
    }

    /// A view built for `presentation` whose non-TTY progress lines are
    /// captured. The sink seam drops the bars, so the non-TTY path is under
    /// test on any host — including one whose stderr IS a terminal.
    fn capturing_view(presentation: UiType) -> (RunProgress, Arc<Mutex<Vec<String>>>) {
        let captured = Arc::new(Mutex::new(Vec::new()));
        let sink_lines = Arc::clone(&captured);
        let view = RunProgress::new(presentation, 1.0).with_progress_line_sink(Arc::new(
            move |line: &str| {
                sink_lines.lock().unwrap().push(line.to_owned());
            },
        ));
        (view, captured)
    }

    fn non_tty_progress() -> (RunProgress, Arc<Mutex<Vec<String>>>) {
        capturing_view(UiType::Simple)
    }

    #[test]
    fn non_tty_progress_emits_periodic_one_line_progress() {
        let (view, captured) = non_tty_progress();
        // The first observation of a phase always prints (the oracle's bar
        // appears immediately).
        view.on_phase_progress(&progress("profiling", 0, Some(100)));
        // Sub-threshold advances stay quiet (< the default 1% since the
        // last printed line).
        view.on_phase_progress(&progress("profiling", 0, Some(1000)));
        view.on_phase_progress(&progress("profiling", 5, Some(1000)));
        // A >= 1% advance prints again.
        view.on_phase_progress(&progress("profiling", 10, Some(1000)));
        // A further sub-threshold advance does not.
        view.on_phase_progress(&progress("profiling", 15, Some(1000)));
        view.on_phase_progress(&progress("profiling", 20, Some(1000)));
        let lines = captured.lock().unwrap();
        assert_eq!(
            lines.as_slice(),
            [
                "phase profiling started · 0/100 requests (0%) · 2.50 req/s · ETA 30s\n",
                "phase profiling started · 10/1000 requests (1%) · 2.50 req/s · ETA 30s\n",
                "phase profiling started · 20/1000 requests (2%) · 2.50 req/s · ETA 30s\n",
            ]
        );
    }

    #[test]
    fn non_tty_progress_prints_the_first_observation_of_a_new_phase() {
        let (view, captured) = non_tty_progress();
        view.on_phase_progress(&progress("warmup", 10, Some(100)));
        view.on_phase_progress(&progress("profiling", 0, Some(100)));
        let lines = captured.lock().unwrap();
        assert_eq!(
            lines.as_slice(),
            [
                "phase warmup started · 10/100 requests (10%) · 2.50 req/s · ETA 30s\n",
                "phase profiling started · 0/100 requests (0%) · 2.50 req/s · ETA 30s\n",
            ]
        );
    }

    #[test]
    fn non_tty_progress_without_a_known_total_and_no_expectations_stays_silent() {
        // The oracle's `update(None)` returns without moving the bar: with no
        // total and no duration/session expectations there is no throttle
        // measure, so after the first observation (the bar-creation analog) a
        // count increase alone never prints.
        let (view, captured) = non_tty_progress();
        view.on_phase_progress(&progress("profiling", 5, None));
        view.on_phase_progress(&progress("profiling", 5, None));
        view.on_phase_progress(&progress("profiling", 12, None));
        let lines = captured.lock().unwrap();
        assert_eq!(
            lines.as_slice(),
            ["phase profiling started · 5 requests · 2.50 req/s · ETA 30s\n"]
        );
    }

    #[test]
    fn non_tty_progress_switches_to_the_grace_bar_key_and_measure_on_timeout() {
        // Once `timeout_triggered` is set the bar switches to the
        // "{Phase} Grace Period" key and throttles on
        // (completed+cancelled)/sent — never the phase's authored total.
        let (view, captured) = non_tty_progress();
        let event = |sent: u64, completed: u64, cancelled: u64, timeout: bool| {
            let mut event = progress("profiling", completed, Some(200_000));
            event.stats.requests_sent = sent;
            event.stats.requests_cancelled = cancelled;
            event.stats.timeout_triggered = timeout;
            event
        };
        // Pre-grace: known-total keying (1%); first observation prints.
        view.on_phase_progress(&event(5_000, 2_000, 0, false));
        // The timeout flip prints immediately on the grace measure
        // (2000/5000 = 40%) under the grace bar name.
        view.on_phase_progress(&event(5_000, 2_000, 0, true));
        // +0.98% of grace (40% -> 40.98%): quiet.
        view.on_phase_progress(&event(5_000, 2_049, 0, true));
        // +1% and beyond prints again (42%).
        view.on_phase_progress(&event(5_000, 2_100, 0, true));
        // Cancelled requests count toward the grace measure (47%).
        view.on_phase_progress(&event(5_000, 2_100, 250, true));
        assert_eq!(
            captured.lock().unwrap().as_slice(),
            [
                "phase profiling started · 2000/200000 requests (1%) · 2.50 req/s · ETA 30s\n",
                "phase profiling grace period · 2000/5000 requests (40%) · 2.50 req/s · ETA 30s\n",
                "phase profiling grace period · 2100/5000 requests (42%) · 2.50 req/s · ETA 30s\n",
                "phase profiling grace period · 2350/5000 requests (47%) · 2.50 req/s · ETA 30s\n",
            ]
        );
    }

    #[test]
    fn non_tty_progress_on_a_duration_phase_throttles_by_elapsed_percent() {
        // The oracle's throttle for a duration-bounded phase is the elapsed
        // percent of the expected duration (its `requests_progress_percent`
        // time leg), not the request count — recomputed from the event's own
        // `start_ns`/`expected_duration_sec` at its `observed_at_ns`.
        let (view, captured) = non_tty_progress();
        // First observation (t=0, 0.0%): prints immediately.
        view.on_phase_progress(&duration_progress("profiling", 0));
        // t=100ms of 10s is exactly +1.0%: prints.
        view.on_phase_progress(&duration_progress("profiling", 100_000_000));
        // t=150ms (+1.5% since start, +0.5% since the last line): quiet.
        view.on_phase_progress(&duration_progress("profiling", 150_000_000));
        // t=250ms (+1.5% since the last printed 1.0%): prints.
        view.on_phase_progress(&duration_progress("profiling", 250_000_000));
        // A line arrives per full percent step of the phase's expected
        // duration, never per engine tick alone.
        assert_eq!(captured.lock().unwrap().len(), 3);
    }

    #[test]
    fn non_tty_progress_with_a_known_total_throttles_on_completed_over_total_only() {
        // The oracle's known-total bar throttles on
        // completed/total only — the duration/session legs of
        // `requests_progress_percent` never advance it. Fixture: 200k
        // requests with a 20s expected duration, where the duration leg runs
        // far ahead of requests.
        let (view, captured) = non_tty_progress();
        let event = |completed: u64, observed_at_ns: i64| {
            let mut event = progress("profiling", completed, Some(200_000));
            event.observed_at_ns = observed_at_ns;
            event.stats.expected_duration_sec = Some(20.0);
            event
        };
        // First observation prints (the bar appears immediately).
        view.on_phase_progress(&event(0, 0));
        // Duration runs ahead (25% then 50% elapsed) with requests still at
        // 0%: the oracle stays quiet; the throttle must not re-print 0%/1%.
        view.on_phase_progress(&event(0, 5_000_000_000));
        view.on_phase_progress(&event(0, 10_000_000_000));
        // Requests reach exactly 1% of the total: prints.
        view.on_phase_progress(&event(2_000, 12_000_000_000));
        // Duration at 90% with requests at 1.25%: still quiet.
        view.on_phase_progress(&event(2_500, 18_000_000_000));
        // Requests reach 2%: prints.
        view.on_phase_progress(&event(4_000, 19_000_000_000));
        assert_eq!(
            captured.lock().unwrap().as_slice(),
            [
                "phase profiling started · 0/200000 requests (0%) · 2.50 req/s · ETA 30s\n",
                "phase profiling started · 2000/200000 requests (1%) · 2.50 req/s · ETA 30s\n",
                "phase profiling started · 4000/200000 requests (2%) · 2.50 req/s · ETA 30s\n",
            ]
        );
    }

    #[test]
    fn non_tty_progress_updates_state_on_every_event_while_throttling_output() {
        // State and output are distinct: every event updates the phase row,
        // while only the oracle's throttle decides what is printed.
        let (view, captured) = non_tty_progress();
        view.on_phase_progress(&progress("profiling", 0, Some(1000)));
        view.on_phase_progress(&progress("profiling", 4, Some(1000)));
        assert!(
            view.state
                .lock()
                .unwrap()
                .phase
                .contains("4/1000 requests (0%)")
        );
        assert_eq!(
            captured.lock().unwrap().as_slice(),
            ["phase profiling started · 0/1000 requests (0%) · 2.50 req/s · ETA 30s\n"]
        );
    }

    #[test]
    fn nonterminal_progress_updates_state_without_periodic_output() {
        // A headless default run (nonterminal stdout, no `--ui`) presents
        // `none` (the oracle's `_apply_verbosity_and_ui`): state still
        // advances, but no periodic progress line is printed, and
        // no cancel/force notice either.
        let (view, captured) = capturing_view(UiType::None);
        view.on_phase_progress(&progress("profiling", 0, Some(100)));
        view.on_phase_progress(&progress("profiling", 50, Some(100)));
        assert!(!view.is_rendering());
        assert!(
            view.state
                .lock()
                .unwrap()
                .phase
                .contains("50/100 requests (50%)")
        );
        view.on_cancel_pending();
        view.on_force();
        assert!(view.force_announced.load(Ordering::SeqCst));
        assert!(captured.lock().unwrap().is_empty());
    }

    fn snapshot(scope: SnapshotScopeV2, metrics: &[(&str, Option<f64>)]) -> MetricsSnapshotV2 {
        MetricsSnapshotV2 {
            protocol_version: 2,
            event: RunEventKindV2::MetricsSnapshot,
            sequence: 1,
            benchmark_id: "bm".to_owned(),
            scope,
            revision: 0,
            observed_at_ns: 0,
            coverage: SnapshotCoverageV2 {
                worker_groups_observed: 1,
                worker_groups_expected: 2,
                stale_worker_groups: Vec::new(),
            },
            metrics: metrics
                .iter()
                .map(|(name, value)| ((*name).to_owned(), *value))
                .collect(),
        }
    }

    fn metric(tag: &str, avg: Option<f64>) -> LiveMetricV2 {
        LiveMetricV2 {
            tag: tag.to_owned(),
            header: String::new(),
            unit: String::new(),
            avg,
            min: None,
            max: None,
            p1: None,
            p5: None,
            p10: None,
            p25: None,
            p50: None,
            p75: None,
            p90: None,
            p95: None,
            p99: None,
            std: None,
            count: None,
            sum: None,
            current: None,
        }
    }

    fn live(scope: SnapshotScopeV2, metrics: Vec<LiveMetricV2>) -> LiveMetricsV2 {
        LiveMetricsV2 {
            profiling_final_sequence: None,
            protocol_version: 2,
            event: RunEventKindV2::LiveMetrics,
            sequence: 1,
            benchmark_id: "bm".to_owned(),
            scope,
            revision: 0,
            observed_at_ns: 0,
            coverage: SnapshotCoverageV2 {
                worker_groups_observed: 1,
                worker_groups_expected: 1,
                stale_worker_groups: Vec::new(),
            },
            metrics,
        }
    }

    fn profiling() -> SnapshotScopeV2 {
        SnapshotScopeV2::Phase {
            phase_index: 0,
            phase_name: "profiling".to_owned(),
        }
    }

    #[test]
    fn snapshot_has_coverage_and_completed_count() {
        let mut state = PresentationState::default();
        state.on_snapshot(&snapshot(profiling(), &[("request_count", Some(12.0))]));
        assert_eq!(
            state.snapshot,
            "snapshot profiling: 12 requests completed · coverage 1/2 groups"
        );
    }

    #[test]
    fn live_metrics_render_the_band_in_display_order() {
        let mut state = PresentationState::default();
        state.on_live_metrics(&live(
            SnapshotScopeV2::Run,
            vec![
                metric("request_count", Some(12.0)),
                metric("request_latency", Some(1500.25)),
                metric("time_to_first_token", Some(45.5)),
                // Outside the catalog: skipped.
                metric("unknown_future_metric", Some(1.0)),
                // No value this table: skipped.
                metric("output_token_throughput", None),
            ],
        ));
        // Build expectations from the catalog itself so a header/unit copy
        // edit stays a passing change; the ordering and selection are what
        // this test pins.
        let row = |name: &str, value: &str| {
            let spec =
                aiperf_core::model::metrics::catalog::spec_for(MetricTagId::resolve(name).unwrap());
            format!(
                "{}: {value} {}",
                spec.header(),
                spec.display_unit().unwrap_or_else(|| spec.unit())
            )
        };
        assert_eq!(
            state.metrics,
            [
                row("time_to_first_token", "45.50"),
                row("request_latency", "1,500.25"),
                row("request_count", "12.00"),
            ]
        );
    }

    #[test]
    fn phase_scoped_tables_shadow_run_scoped_ones() {
        let mut state = PresentationState::default();
        state.on_live_metrics(&live(
            SnapshotScopeV2::Run,
            vec![metric("request_count", Some(1.0))],
        ));
        assert_eq!(state.metrics.len(), 1);
        state.on_live_metrics(&live(profiling(), vec![metric("request_count", Some(2.0))]));
        assert!(state.metrics[0].contains("2.00"));
        // A later run-scoped table must not flip the band back.
        state.on_live_metrics(&live(
            SnapshotScopeV2::Run,
            vec![metric("request_count", Some(3.0))],
        ));
        assert!(state.metrics[0].contains("2.00"));
        state.on_snapshot(&snapshot(
            SnapshotScopeV2::Run,
            &[("request_count", Some(3.0))],
        ));
        assert!(state.snapshot.is_empty());
    }

    #[test]
    fn metric_band_is_capped_at_eight_rows() {
        let mut state = PresentationState::default();
        let metrics = [
            "goodput",
            "input_sequence_length",
            "inter_token_latency",
            "output_sequence_length",
            "output_token_throughput",
            "output_token_throughput_per_user",
            "request_count",
            "request_latency",
            "request_throughput",
            "time_to_first_token",
            "time_to_second_token",
        ]
        .into_iter()
        .map(|name| metric(name, Some(1.0)))
        .collect();
        state.on_live_metrics(&live(SnapshotScopeV2::Run, metrics));
        assert_eq!(state.metrics.len(), METRIC_ROWS);
        // The set's lowest display_order wins the first row ...
        assert!(state.metrics[0].starts_with("Time to First Token:"));
        // ... and its three highest-ordered metrics fall off the band.
        for cut in ["Request Throughput:", "Goodput:", "Request Count:"] {
            assert!(!state.metrics.iter().any(|row| row.starts_with(cut)));
        }
    }

    #[test]
    fn phase_row_shows_lifecycle_progress_rate_and_eta() {
        let mut state = PresentationState::default();
        state.on_phase(&PhaseStateV2 {
            protocol_version: 2,
            event: RunEventKindV2::PhaseState,
            sequence: 1,
            benchmark_id: "bm".to_owned(),
            phase_index: 1,
            phase_name: "profiling".to_owned(),
            phase_kind: PhaseKindV2::Profiling,
            revision: 1,
            state: PhaseLifecycleStateV2::Started,
            observed_at_ns: 0,
            completion_reason: None,
        });
        assert_eq!(state.phase, "phase profiling started");
        state.on_progress(&PhaseProgressV2 {
            protocol_version: 2,
            event: RunEventKindV2::PhaseProgress,
            sequence: 2,
            benchmark_id: "bm".to_owned(),
            phase_index: 1,
            phase_name: "profiling".to_owned(),
            phase_kind: PhaseKindV2::Profiling,
            revision: 0,
            observed_at_ns: 0,
            stats: PhaseProgressStatsV2 {
                requests_completed: 25,
                total_expected_requests: Some(100),
                requests_per_second: Some(2.5),
                requests_eta_sec: Some(30.0),
                ..PhaseProgressStatsV2::default()
            },
        });
        assert_eq!(
            state.phase,
            "phase profiling started · 25/100 requests (25%) · 2.50 req/s · ETA 30s"
        );
    }

    #[test]
    fn live_value_is_comma_grouped_two_decimals() {
        assert_eq!(format_live_value(0.0), "0.00");
        assert_eq!(format_live_value(-0.0), "-0.00");
        assert_eq!(format_live_value(12.5), "12.50");
        assert_eq!(format_live_value(1_500.25), "1,500.25");
        assert_eq!(format_live_value(-2_345_678.9), "-2,345,678.90");
    }

    // -- The oracle's realtime block ---------------------------------------
    //
    // Mirrors Python AIPerf's realtime-block renderer tests
    // (pinned 62510dc2b). Latency percentile inputs are milliseconds because
    // the live table is display-unit converted upstream.

    /// A live metric carrying the supplied percentiles.
    fn percentile_metric(
        tag: &str,
        unit: &str,
        p50: Option<f64>,
        p75: Option<f64>,
        p90: Option<f64>,
        p95: Option<f64>,
        p99: Option<f64>,
    ) -> LiveMetricV2 {
        LiveMetricV2 {
            tag: tag.to_owned(),
            header: tag.to_owned(),
            unit: unit.to_owned(),
            p50,
            p75,
            p90,
            p95,
            p99,
            ..metric(tag, None)
        }
    }

    /// The oracle test's `_baseline_metrics()`.
    fn baseline_metrics() -> Vec<LiveMetricV2> {
        vec![
            metric("request_throughput", Some(39.8)),
            metric("output_token_throughput", Some(1820.0)),
            percentile_metric(
                "time_to_first_token",
                "ms",
                Some(80.0),
                Some(120.0),
                Some(150.0),
                Some(180.0),
                Some(240.0),
            ),
            percentile_metric(
                "inter_token_latency",
                "ms",
                Some(12.0),
                Some(15.0),
                Some(18.0),
                Some(22.0),
                Some(35.0),
            ),
            percentile_metric(
                "request_latency",
                "ms",
                Some(320.0),
                Some(450.0),
                Some(560.0),
                Some(680.0),
                Some(910.0),
            ),
        ]
    }

    /// The oracle test's `_phase_stats()`: a profiling phase that started
    /// `elapsed_s` seconds ago with `completed` records, `errors` of them
    /// failing.
    fn realtime_stats(completed: u64, errors: u64, elapsed_s: f64) -> PhaseProgressStatsV2 {
        let start_ns = 1_000_000_000_000_000_000;
        PhaseProgressStatsV2 {
            start_ns: Some(start_ns),
            records_end_ns: Some(start_ns + (elapsed_s * 1e9) as i64),
            success_records: completed.saturating_sub(errors),
            error_records: errors,
            ..PhaseProgressStatsV2::default()
        }
    }

    /// A profiling phase-progress observation carrying `stats`.
    fn realtime_progress(stats: PhaseProgressStatsV2) -> PhaseProgressV2 {
        PhaseProgressV2 {
            protocol_version: 2,
            event: RunEventKindV2::PhaseProgress,
            sequence: 1,
            benchmark_id: "bm".to_owned(),
            // Matches the `profiling()` scope helper's phase index.
            phase_index: 0,
            phase_name: "profiling".to_owned(),
            phase_kind: PhaseKindV2::Profiling,
            revision: 0,
            observed_at_ns: 1_000_000_000_000_000_000,
            stats,
        }
    }

    fn render(
        metrics: &[LiveMetricV2],
        stats: &PhaseProgressStatsV2,
        prev: Option<(u64, f64)>,
    ) -> String {
        render_realtime_block(metrics, stats, 1_000_000_000_000_000_000, prev)
            .map(|lines| lines.join("\n"))
            .unwrap_or_default()
    }

    #[test]
    fn render_full_block_first_tick() {
        let block = render(&baseline_metrics(), &realtime_stats(1903, 0, 45.2), None);
        let lines: Vec<&str> = block.lines().collect();
        assert_eq!(lines[0], "[realtime 00:45 profiling]");
        assert_eq!(
            lines[1],
            "  rps=39.8 (avg 39.8)  tput_in=-/s  tput_out=1,820/s  done=1,903 ok=1,903 err=0"
        );
        // Values are right-aligned, so strip spaces to assert on the
        // label/value pairs without depending on column padding.
        let packed = block.replace(' ', "");
        assert!(packed.contains("ttftp50=80ms"), "{block}");
        assert!(packed.contains("p95=180ms"), "{block}");
        assert!(packed.contains("p99=240ms"), "{block}");
        assert!(packed.contains("itlp50=12ms"), "{block}");
        assert!(packed.contains("e2ep50=320ms"), "{block}");
    }

    #[test]
    fn render_uses_prev_snapshot_for_delta_rps() {
        let block = render(
            &baseline_metrics(),
            &realtime_stats(1080, 0, 35.0),
            Some((900, 30.0)),
        );
        let lines: Vec<&str> = block.lines().collect();
        assert_eq!(lines[0], "[realtime 00:35 profiling]");
        assert!(
            lines[1].starts_with("  rps=36.0 (avg 39.8)  tput_in=-/s  tput_out=1,820/s"),
            "{}",
            lines[1]
        );
    }

    #[test]
    fn render_missing_itl_renders_dashes() {
        let metrics: Vec<LiveMetricV2> = baseline_metrics()
            .into_iter()
            .filter(|metric| metric.tag != "inter_token_latency")
            .collect();
        let block = render(&metrics, &realtime_stats(1903, 0, 45.2), None);
        assert!(
            block.replace(' ', "").contains("itlp50=-p75=-p95=-p99=-"),
            "{block}"
        );
    }

    #[test]
    fn render_sub_millisecond_value_renders_lt1ms() {
        let mut metrics = baseline_metrics();
        metrics[2].p50 = Some(0.5);
        let block = render(&metrics, &realtime_stats(1903, 0, 45.2), None);
        assert!(block.replace(' ', "").contains("ttftp50=<1ms"), "{block}");
    }

    #[test]
    fn render_elapsed_under_one_hour_uses_mmss() {
        let block = render(&baseline_metrics(), &realtime_stats(1903, 0, 125.0), None);
        assert!(block.starts_with("[realtime 02:05 profiling]"), "{block}");
    }

    #[test]
    fn render_elapsed_over_one_hour_uses_hmmss() {
        let block = render(&baseline_metrics(), &realtime_stats(1903, 0, 3725.0), None);
        assert!(block.starts_with("[realtime 1:02:05 profiling]"), "{block}");
    }

    #[test]
    fn render_zero_completed_returns_empty_string() {
        let metrics = vec![
            metric("request_throughput", Some(0.0)),
            metric("output_token_throughput", Some(0.0)),
        ];
        assert_eq!(render(&metrics, &realtime_stats(0, 0, 2.0), None), "");
    }

    #[test]
    fn render_seq_rows_show_isl_osl_percentiles() {
        let mut metrics = baseline_metrics();
        metrics.push(percentile_metric(
            "input_sequence_length",
            "tokens",
            Some(123_952.0),
            Some(245_124.0),
            Some(391_085.0),
            None,
            Some(720_485.0),
        ));
        metrics.push(percentile_metric(
            "output_sequence_length",
            "tokens",
            Some(261.0),
            Some(664.0),
            Some(1614.0),
            None,
            Some(7013.0),
        ));
        let block = render(&metrics, &realtime_stats(1903, 0, 45.2), None);
        let packed = block.replace(' ', "");
        // ISL/OSL report p90 (not p95) in the third column; the (tokens)
        // suffix marks units.
        assert!(packed.contains("islp50=123,952"), "{block}");
        assert!(packed.contains("p75=245,124"), "{block}");
        assert!(packed.contains("p90=391,085"), "{block}");
        assert!(packed.contains("p99=720,485"), "{block}");
        assert!(packed.contains("oslp50=261"), "{block}");
        assert!(packed.contains("p90=1,614"), "{block}");
        assert!(packed.contains("p99=7,013"), "{block}");
        assert!(packed.contains("(tokens)"), "{block}");
    }

    #[test]
    fn render_seq_rows_omitted_when_metrics_absent() {
        let block = render(&baseline_metrics(), &realtime_stats(1903, 0, 45.2), None);
        assert!(!block.contains("isl"), "{block}");
        assert!(!block.contains("osl"), "{block}");
        assert!(!block.contains("(tokens)"), "{block}");
    }

    #[test]
    fn render_tot_row_follows_the_sequence_rows() {
        let mut metrics = baseline_metrics();
        metrics.push(metric("total_isl", Some(53_555_186.0)));
        metrics.push(metric("total_osl", Some(509_605.0)));
        let block = render(&metrics, &realtime_stats(1903, 0, 45.2), None);
        let lines: Vec<&str> = block.lines().collect();
        // One space-pair after the padded label, like every other row.
        assert_eq!(
            lines.last().copied(),
            Some("  tot     in=53,555,186  out=509,605"),
            "{block}"
        );
    }

    #[test]
    fn render_never_emits_a_trace_row() {
        // The live table never carries the final-summary-only prefix-cache
        // metric; even if one arrived, the block has no row for it.
        let mut metrics = baseline_metrics();
        metrics.push(metric("theoretical_prefix_cache_hit", Some(97.5)));
        let block = render(&metrics, &realtime_stats(1903, 0, 45.2), None);
        assert!(!block.contains("trace"), "{block}");
    }

    #[test]
    fn render_error_counts_are_grouped_and_separate_from_success() {
        let block = render(&baseline_metrics(), &realtime_stats(1903, 7, 45.2), None);
        assert!(block.contains("done=1,903 ok=1,896 err=7"), "{block}");
    }

    // -- The gate -----------------------------------------------------------

    #[test]
    fn realtime_block_armed_requires_the_opt_in_and_a_non_dashboard_ui() {
        // Unarmed without the explicit opt-in, whatever the UI type.
        assert!(!realtime_block_armed(UiType::None, false, None));
        assert!(!realtime_block_armed(UiType::Simple, false, Some(30.0)));
        // The dashboard renders the same metrics itself.
        assert!(!realtime_block_armed(UiType::Dashboard, true, None));
        // The opt-in opens the gate for every other UI type.
        assert!(realtime_block_armed(UiType::None, true, None));
        assert!(realtime_block_armed(UiType::Simple, true, Some(30.0)));
        // `--stats-interval 0` disables only the per-tick log block.
        assert!(!realtime_block_armed(UiType::None, true, Some(0.0)));
    }

    #[test]
    fn parse_realtime_metrics_enabled_accepts_pydantic_spellings() {
        assert!(!parse_realtime_metrics_enabled(None).expect("unset"));
        for raw in ["true", "TRUE", "1", "yes", "y", "on", "t"] {
            assert!(
                parse_realtime_metrics_enabled(Some(raw.to_owned())).expect(raw),
                "{raw}"
            );
        }
        for raw in ["false", "FALSE", "0", "no", "n", "off", "f"] {
            assert!(
                !parse_realtime_metrics_enabled(Some(raw.to_owned())).expect(raw),
                "{raw}"
            );
        }
        let error = parse_realtime_metrics_enabled(Some("maybe".to_owned())).expect_err("rejected");
        assert_eq!(error.var(), "AIPERF_UI_REALTIME_METRICS_ENABLED");
    }

    // -- The view's block emission -----------------------------------------

    /// A view whose realtime block records are captured.
    fn realtime_view(armed: bool) -> (RunProgress, Arc<Mutex<Vec<String>>>) {
        let captured = Arc::new(Mutex::new(Vec::new()));
        let sink_lines = Arc::clone(&captured);
        let view = RunProgress::new(UiType::None, 1.0)
            .with_realtime_block(armed, std::time::Duration::from_secs(30))
            .with_realtime_block_sink(Arc::new(move |line: &str| {
                sink_lines.lock().unwrap().push(line.to_owned());
            }));
        (view, captured)
    }

    #[test]
    fn armed_view_emits_one_record_per_block_row() {
        let (view, captured) = realtime_view(true);
        view.on_phase_progress(&realtime_progress(realtime_stats(1903, 0, 45.2)));
        view.on_live_metrics(&live(profiling(), baseline_metrics()));
        let lines = captured.lock().unwrap();
        // Header, summary, scheduler, then the ttft/itl/e2e/intvty rows.
        assert_eq!(lines.len(), 7, "{lines:?}");
        assert_eq!(lines[0], "[realtime 00:45 profiling]");
        assert!(
            lines[1].starts_with("  rps=39.8 (avg 39.8)  tput_in=-/s  tput_out=1,820/s"),
            "{}",
            lines[1]
        );
        assert!(lines[2].starts_with("  sent="), "{}", lines[2]);
        assert!(lines[3].starts_with("  ttft"), "{}", lines[3]);
        assert!(lines[6].contains("(1/tpot tok/s)"), "{}", lines[6]);
    }

    #[test]
    fn unarmed_view_emits_no_block() {
        let (view, captured) = realtime_view(false);
        view.on_phase_progress(&realtime_progress(realtime_stats(1903, 0, 45.2)));
        view.on_live_metrics(&live(profiling(), baseline_metrics()));
        assert!(captured.lock().unwrap().is_empty());
    }

    #[test]
    fn armed_view_stays_silent_for_a_warmup_scope() {
        let (view, captured) = realtime_view(true);
        let mut warmup = realtime_progress(realtime_stats(1903, 0, 45.2));
        warmup.phase_kind = PhaseKindV2::Warmup;
        view.on_phase_progress(&warmup);
        view.on_live_metrics(&live(profiling(), baseline_metrics()));
        assert!(
            captured.lock().unwrap().is_empty(),
            "the oracle reports the profiling phase only"
        );
    }

    #[test]
    fn armed_view_stays_silent_for_a_run_scope() {
        let (view, captured) = realtime_view(true);
        view.on_phase_progress(&realtime_progress(realtime_stats(1903, 0, 45.2)));
        view.on_live_metrics(&live(SnapshotScopeV2::Run, baseline_metrics()));
        assert!(captured.lock().unwrap().is_empty());
    }

    #[test]
    fn armed_view_stays_silent_until_the_phase_issues_work() {
        let (view, captured) = realtime_view(true);
        view.on_phase_progress(&realtime_progress(realtime_stats(0, 0, 2.0)));
        view.on_live_metrics(&live(profiling(), baseline_metrics()));
        assert!(captured.lock().unwrap().is_empty());
    }

    #[test]
    fn armed_view_shows_in_flight_work_before_the_first_completion() {
        // A server that never answers must not leave the operator blind.
        let (view, captured) = realtime_view(true);
        let mut stats = realtime_stats(0, 0, 2.0);
        stats.requests_sent = 8;
        stats.total_expected_requests = Some(1_000);
        view.on_phase_progress(&realtime_progress(stats));
        view.on_live_metrics(&live(profiling(), baseline_metrics()));
        let lines = captured.lock().unwrap();
        assert!(lines[1].ends_with("done=0 ok=0 err=0"), "{}", lines[1]);
        assert!(
            lines[2].starts_with("  sent=8/1,000  in_flight=8  cancelled=0  duration="),
            "{}",
            lines[2]
        );
    }

    #[test]
    fn scheduler_row_reports_counters_expected_duration_and_drain() {
        let mut stats = realtime_stats(900, 4, 30.0);
        stats.requests_sent = 1_250;
        stats.requests_completed = 900;
        stats.requests_cancelled = 25;
        stats.expected_duration_sec = Some(1_800.0);
        stats.timeout_triggered = true;
        let start_ns = stats.start_ns.unwrap();
        let row = scheduler_row("  ", &stats, start_ns + 65 * 1_000_000_000);
        assert_eq!(
            row,
            "  sent=1,250  in_flight=325  cancelled=25  duration=01:05/30:00  draining"
        );
        // No expectations and no timeout: the bare counters and elapsed time.
        stats.expected_duration_sec = None;
        stats.timeout_triggered = false;
        let row = scheduler_row("  ", &stats, start_ns + 5 * 1_000_000_000);
        assert_eq!(
            row,
            "  sent=1,250  in_flight=325  cancelled=25  duration=00:05"
        );
    }

    /// A profiling live table observed `seconds` after the first one.
    fn profiling_live_at(seconds: i64) -> LiveMetricsV2 {
        let mut event = live(profiling(), baseline_metrics());
        event.observed_at_ns = seconds * 1_000_000_000;
        event
    }

    #[test]
    fn armed_view_derives_the_delta_rate_from_the_previous_tick() {
        let (view, captured) = realtime_view(true);
        view.on_phase_progress(&realtime_progress(realtime_stats(900, 0, 30.0)));
        view.on_live_metrics(&profiling_live_at(0));
        view.on_phase_progress(&realtime_progress(realtime_stats(1080, 0, 35.0)));
        view.on_live_metrics(&profiling_live_at(30));
        let lines = captured.lock().unwrap();
        assert!(
            lines[1].starts_with("  rps=39.8 (avg 39.8)"),
            "the first tick falls back to the average: {}",
            lines[1]
        );
        // (1080 - 900) / (35.0 - 30.0) = 36.0
        assert!(
            lines[8].starts_with("  rps=36.0 (avg 39.8)"),
            "the second tick derives the delta: {}",
            lines[8]
        );
    }

    #[test]
    fn armed_view_keeps_rendering_through_a_stall() {
        // A stall with no new completion still prints every interval, with a
        // zero delta rate and an advancing scheduler duration, so the
        // operator sees the stall instead of silence.
        let (view, captured) = realtime_view(true);
        let mut stats = realtime_stats(900, 0, 30.0);
        stats.records_end_ns = None;
        stats.requests_sent = 912;
        stats.requests_completed = 900;
        let start_ns = stats.start_ns.unwrap();
        view.on_phase_progress(&realtime_progress(stats));
        let at = |seconds: i64| {
            let mut event = live(profiling(), baseline_metrics());
            event.observed_at_ns = start_ns + seconds * 1_000_000_000;
            event
        };
        view.on_live_metrics(&at(30));
        view.on_live_metrics(&at(60));
        view.on_live_metrics(&at(90));
        let lines = captured.lock().unwrap();
        let block = lines.len() / 3;
        assert_eq!(lines.len(), 3 * block, "three blocks: {lines:?}");
        assert!(
            lines[block + 1].starts_with("  rps=0.0 "),
            "{}",
            lines[block + 1]
        );
        assert!(
            lines[2 * block + 2].contains("in_flight=12")
                && lines[2 * block + 2].contains("duration=01:30"),
            "{}",
            lines[2 * block + 2]
        );
    }

    #[test]
    fn armed_view_suppresses_a_late_tail_burst_inside_one_interval() {
        // A completed phase forces one table per late record; the oracle
        // emits at most one block per interval tick.
        let (view, captured) = realtime_view(true);
        view.on_phase_progress(&realtime_progress(realtime_stats(900, 0, 30.0)));
        view.on_live_metrics(&profiling_live_at(0));
        let first = captured.lock().unwrap().len();
        for late in 1..=5 {
            view.on_phase_progress(&realtime_progress(realtime_stats(900 + late, 0, 30.0)));
            let mut event = profiling_live_at(0);
            event.observed_at_ns = late as i64 * 1_000_000;
            view.on_live_metrics(&event);
        }
        assert_eq!(captured.lock().unwrap().len(), first, "no burst");
        // The next cadence table still renders.
        view.on_live_metrics(&profiling_live_at(30));
        assert_eq!(captured.lock().unwrap().len(), 2 * first);
    }

    #[test]
    fn min_spacing_is_half_the_live_cadence() {
        assert_eq!(
            realtime_block_min_spacing_ns(std::time::Duration::from_secs(30)),
            15_000_000_000
        );
        assert_eq!(
            realtime_block_min_spacing_ns(std::time::Duration::from_millis(1)),
            500_000
        );
    }
}
