// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Streaming per-cell sweep table (mirrors Python AIPerf's sweep-table
//! renderer, pinned at b05ecc0b3d).
//!
//! On each completed sweep cell the logger appends one row, re-marks the
//! Pareto frontier over every accumulated row, and re-renders the FULL
//! accumulated table as one log block — the newest block is always
//! authoritative. The console receives the semantic table block: the shared
//! Rich logger alone owns its 2000-character truncation, source suffix and
//! wrapping, matching the oracle's handler/console boundary. This module must
//! not preformat a block that the logger would truncate and wrap again.
//! The sweep log file always
//! receives the full block, pinned at the pre-auto-name artifact root
//! (`./artifacts/logs/aiperf.log` by default, or the authored artifact
//! dir's `logs/aiperf.log` — the oracle binds the log file before the
//! auto-named subdir exists).
//! Container parameter values render with CPython `repr()` semantics
//! (single quotes, `True`/`False`/`None`, and `\xNN`/`\uNNNN`/`\UNNNNNNNN`
//! escapes for exactly the code points CPython's `str.isprintable()` rejects,
//! using the CPython 3.13 table vendored in `aiperf_core::cpython_compat`).
//!
//! Observer errors never fail the sweep: every fallible emission step logs a
//! warning and the driver loop continues. Unbalanced console markup in a
//! cell poisons the render (the oracle's `_render` raises `MarkupError`,
//! suppressed by the orchestrator's callback guard): the row stays
//! accumulated, the emission is skipped with a warning, and every later
//! callback keeps failing the same way.
//!
//! # Recorded deviations from the oracle
//!
//! - **Console stream**: the oracle's Rich console handler writes the block
//!   to stdout; the native logging stack writes console output to stderr.
//!   The TTY gate still reads stdout's status on both sides.
//! - **Sweep-log line prefix**: the oracle's file formatter renders
//!   `%(asctime)s - %(name)s - %(levelname)s - %(message)s`; the native
//!   sweep log uses the native tracing file-line shape
//!   (`timestamp  INFO aiperf::sweep::table: message`) for consistency
//!   with every other native log file. The block content itself is
//!   byte-identical; only the per-line prefix differs.
//! - **One-trial success-without-summary**: a cell whose single trial
//!   succeeds without a summary observation gets no `ProfileRunResult` in the
//!   native driver, so no row is emitted where the oracle emits an
//!   empty-stats row. This is a known edge case.
//! - **Console control-code sanitization**: the native tracing
//!   console sanitizes ESC, DEL, and the C1 range (U+0080–U+009F) in event
//!   text to printable escapes, while the oracle's Rich console strips only
//!   BEL/BS/VT/FF/CR and prints the rest raw. Reachable only through crafted
//!   string parameter values; the sweep-log file sink is unaffected.
//! - **Observer-warning file placement (known edge case)**: observer warnings
//!   flow through the native tracing stack. A render/write failure warning
//!   lands in the currently bound per-run log of the last completed cell,
//!   whereas the oracle writes its warning to the parent log file — which
//!   for a sweep is also the table-block file. A log-OPEN failure warning
//!   fires while the logger is being built, before any run has bound a
//!   per-run log file, so it reaches the console only. The console shows
//!   every warning on both sides.

use std::collections::BTreeMap;
use std::io::Write;

use crate::sweep::pareto::ParetoAxesSpec;
use aiperf_core::cpython_compat::repr::value_str;
use aiperf_core::model::report::aggregate_output::AggregateNumber;
use aiperf_core::model::report::aggregate_output::ConfidenceMetric;
use aiperf_core::model::report::aggregate_output::RunSummaryObservation;
use aiperf_core::model::report::aggregate_output::SummaryStat;
use aiperf_results::export::sweep_table::{
    SweepTableBox, SweepTableColumn, SweepTableJustify, render_sweep_table,
};
use serde_json::Value;

use crate::sweep::trials::{ProfileRunOutcome, ProfileRunResult};

/// The producer's target shared by enablement probes and per-run sink routing.
pub(crate) const LOG_TARGET: &str = module_path!();

#[cfg(test)]
pub(crate) fn emit_sink_filter_probe() {
    // Deliberately use the producer module's implicit target, not a synthetic
    // target string that could keep passing after the library is renamed.
    tracing::info!("filter-record-SWEEP-INFO");
    tracing::warn!("filter-record-SWEEP-WARNING");
}

/// Headline columns in oracle order (`HEADLINE_METRICS`).
const HEADLINE_METRICS: [(&str, SummaryStat); 4] = [
    ("output_token_throughput", SummaryStat::Avg),
    ("time_to_first_token", SummaryStat::P99),
    ("inter_token_latency", SummaryStat::P99),
    ("request_latency", SummaryStat::P95),
];

/// Oracle `CustomRichHandler.MAX_MESSAGE_LENGTH`: the console form of a log
/// message is cut at this many characters before wrapping.
#[cfg(test)]
const MAX_CONSOLE_MESSAGE_CHARS: usize = 2000;

/// Console wrap prefix budget (cells): the oracle `CustomRichHandler`'s
/// `prefix_len` — `HH:MM:SS.mmm` (12) + space + `levelname:<8` (8) + space =
/// 22. The native tracing console renders its own 19-cell prefix
/// (five-column level) before the message, but the wrap geometry and
/// continuation indentation use the oracle's 22 so the wrapped content and
/// every slice boundary match the oracle's console output exactly; only the
/// line prefix rendering differs, which is the native console format.
pub const CONSOLE_PREFIX_CELLS: usize = 22;

/// Gating port of `_should_emit_sweep_table`: the table is suppressed by the
/// explicit flag, by a non-TTY stdout (CI logs, pipes, redirects), or when
/// fewer than two variations exist to compare. `--ui none` does NOT suppress.
/// The oracle rejects the dashboard with a sweep; the native dashboard holds
/// the table (`SweepTableLogger::deferred`) and prints its final block
/// once the screen is released.
pub fn should_emit_sweep_table(
    no_sweep_table: bool,
    stdout_is_tty: bool,
    variation_count: usize,
) -> bool {
    !no_sweep_table && stdout_is_tty && variation_count > 1
}

/// Per-cell statistics in the exact shapes the oracle's
/// `_aggregate_group_to_stats` produces. The two shapes are load-bearing for
/// parity: the nested form answers `stats[metric][stat]` lookups, while the
/// flattened confidence form answers `stats["{metric}_{stat}"]["mean"]` — a
/// headline `(metric, stat)` lookup against the flattened shape always
/// misses, which is why multi-trial cells render empty metric columns in the
/// oracle.
enum CellStats {
    /// No usable metrics (empty group, or every trial failed).
    Empty,
    /// `len(group) == 1`: the single run's nested summary metrics.
    Single(RunSummaryObservation),
    /// `len(group) > 1`: flattened `metric_stat` confidence metrics.
    Confidence(BTreeMap<String, ConfidenceMetric>),
}

/// Aggregate one cell's trial results (oracle `_aggregate_group_to_stats`
/// routing): one trial reads its summary directly, several trials fold
/// through the canonical confidence aggregation, and any unusable input
/// yields the empty shape.
fn aggregate_cell_stats(cell_results: &[ProfileRunResult], confidence_level: f64) -> CellStats {
    match cell_results {
        [] => CellStats::Empty,
        [single] => match &single.outcome {
            ProfileRunOutcome::Succeeded(summary) if !summary.metrics.is_empty() => {
                CellStats::Single(summary.clone())
            }
            _ => CellStats::Empty,
        },
        many => match crate::sweep::trials::aggregate_confidence(many, confidence_level, 0.0) {
            Ok(aggregate) => CellStats::Confidence(aggregate.metrics),
            Err(_) => CellStats::Empty,
        },
    }
}

/// The oracle `_json_metric_to_stats` projection for one nested metric:
/// `avg` falls back to 0.0 and `min`/`max` fall back to `avg`; every other
/// stat is present only when computed.
fn single_stat_value(
    observation: &aiperf_core::model::report::aggregate_output::SummaryMetricObservation,
    stat: SummaryStat,
) -> Option<f64> {
    let avg = observation
        .stats
        .get(&SummaryStat::Avg)
        .copied()
        .unwrap_or(0.0);
    match stat {
        SummaryStat::Avg => Some(avg),
        SummaryStat::Min => Some(
            observation
                .stats
                .get(&SummaryStat::Min)
                .copied()
                .unwrap_or(avg),
        ),
        SummaryStat::Max => Some(
            observation
                .stats
                .get(&SummaryStat::Max)
                .copied()
                .unwrap_or(avg),
        ),
        SummaryStat::Std => Some(0.0),
        _ => observation.stats.get(&stat).copied(),
    }
}

/// The confidence projection's `mean` field as a finite float
/// (`_confidence_metric_to_stats`); unavailable or non-finite means miss.
fn confidence_mean(metric: &ConfidenceMetric) -> Option<f64> {
    match metric.mean {
        AggregateNumber::Finite(value) if value.is_finite() => Some(value),
        _ => None,
    }
}

/// Render `stats[metric][stat]` for display (oracle `_format_metric_value`):
/// empty for a missing key, `None`, or non-finite value; exactly two
/// decimals for any finite number.
fn format_metric_value(stats: &CellStats, metric: &str, stat: SummaryStat) -> String {
    let value = match stats {
        CellStats::Empty => None,
        CellStats::Single(summary) => summary
            .metrics
            .get(metric)
            .and_then(|observation| single_stat_value(observation, stat)),
        // The flattened confidence shape never answers a nested lookup.
        CellStats::Confidence(_) => None,
    };
    match value {
        Some(number) if number.is_finite() => format!("{number:.2}"),
        _ => String::new(),
    }
}

/// One run's headline values in [`HEADLINE_METRICS`] order (the dashboard's
/// per-run numbers).
pub(crate) fn run_headline_values(summary: &RunSummaryObservation) -> [Option<f64>; 4] {
    HEADLINE_METRICS.map(|(metric, stat)| {
        summary
            .metrics
            .get(metric)
            .and_then(|observation| single_stat_value(observation, stat))
            .filter(|value| value.is_finite())
    })
}

/// A completed cell's headline statistics for the dashboard: the one
/// succeeded run's value, or the confidence mean and |CV| across succeeded
/// trials. Unlike the oracle table (whose flattened confidence shape leaves
/// multi-trial cells blank), multi-trial cells show their mean.
pub(crate) fn cell_headline_stats(
    cell_results: &[ProfileRunResult],
    confidence_level: f64,
) -> [Option<(f64, Option<f64>)>; 4] {
    let succeeded: Vec<&RunSummaryObservation> = cell_results
        .iter()
        .filter_map(|result| match &result.outcome {
            ProfileRunOutcome::Succeeded(summary) => Some(summary),
            _ => None,
        })
        .collect();
    match succeeded.as_slice() {
        [] => [None; 4],
        [single] => run_headline_values(single).map(|value| value.map(|v| (v, None))),
        _ => {
            let Ok(aggregate) =
                crate::sweep::trials::aggregate_confidence(cell_results, confidence_level, 0.0)
            else {
                return [None; 4];
            };
            HEADLINE_METRICS.map(|(metric, stat)| {
                let confidence = aggregate
                    .metrics
                    .get(&format!("{metric}_{}", stat.as_str()))?;
                let mean = confidence_mean(confidence)?;
                let cv = match confidence.cv {
                    AggregateNumber::Finite(cv) if cv.is_finite() => Some(cv.abs()),
                    _ => None,
                };
                Some((mean, cv))
            })
        }
    }
}

/// Parse an oracle stat name (`p95`, `avg`, `min`, ...) to a [`SummaryStat`].
/// The parameter-as-axis sentinel `value` (and anything unrecognized) parses
/// to `None` and misses nested lookups, exactly like the oracle's missing
/// dictionary key.
fn summary_stat_by_name(name: &str) -> Option<SummaryStat> {
    Some(match name {
        "avg" => SummaryStat::Avg,
        "min" => SummaryStat::Min,
        "max" => SummaryStat::Max,
        "sum" => SummaryStat::Sum,
        "count" => SummaryStat::Count,
        "p1" => SummaryStat::P1,
        "p5" => SummaryStat::P5,
        "p10" => SummaryStat::P10,
        "p25" => SummaryStat::P25,
        "p50" => SummaryStat::P50,
        "p75" => SummaryStat::P75,
        "p90" => SummaryStat::P90,
        "p95" => SummaryStat::P95,
        "p99" => SummaryStat::P99,
        "std" => SummaryStat::Std,
        _ => return None,
    })
}

/// Pull one Pareto axis value (oracle `_extract_axis_value`): the nested
/// `stats[metric][stat]` form first, then the flat
/// `stats["{metric}_{stat}"]["mean"]` form, then the variation parameter
/// itself; `None` when no source yields a finite float.
fn extract_axis_value(
    stats: &CellStats,
    variation_values: &BTreeMap<String, Value>,
    metric: &str,
    stat: &str,
) -> Option<f64> {
    let finite = |value: f64| value.is_finite().then_some(value);
    // Source 1: nested stats[metric][stat].
    if let (CellStats::Single(summary), Some(stat_key)) = (stats, summary_stat_by_name(stat))
        && let Some(value) = summary
            .metrics
            .get(metric)
            .and_then(|observation| single_stat_value(observation, stat_key))
            .and_then(finite)
    {
        return Some(value);
    }
    // Source 2: flat stats["{metric}_{stat}"]["mean"].
    if let CellStats::Confidence(metrics) = stats
        && let Some(value) = metrics
            .get(&format!("{metric}_{stat}"))
            .and_then(confidence_mean)
    {
        return Some(value);
    }
    // Source 3: the variation parameter itself (parameter-as-axis).
    match variation_values.get(metric) {
        Some(Value::Number(number)) => number.as_f64().and_then(finite),
        Some(Value::String(text)) => text.parse::<f64>().ok().and_then(finite),
        _ => None,
    }
}

/// Box glyphs the sink can carry (oracle `_box_style`): `SIMPLE_HEAVY` on a
/// UTF-8 sink, `ASCII2` anywhere narrower. The sink encoding comes from
/// The shared console-encoding seam (`logging::console`), which
/// resolves the locale, `PYTHONIOENCODING`, `PYTHONUTF8`, and C-locale
/// coercion the way CPython resolves `sys.stdout.encoding`.
fn sink_box_style() -> SweepTableBox {
    if crate::logging::console::sink_reports_utf8() {
        SweepTableBox::SimpleHeavy
    } else {
        SweepTableBox::Ascii2
    }
}

/// Console width for the truncation wrap: `COLUMNS` first (matching
/// `shutil.get_terminal_size`), then the stdout winsize, then 80.
#[cfg(test)]
fn console_width() -> usize {
    if let Some(columns) = std::env::var_os("COLUMNS")
        && let Ok(width) = columns.to_string_lossy().parse::<usize>()
        && width > 0
    {
        return width;
    }
    #[cfg(target_os = "linux")]
    {
        use std::io::IsTerminal;
        if std::io::stdout().is_terminal() {
            #[repr(C)]
            struct Winsize {
                ws_row: libc::c_ushort,
                ws_col: libc::c_ushort,
                _ws_xpixel: libc::c_ushort,
                _ws_ypixel: libc::c_ushort,
            }
            let mut winsize = Winsize {
                ws_row: 0,
                ws_col: 0,
                _ws_xpixel: 0,
                _ws_ypixel: 0,
            };
            // SAFETY: TIOCGWINSZ reads the terminal size into `winsize`.
            if unsafe { libc::ioctl(libc::STDOUT_FILENO, 0x5413, &mut winsize) } == 0
                && winsize.ws_col > 0
            {
                return usize::from(winsize.ws_col);
            }
        }
    }
    80
}

/// The console form of one table block (oracle `CustomRichHandler.render` +
/// `Console.print`): truncate the message at 2000 characters, append the
/// source suffix, then character-wrap at the console width with indented
/// continuation lines. The caller's tracing layer supplies the 19-cell
/// `HH:MM:SS.mmm  INFO ` prefix on the first line; the wrap geometry
/// accounts for it.
///
/// The oracle's `console.print(renderable, soft_wrap=False)` re-collects the
/// handler's `Text` through `sep_text.join(...)`, which DROPS the handler's
/// `no_wrap = True` — so `Text.wrap` runs on every visual line with
/// `justify="default"`, `overflow="fold"` at the console width
/// (`options.max_width`): `divide_line(fold=True)` word-wraps each line and
/// `chop_cells` folds over-long words into full continuation lines (content
/// is NEVER discarded), then `rstrip_end` + `set_cell_size` fold-truncate
/// each piece. Character wrapping alone undercuts wide-glyph content (a
/// 40-char CJK slice spans 80 cells), so each emitted visual line gets the
/// same display-cell fold here ([`fold_line_to_width`]). The final
/// `split_and_crop_lines(..., pad=False)` in `Console.print` then has
/// nothing left to crop (every line is already within the width).
// Test-only geometry reference for the committed oracle vectors. Production
// emits semantic content; the shared Rich logger owns formatting exactly once.
#[cfg(test)]
fn console_form(rendered: &str, source_suffix: &str) -> String {
    let message: String = format!("\n{rendered}\n")
        .chars()
        .take(MAX_CONSOLE_MESSAGE_CHARS)
        .collect();
    let full_content = format!("{message} {source_suffix}");
    let width = console_width();
    let target_width = width.saturating_sub(2).max(40);
    let content_width = target_width.saturating_sub(CONSOLE_PREFIX_CELLS);
    let indent_continuations = width >= 90;
    let continuation_width = if indent_continuations {
        content_width
    } else {
        target_width
    };
    let characters: Vec<char> = full_content.chars().collect();
    let mut lines: Vec<String> = Vec::new();
    let mut offset = 0;
    let mut first = true;
    while offset < characters.len() {
        let line_width = if first {
            content_width
        } else {
            continuation_width
        };
        let end = (offset + line_width).min(characters.len());
        let mut line = String::new();
        if !first && indent_continuations {
            line.push_str(&" ".repeat(CONSOLE_PREFIX_CELLS));
        }
        line.extend(characters[offset..end].iter());
        // A wrapped slice can straddle the message's own newlines (the block
        // is bracketed by `\n`s); the oracle's print path folds every VISUAL
        // line at the console width, so fold each newline-separated piece on
        // its own.
        lines.extend(line.split('\n').flat_map(|piece| {
            aiperf_results::export::sweep_table::fold_line_to_width(piece, width)
        }));
        offset = end;
        first = false;
    }
    lines.join("\n")
}

/// Accumulating per-cell sweep table logger (oracle `SweepTableLogger`).
pub struct SweepTableLogger {
    param_names: Vec<String>,
    pareto_axes: Option<ParetoAxesSpec>,
    rows: Vec<SweepTableRow>,
    box_style: SweepTableBox,
    confidence_level: f64,
    log_file: Option<std::fs::File>,
    /// Hold the newest block until [`Self::flush_deferred`] (the dashboard
    /// owns the screen during the sweep).
    is_deferred: bool,
    deferred: Option<String>,
}

struct SweepTableRow {
    params: BTreeMap<String, Value>,
    x: Option<f64>,
    y: Option<f64>,
    trials: usize,
    stats: CellStats,
    pareto_optimal: bool,
}

impl SweepTableLogger {
    /// Build the logger for one sweep. `param_names` is the sorted union of
    /// FULL variation value keys across every variation (the only place
    /// per-cell parameter identity lives); `log_file` is the already-opened
    /// sweep log (`logs/aiperf.log` under the pinned pre-auto-name artifact
    /// root — the caller opens it through the pinned no-follow boundary;
    /// oracle `setup_rich_logging` binds the log file to the unresolved
    /// first config's artifact dir), `None` when the open failed (the
    /// console table is unaffected).
    pub(crate) fn new(
        param_names: Vec<String>,
        pareto_axes: Option<ParetoAxesSpec>,
        confidence_level: f64,
        log_file: Option<std::fs::File>,
    ) -> Self {
        Self {
            param_names,
            pareto_axes,
            rows: Vec::new(),
            box_style: sink_box_style(),
            confidence_level,
            log_file,
            is_deferred: false,
            deferred: None,
        }
    }

    /// Hold every console block until [`Self::flush_deferred`] (the screen
    /// belongs to the dashboard); the log file still gets each block as it
    /// happens.
    pub(crate) fn deferred(mut self) -> Self {
        self.is_deferred = true;
        self
    }

    /// Print the newest held block once (after the dashboard released the
    /// screen); the log file already has it.
    pub(crate) fn flush_deferred(&mut self) {
        if let Some(rendered) = self.deferred.take()
            && tracing::enabled!(target: LOG_TARGET, tracing::Level::INFO)
        {
            // A degraded dashboard restore leaves the console sink unproven
            // (a wedged renderer can still hold the shared stdout lock): skip
            // the console write — the block already reached the run log via
            // `emit_file` when its cell completed.
            if !crate::tui::terminal::restore_was_degraded() {
                self.emit_console(&rendered);
            }
        }
    }

    /// Cell-completion hook (oracle `SweepTableLogger.__call__`): append the
    /// row, re-mark the frontier, emit the fresh full block. Infallible by
    /// construction — a failing sink degrades to a warning so the observer
    /// can never break the sweep.
    pub fn on_cell(&mut self, params: BTreeMap<String, Value>, cell_results: &[ProfileRunResult]) {
        let stats = aggregate_cell_stats(cell_results, self.confidence_level);
        let (x, y) = match self.pareto_axes {
            Some(axes) => (
                extract_axis_value(&stats, &params, axes.x_metric, axes.x_stat),
                extract_axis_value(&stats, &params, axes.y_metric, axes.y_stat),
            ),
            None => (None, None),
        };
        self.rows.push(SweepTableRow {
            params,
            x,
            y,
            trials: cell_results.len(),
            stats,
            pareto_optimal: false,
        });
        if self.pareto_axes.is_some() {
            self.recompute_pareto_marks();
        }
        match self.render() {
            Ok(rendered) if self.is_deferred => {
                if tracing::enabled!(target: LOG_TARGET, tracing::Level::INFO) {
                    self.emit_file(&rendered);
                }
                self.deferred = Some(rendered);
            }
            Ok(rendered) => self.emit(&rendered),
            // Oracle parity for unbalanced markup: `_render` raises
            // `MarkupError`, the orchestrator's callback guard logs
            // `logger.warning("cell_callback raised; suppressing")` and the
            // row stays accumulated — so a poisoned cell silences the table
            // from then on, exactly like the oracle. (The oracle's Python
            // traceback is a documented bound; the error payload carries the
            // native diagnosis.)
            Err(error) => {
                tracing::warn!(%error, "cell_callback raised; suppressing");
            }
        }
    }

    /// Stamp `pareto_optimal` on every accumulated row (oracle
    /// `_recompute_pareto_marks`): a row is on the frontier iff no other row
    /// dominates it on both axes with at least one strict advantage; rows
    /// with a missing axis never participate.
    fn recompute_pareto_marks(&mut self) {
        let Some(axes) = self.pareto_axes else {
            return;
        };
        let x_min = axes.x_minimize;
        let y_min = !axes.y_maximize;
        let better_or_equal =
            |a: f64, b: f64, minimize: bool| if minimize { a <= b } else { a >= b };
        let strictly_better = |a: f64, b: f64, minimize: bool| if minimize { a < b } else { a > b };
        for index in 0..self.rows.len() {
            let (Some(x_i), Some(y_i)) = (self.rows[index].x, self.rows[index].y) else {
                self.rows[index].pareto_optimal = false;
                continue;
            };
            let dominated = self.rows.iter().enumerate().any(|(other, row)| {
                if other == index {
                    return false;
                }
                let (Some(x_j), Some(y_j)) = (row.x, row.y) else {
                    return false;
                };
                better_or_equal(x_j, x_i, x_min)
                    && better_or_equal(y_j, y_i, y_min)
                    && (strictly_better(x_j, x_i, x_min) || strictly_better(y_j, y_i, y_min))
            });
            self.rows[index].pareto_optimal = !dominated;
        }
    }

    /// Render the fresh full accumulated block for this callback (oracle
    /// `_render`); the newest block is always authoritative.
    fn render(&self) -> Result<String, aiperf_results::export::sweep_table::SweepTableMarkupError> {
        let mut columns: Vec<SweepTableColumn> = self
            .param_names
            .iter()
            .map(|name| SweepTableColumn {
                header: name.clone(),
                justify: SweepTableJustify::Right,
            })
            .collect();
        for (metric, _) in HEADLINE_METRICS {
            columns.push(SweepTableColumn {
                header: metric.to_owned(),
                justify: SweepTableJustify::Right,
            });
        }
        columns.push(SweepTableColumn {
            header: "trials".to_owned(),
            justify: SweepTableJustify::Right,
        });
        if self.pareto_axes.is_some() {
            columns.push(SweepTableColumn {
                header: "pareto".to_owned(),
                justify: SweepTableJustify::Center,
            });
        }
        let rows: Vec<Vec<String>> = self
            .rows
            .iter()
            .map(|row| {
                let mut cells: Vec<String> = self
                    .param_names
                    .iter()
                    .map(|name| row.params.get(name).map(value_str).unwrap_or_default())
                    .collect();
                for (metric, stat) in HEADLINE_METRICS {
                    cells.push(format_metric_value(&row.stats, metric, stat));
                }
                cells.push(row.trials.to_string());
                if self.pareto_axes.is_some() {
                    cells.push(if row.pareto_optimal { "*" } else { "" }.to_owned());
                }
                cells
            })
            .collect();
        render_sweep_table(&columns, &rows, self.box_style)
    }

    /// Emit one block to both sinks (oracle `self._logger.info(f"\n{rendered}\n")`
    /// under the console/file handler split). The oracle's record flows
    /// through the level filter before reaching either handler, so the file
    /// write is gated on the same INFO check as the console event.
    fn emit(&mut self, rendered: &str) {
        if !tracing::enabled!(target: LOG_TARGET, tracing::Level::INFO) {
            return;
        }
        self.emit_console(rendered);
        self.emit_file(rendered);
    }

    fn emit_console(&self, rendered: &str) {
        // The shared Rich logger owns truncation, wrapping, and the source
        // suffix. Feeding it a preformatted block would apply those twice.
        tracing::info!(target: LOG_TARGET, "\n{rendered}\n");
    }

    fn emit_file(&mut self, rendered: &str) {
        if let Some(file) = self.log_file.as_mut() {
            let timestamp = chrono::Local::now().format("%Y-%m-%d %H:%M:%S%.3f");
            if let Err(error) = writeln!(file, "{timestamp}  INFO {LOG_TARGET}: \n{rendered}\n") {
                tracing::warn!(
                    %error,
                    "sweep table log write failed; console output is unaffected"
                );
            }
        }
    }
}

/// Thin access to the real console and dedicated-file emitter.
#[cfg(feature = "test-util")]
pub mod integration_support;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sweep::pareto::resolve_pareto_axes;
    use aiperf_core::model::report::aggregate_output::SummaryMetricObservation;
    use std::path::PathBuf;

    fn summary(metrics: &[(&str, &[(SummaryStat, f64)])]) -> RunSummaryObservation {
        RunSummaryObservation {
            metrics: metrics
                .iter()
                .map(|(name, stats)| {
                    (
                        (*name).to_owned(),
                        SummaryMetricObservation {
                            unit: "ms".to_owned(),
                            stats: stats.iter().copied().collect(),
                        },
                    )
                })
                .collect(),
            submission: None,
            dataset_provenance: None,
        }
    }

    fn trial(zero_based_index: u32, outcome: ProfileRunOutcome) -> ProfileRunResult {
        ProfileRunResult {
            zero_based_index,
            label: format!("run_{:04}", zero_based_index + 1),
            artifact_dir: PathBuf::new(),
            outcome,
            submission: None,
        }
    }

    #[test]
    fn single_trial_renders_headline_values() {
        let stats = aggregate_cell_stats(
            &[trial(
                0,
                ProfileRunOutcome::Succeeded(summary(&[
                    ("output_token_throughput", &[(SummaryStat::Avg, 1402.0)]),
                    ("time_to_first_token", &[(SummaryStat::P99, 45.1)]),
                    ("inter_token_latency", &[(SummaryStat::P99, 12.3)]),
                    ("request_latency", &[(SummaryStat::P95, 88.5)]),
                ])),
            )],
            0.95,
        );
        assert_eq!(
            format_metric_value(&stats, "output_token_throughput", SummaryStat::Avg),
            "1402.00"
        );
        assert_eq!(
            format_metric_value(&stats, "time_to_first_token", SummaryStat::P99),
            "45.10"
        );
        assert_eq!(
            format_metric_value(&stats, "missing_metric", SummaryStat::Avg),
            ""
        );
    }

    #[test]
    fn single_trial_missing_avg_falls_back_to_zero_point_zero_zero() {
        // Oracle `_json_metric_to_stats`: avg renders 0.0 when absent, so a
        // present metric with a missing avg shows "0.00", not "".
        let stats = aggregate_cell_stats(
            &[trial(
                0,
                ProfileRunOutcome::Succeeded(summary(&[(
                    "output_token_throughput",
                    &[(SummaryStat::P99, 45.1)],
                )])),
            )],
            0.95,
        );
        assert_eq!(
            format_metric_value(&stats, "output_token_throughput", SummaryStat::Avg),
            "0.00"
        );
        assert_eq!(
            format_metric_value(&stats, "output_token_throughput", SummaryStat::P95),
            ""
        );
    }

    #[test]
    fn failed_single_trial_renders_empty_stats() {
        let stats =
            aggregate_cell_stats(&[trial(0, ProfileRunOutcome::Failed { error: None })], 0.95);
        assert!(matches!(stats, CellStats::Empty));
        assert_eq!(
            format_metric_value(&stats, "output_token_throughput", SummaryStat::Avg),
            ""
        );
    }

    #[test]
    fn multi_trial_headline_columns_render_empty_by_flattened_keying() {
        // Oracle parity quirk: confidence metrics are keyed `metric_stat`,
        // so the nested headline lookups all miss — multi-trial cells show
        // empty metric columns (trials still counts every trial).
        let succeeded = |index| {
            trial(
                index,
                ProfileRunOutcome::Succeeded(summary(&[
                    (
                        "output_token_throughput",
                        &[(SummaryStat::Avg, 100.0 + index as f64)],
                    ),
                    ("time_to_first_token", &[(SummaryStat::P99, 40.0)]),
                ])),
            )
        };
        let results = vec![succeeded(0), succeeded(1), succeeded(2)];
        let stats = aggregate_cell_stats(&results, 0.95);
        assert!(matches!(stats, CellStats::Confidence(_)));
        for (metric, stat) in HEADLINE_METRICS {
            assert_eq!(
                format_metric_value(&stats, metric, stat),
                "",
                "{metric} must render empty on the multi-trial shape"
            );
        }
    }

    #[test]
    fn multi_trial_pareto_axes_read_flat_mean() {
        let succeeded = |index, throughput| {
            trial(
                index,
                ProfileRunOutcome::Succeeded(summary(&[
                    ("output_token_throughput", &[(SummaryStat::Avg, throughput)]),
                    ("request_latency", &[(SummaryStat::P95, 50.0)]),
                ])),
            )
        };
        let results = vec![succeeded(0, 100.0), succeeded(1, 200.0)];
        let stats = aggregate_cell_stats(&results, 0.95);
        let x = extract_axis_value(&stats, &BTreeMap::new(), "request_latency", "p95");
        let y = extract_axis_value(&stats, &BTreeMap::new(), "output_token_throughput", "avg");
        assert_eq!(x, Some(50.0));
        assert_eq!(y, Some(150.0));
    }

    #[test]
    fn parameter_as_axis_reads_variation_values() {
        let stats = CellStats::Empty;
        let mut values = BTreeMap::new();
        values.insert("concurrency".to_owned(), Value::from(32));
        assert_eq!(
            extract_axis_value(&stats, &values, "concurrency", "value"),
            Some(32.0)
        );
    }

    #[test]
    fn pareto_recompute_marks_frontier_ties_and_none_axes() {
        let mut logger = SweepTableLogger {
            param_names: vec!["concurrency".to_owned()],
            pareto_axes: resolve_pareto_axes(Some("concurrency-ramp")),
            rows: Vec::new(),
            box_style: SweepTableBox::Ascii2,
            confidence_level: 0.95,
            log_file: None,
            is_deferred: false,
            deferred: None,
        };
        let push = |logger: &mut SweepTableLogger, x, y| {
            logger.rows.push(SweepTableRow {
                params: BTreeMap::new(),
                x,
                y,
                trials: 1,
                stats: CellStats::Empty,
                pareto_optimal: false,
            });
            logger.recompute_pareto_marks();
        };
        // (10, 100) and (10, 100): identical points — ties both stay optimal.
        push(&mut logger, Some(10.0), Some(100.0));
        push(&mut logger, Some(10.0), Some(100.0));
        // (20, 50): dominated by the first two on both axes.
        push(&mut logger, Some(20.0), Some(50.0));
        // (5, 80): better x, worse y — non-dominated.
        push(&mut logger, Some(5.0), Some(80.0));
        // None axes: excluded from the frontier entirely.
        push(&mut logger, None, Some(500.0));
        let marks: Vec<bool> = logger.rows.iter().map(|row| row.pareto_optimal).collect();
        assert_eq!(marks, [true, true, false, true, false]);
        // A new dominator flips earlier marks on the NEXT callback: (4, 120)
        // dominates every finite point so far, and joins the frontier itself.
        push(&mut logger, Some(4.0), Some(120.0));
        let marks: Vec<bool> = logger.rows.iter().map(|row| row.pareto_optimal).collect();
        assert_eq!(marks, [false, false, false, false, false, true]);
    }

    #[test]
    fn python_scalar_strings_match_cpython() {
        assert_eq!(value_str(&Value::Null), "None");
        assert_eq!(value_str(&Value::Bool(true)), "True");
        assert_eq!(value_str(&Value::Bool(false)), "False");
        assert_eq!(value_str(&Value::from(30)), "30");
        assert_eq!(value_str(&Value::from(30.0)), "30.0");
        assert_eq!(value_str(&Value::from(1.5)), "1.5");
        assert_eq!(value_str(&Value::from(0.001)), "0.001");
        assert_eq!(value_str(&Value::from(1e-5)), "1e-05");
        assert_eq!(value_str(&Value::from(1e20)), "1e+20");
        assert_eq!(value_str(&Value::from(1.5e20)), "1.5e+20");
        assert_eq!(value_str(&Value::from(1402.0)), "1402.0");
        assert_eq!(value_str(&Value::from(0.1)), "0.1");
        assert_eq!(value_str(&Value::from(-0.0)), "-0.0");
        assert_eq!(value_str(&Value::String("fast".into())), "fast");
    }

    #[test]
    fn console_form_truncates_and_wraps_with_suffix() {
        // The wrap geometry reads COLUMNS: serialize against sibling tests
        // that set it, and pin a deterministic width for the assertions.
        let _guard = crate::test_env::COLUMNS_ENV_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _restore = crate::test_env::ColumnsRestore::set(80);
        let block = "x".repeat(5000);
        let console = console_form(&block, "(sweep_table.rs:1)");
        // Truncated message (2000 chars) + suffix, wrapped; never the full block.
        assert!(console.chars().count() < 2600, "console form must truncate");
        // The wrap can split the suffix token across lines; rejoin first.
        let rejoined: String = console.chars().filter(|c| *c != '\n').collect();
        assert!(rejoined.contains("(sweep_table.rs:1)"));
        assert!(!console.contains(&"x".repeat(2001)));
        // A short block passes through with only the message framing added.
        let short = console_form("a | b", "(sweep_table.rs:1)");
        assert!(short.contains("\na | b\n (sweep_table.rs:1)"));
    }

    #[test]
    fn no_pareto_axes_cells_still_log() {
        // Cells without Pareto axes still reach the logger and render rows.
        let mut logger = SweepTableLogger {
            param_names: vec!["concurrency".to_owned()],
            pareto_axes: None,
            rows: Vec::new(),
            box_style: SweepTableBox::Ascii2,
            confidence_level: 0.95,
            log_file: None,
            is_deferred: false,
            deferred: None,
        };
        logger.rows.push(SweepTableRow {
            params: BTreeMap::from([("concurrency".to_owned(), Value::from(10))]),
            x: None,
            y: None,
            trials: 1,
            stats: CellStats::Empty,
            pareto_optimal: false,
        });
        let rendered = logger.render().expect("render without markup poison");
        assert!(rendered.contains("concurrency"));
        assert!(rendered.contains("10"));
        assert!(!rendered.contains("pareto"));
    }

    #[test]
    fn container_params_render_python_repr() {
        // Scenario overrides can land containers in variation values; the
        // oracle renders them with Python repr semantics (single-quoted
        // strings, True/False/None, recursive containers).
        assert_eq!(
            value_str(&serde_json::json!({"mode": true, "name": "fast"})),
            "{'mode': True, 'name': 'fast'}"
        );
        assert_eq!(
            value_str(&serde_json::json!([1, "two", null, 2.5])),
            "[1, 'two', None, 2.5]"
        );
        assert_eq!(
            value_str(&serde_json::json!({"nested": {"a": [1, 2]}})),
            "{'nested': {'a': [1, 2]}}"
        );
        assert_eq!(value_str(&serde_json::json!([])), "[]");
        assert_eq!(value_str(&serde_json::json!({})), "{}");
        // Python repr quoting: single quotes preferred, double only when the
        // text contains a single quote and no double quote.
        assert_eq!(value_str(&serde_json::json!(["it's"])), "[\"it's\"]");
        assert_eq!(
            value_str(&serde_json::json!(["has 'both' and \"quotes\""])),
            "['has \\'both\\' and \"quotes\"']"
        );
        assert_eq!(
            value_str(&serde_json::json!(["line\nbreak"])),
            "['line\\nbreak']"
        );
    }

    #[test]
    fn unbalanced_markup_poisons_emission_but_keeps_the_row() {
        // Oracle `_render` raises MarkupError, the callback guard suppresses:
        // the row stays accumulated, no block is emitted, and every later
        // callback keeps failing the same way.
        let mut logger = SweepTableLogger {
            param_names: vec!["mode".to_owned()],
            pareto_axes: None,
            rows: Vec::new(),
            box_style: SweepTableBox::Ascii2,
            confidence_level: 0.95,
            log_file: None,
            is_deferred: false,
            deferred: None,
        };
        logger.on_cell(
            BTreeMap::from([("mode".to_owned(), Value::String("[/red]".to_owned()))]),
            &[trial(0, ProfileRunOutcome::Failed { error: None })],
        );
        assert_eq!(logger.rows.len(), 1, "the poisoned row stays accumulated");
        logger.on_cell(
            BTreeMap::from([("mode".to_owned(), Value::String("fast".to_owned()))]),
            &[trial(1, ProfileRunOutcome::Failed { error: None })],
        );
        assert!(
            logger.render().is_err(),
            "later callbacks keep failing while the poisoned row stays"
        );
    }

    #[test]
    fn gating_matches_oracle_truth_table() {
        assert!(should_emit_sweep_table(false, true, 2));
        assert!(!should_emit_sweep_table(true, true, 2));
        assert!(!should_emit_sweep_table(false, false, 2));
        assert!(!should_emit_sweep_table(false, true, 1));
        assert!(!should_emit_sweep_table(false, true, 0));
    }

    /// Rebuild a full-width block from per-line `(content, pad)` pairs.
    fn padded_block(lines: &[(&str, usize)]) -> String {
        lines
            .iter()
            .map(|(content, pad)| format!("{content}{}", " ".repeat(*pad)))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// CPython `str()`/`repr()` for
    /// container parameter values escapes every non-printable code point
    /// (NBSP, ZWJ, soft hyphen, ideographic space, PUA) per the vendored
    /// CPython 3.13 `str.isprintable()` complement; printable non-ASCII
    /// passes through raw. Every expectation string below is CPython
    /// 3.13.12's actual `str()` output for the value.
    #[test]
    fn container_repr_escapes_match_cpython() {
        assert_eq!(
            value_str(&serde_json::json!(["a\u{a0}b", 1, true])),
            "['a\\xa0b', 1, True]"
        );
        assert_eq!(
            value_str(&serde_json::json!({"k": "x\u{200d}"})),
            "{'k': 'x\\u200d'}"
        );
        assert_eq!(
            value_str(&serde_json::json!(["café", "猫"])),
            "['café', '猫']"
        );
        assert_eq!(
            value_str(&serde_json::json!(["\u{ad}", "\u{3000}", "\u{e000}", "😀"])),
            "['\\xad', '\\u3000', '\\ue000', '😀']"
        );
        assert_eq!(
            value_str(&serde_json::json!({"a": [1, 2.5, null], "b": {"c": false}})),
            "{'a': [1, 2.5, None], 'b': {'c': False}}"
        );
        assert_eq!(
            value_str(&serde_json::json!(["mix'ed", "double\"q", "both'\"q"])),
            "[\"mix'ed\", 'double\"q', 'both\\'\"q']"
        );
        // Non-BMP non-printable: an unassigned plane-1 code point takes the
        // \UNNNNNNNN form; a printable plane-1 glyph passes through.
        assert_eq!(
            value_str(&serde_json::json!(["\u{10FFF0}"])),
            "['\\U0010fff0']"
        );
        assert_eq!(value_str(&serde_json::json!(["🂡"])), "['🂡']");
    }

    /// The console form folds every visual line at the
    /// console width in DISPLAY CELLS (`Text.wrap` with `overflow="fold"` in
    /// the oracle's `Console.print` path) — for this block the fold and a
    /// plain crop coincide, so the wide-glyph lines match the oracle's
    /// handler output exactly. The oracle lines come from
    /// `CustomRichHandler.render` on the same block at width 80; line 0 is
    /// the oracle's timestamp prefix line, which the native tracing prefix
    /// replaces (recorded deviation).
    #[test]
    fn console_form_crops_wide_glyph_lines_at_console_width() {
        let _guard = crate::test_env::COLUMNS_ENV_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _restore = crate::test_env::ColumnsRestore::set(80);
        let block = padded_block(&[
            ("", 152),
            (
                "                  并发参数名称   concurrency   output_token_throughput   time_to_first_token   inter_token_latency   request_latency   trials   pareto",
                2,
            ),
            (
                " ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
                1,
            ),
            (
                "  猫狗猫狗猫狗猫狗猫狗猫狗猫狗            10                   1402.00                 45.10                 12.30             88.50        3",
                11,
            ),
            (
                "                            20            20                   2700.50                 47.00                 12.10             90.20        3",
                11,
            ),
            ("", 152),
        ]);
        let console = console_form(&block, "(sweep_table.rs:617)");
        let console_lines: Vec<&str> = console.split('\n').collect();
        // Oracle console lines (r2_f_console_cjk.txt); the native output's
        // leading empty line (the message's framing `\n`) lines up with the
        // oracle's timestamp-prefix line, so content comparison starts at 1.
        let oracle_lines: Vec<String> = vec![
            "00:00:00.000 ".to_owned(),
            format!("{}{}", "", " ".repeat(55)),
            format!("{}{}", "", " ".repeat(78)),
            format!("{}{}", "", " ".repeat(19)),
            "                  并发参数名称   concurrency   output_token_thro".to_owned(),
            "ughput   time_to_first_token   inter_token_latency   request_latency   trials "
                .to_owned(),
            format!("{}{}", "  pareto", " ".repeat(2)),
            " ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━".to_owned(),
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
                .to_owned(),
            "━━━━━━ ".to_owned(),
            format!(
                "{}{}",
                "  猫狗猫狗猫狗猫狗猫狗猫狗猫狗            10                   1402.00",
                " ".repeat(10)
            ),
            format!(
                "{}{}",
                "   45.10                 12.30             88.50        3",
                " ".repeat(11)
            ),
            format!("{}{}", "", " ".repeat(9)),
            format!(
                "{}{}",
                "                   20            20                   2700.50",
                " ".repeat(17)
            ),
            format!(
                "{}{}",
                "47.00                 12.10             90.20        3",
                " ".repeat(11)
            ),
            format!("{}{}", "", " ".repeat(12)),
            format!("{}{}", "", " ".repeat(78)),
            format!("{}{}", "", " ".repeat(62)),
            // The suffix text is the native `(sweep_table.rs:617)` — same
            // length as the oracle's suffix, so the wrap
            // boundaries land identically; only these two letters differ.
            " (sweep_table.r".to_owned(),
            "s:617)".to_owned(),
        ];
        let native_lines: Vec<String> = console_lines
            .iter()
            .map(|line| (*line).to_owned())
            .collect();
        assert_eq!(
            native_lines.len(),
            oracle_lines.len(),
            "visual line count must match the oracle\nnative:\n{console}"
        );
        for (index, (native, oracle)) in native_lines.iter().zip(&oracle_lines).enumerate() {
            if index == 0 {
                continue; // oracle timestamp-prefix line (recorded deviation)
            }
            assert_eq!(native, oracle, "console line {index} diverges");
        }
    }

    /// Round-3 battery (graham delta): an over-long unbroken WORD is folded
    /// by `chop_cells` into full continuation lines — no content is ever
    /// discarded. The oracle lines come from the REAL `CustomRichHandler`
    /// (extracted verbatim from the oracle's Rich handler) at width
    /// 80: a 100-glyph CJK run folds into 80-cell continuations (39 + 14 +
    /// 40 + 7 glyphs — every glyph survives).
    #[test]
    fn console_form_folds_overlong_words_without_losing_content() {
        let _guard = crate::test_env::COLUMNS_ENV_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _restore = crate::test_env::ColumnsRestore::set(80);
        let block = format!("  {}   1.00", "猫".repeat(100));
        let console = console_form(&block, "(sweep_table.rs:617)");
        let native_lines: Vec<&str> = console.split('\n').collect();
        // REAL-handler oracle lines (r3-b); line 0 is the oracle's
        // timestamp-prefix line (recorded deviation), and the suffix text is
        // the native `.rs` spelling.
        let oracle_lines: Vec<String> = vec![
            "02:55:46.000 INFO     ".to_owned(),
            "  猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫"
                .to_owned(),
            "猫猫猫猫猫猫猫猫猫猫猫猫猫猫".to_owned(),
            "猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫猫"
                .to_owned(),
            "猫猫猫猫猫猫猫   1.00".to_owned(),
            " (sweep_table.rs:617)".to_owned(),
        ];
        assert_eq!(
            native_lines.len(),
            oracle_lines.len(),
            "visual line count must match the oracle\nnative:\n{console}"
        );
        for (index, (native, oracle)) in native_lines.iter().zip(&oracle_lines).enumerate() {
            if index == 0 {
                continue;
            }
            assert_eq!(native, oracle, "console line {index} diverges");
        }
        // Nothing is lost: every glyph of the block survives across the fold.
        let rejoined: String = native_lines.concat();
        assert_eq!(rejoined.matches('猫').count(), 100);
    }

    /// Round-3 battery: the handler's mid-token character cut survives the
    /// 80-cell print fold — the `time_to_first` / `_token` split lands on
    /// the same visual lines as the real handler, with no fragment dropped.
    #[test]
    fn console_form_fold_preserves_handler_mid_token_cut() {
        let _guard = crate::test_env::COLUMNS_ENV_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _restore = crate::test_env::ColumnsRestore::set(80);
        let block = "  concurrency   output_token_throughput   time_to_first_token   inter_token_latency   request_latency   trials";
        let console = console_form(block, "(sweep_table.rs:617)");
        let native_lines: Vec<&str> = console.split('\n').collect();
        let oracle_lines: Vec<String> = vec![
            "02:55:46.000 INFO     ".to_owned(),
            "  concurrency   output_token_throughput   time_to_first".to_owned(),
            "_token   inter_token_latency   request_latency   trials".to_owned(),
            " (sweep_table.rs:617)".to_owned(),
        ];
        assert_eq!(
            native_lines.len(),
            oracle_lines.len(),
            "visual line count must match the oracle\nnative:\n{console}"
        );
        for (index, (native, oracle)) in native_lines.iter().zip(&oracle_lines).enumerate() {
            if index == 0 {
                continue;
            }
            assert_eq!(native, oracle, "console line {index} diverges");
        }
        assert!(console.contains("output_token_throughput"));
    }
}
