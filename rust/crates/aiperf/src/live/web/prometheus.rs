// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Prometheus text exposition of the live run metrics.
//!
//! This mirrors Python AIPerf's
//! `prometheus_formatter.py::format_as_prometheus`, served
//! at `GET /metrics` by the run's API listener. The exposition is a wire
//! contract for Prometheus and compatible scrapers, so this module reproduces the
//! oracle's bytes rather than an equivalent-looking rendering:
//!
//! - **Naming.** `aiperf_{tag}_{unit}` for a summary, `aiperf_{tag}_{stat}_{unit}`
//!   for a gauge, `aiperf_info` for the metadata gauge. The tag is lowercased
//!   and every character outside `[a-zA-Z0-9_]` becomes `_`; a leading digit is
//!   prefixed with `_`. The unit suffix applies the oracle's replacement table
//!   (`%` → `percent`, `/` → `_per_`, `tokens_per_sec` → `tps`, `__` → `_`) and
//!   then the same name sanitization.
//! - **Summary.** Emitted when any percentile is present: one
//!   `{quantile="…"}` line per present percentile in ascending order, then
//!   `_sum` and `_count` companions when those statistics are present.
//! - **Gauges.** `avg`, `min`, `max`, `std`, `current` in that order, each with
//!   its own `HELP`/`TYPE` block. When no percentile is present, `count` and
//!   `sum` are emitted as gauges instead of summary companions.
//! - **Info.** `aiperf_info` carries the run's identifying labels plus the
//!   `version` label, and is emitted first. The same identifying labels (all
//!   but `config`/`version`) are attached to every metric.
//! - **Values.** Python's `float.__repr__` spelling, including the `.0` on
//!   integral floats and CPython's fixed/exponential cut-over, plus the
//!   `NaN`/`+Inf`/`-Inf` spellings.
//! - **Escaping.** Label values escape `\`, `"` and newline; `HELP` text
//!   escapes `\` and newline.
//!
//! Ordering: the oracle emits the info block, then each metric's summary and
//! gauges in the order the accumulator summarized them. The live projection
//! keys rows by tag, so this renderer emits rows in ascending tag order — a
//! deterministic order the exposition format does not attach meaning to.

use aiperf_core::protocol::runner_v2::MetricSum;
use aiperf_results::live_view::view::MetricRow;

/// Percentile field → Prometheus quantile label, in emission order.
const QUANTILE_STATS: [(&str, &str); 9] = [
    ("p1", "0.01"),
    ("p5", "0.05"),
    ("p10", "0.1"),
    ("p25", "0.25"),
    ("p50", "0.5"),
    ("p75", "0.75"),
    ("p90", "0.9"),
    ("p95", "0.95"),
    ("p99", "0.99"),
];

/// Non-quantile statistics exposed as individual gauges, in emission order.
const GAUGE_STATS: [(&str, &str); 5] = [
    ("avg", "average"),
    ("min", "minimum"),
    ("max", "maximum"),
    ("std", "standard deviation"),
    ("current", "current value"),
];

/// Unit display-name replacements, applied in this order before sanitization.
const UNIT_REPLACE_MAP: [(&str, &str); 4] = [
    ("%", "percent"),
    ("/", "_per_"),
    ("tokens_per_sec", "tps"),
    ("__", "_"),
];

/// The `version` label value: the oracle's `aiperf.__version__`.
const VERSION: &str = aiperf_core::version::VERSION;

/// One ordered label set.
pub type InfoLabels = Vec<(String, String)>;

/// Builds the ordered `aiperf_info` labels for `run`.
///
/// This is the oracle's `build_info_labels`: the benchmark id when the run has
/// one, then the sorted comma-joined model names, the endpoint dialect, the
/// streaming flag, and the head profiling phase's concurrency and (for a
/// rate-controlled phase) request rate. A label is omitted when its source
/// value is absent, so `aiperf_info` never claims a setting the run does not
/// have.
#[must_use]
pub(crate) fn info_labels(run: &aiperf_core::config::model::BenchmarkRun) -> InfoLabels {
    use aiperf_core::config::model::phase::{PhaseKind, PhaseRole, infer_phase_role};

    let cfg = &run.cfg;
    let mut labels: InfoLabels = Vec::new();

    if !run.benchmark_id.is_empty() {
        labels.push(("benchmark_id".to_owned(), run.benchmark_id.clone()));
    }

    let mut model_names: Vec<&str> = cfg
        .models
        .as_ref()
        .map(|models| models.items.iter().map(|item| item.name.as_str()).collect())
        .unwrap_or_default();
    model_names.sort_unstable();
    labels.push(("model".to_owned(), model_names.join(",")));

    if let Some(endpoint) = cfg.endpoint.as_ref() {
        labels.push(("endpoint_type".to_owned(), endpoint.endpoint_type.0.clone()));
        labels.push((
            "streaming".to_owned(),
            if endpoint.streaming { "true" } else { "false" }.to_owned(),
        ));
    }

    let head_phase = cfg
        .phases
        .as_deref()
        .unwrap_or_default()
        .iter()
        .find(|phase| {
            infer_phase_role(&phase.common.name, phase.common.kind) == Some(PhaseRole::Profiling)
        });
    if let Some(phase) = head_phase {
        let concurrency = match &phase.kind {
            PhaseKind::Concurrency { concurrency } => Some(*concurrency),
            PhaseKind::Poisson { concurrency, .. }
            | PhaseKind::NeymanScott { concurrency, .. }
            | PhaseKind::BartlettLewis { concurrency, .. }
            | PhaseKind::Cox { concurrency, .. }
            | PhaseKind::Gamma { concurrency, .. }
            | PhaseKind::Constant { concurrency, .. }
            | PhaseKind::UserCentric { concurrency, .. }
            | PhaseKind::FixedSchedule { concurrency, .. } => *concurrency,
            // The oracle's `SourcePaced` equivalent has no concurrency field.
            PhaseKind::SourcePaced { .. } => None,
        };
        if let Some(concurrency) = concurrency {
            labels.push(("concurrency".to_owned(), concurrency.to_string()));
        }
        let rate = match &phase.kind {
            PhaseKind::Poisson { rate, .. }
            | PhaseKind::NeymanScott { rate, .. }
            | PhaseKind::BartlettLewis { rate, .. }
            | PhaseKind::Cox { rate, .. }
            | PhaseKind::Gamma { rate, .. }
            | PhaseKind::Constant { rate, .. }
            | PhaseKind::UserCentric { rate, .. } => Some(*rate),
            _ => None,
        };
        if let Some(rate) = rate {
            labels.push(("request_rate".to_owned(), format_float(rate)));
        }
    }

    labels
}

/// Rows the exposition serves.
///
/// The oracle publishes the *display* metric set: `filter_display_metrics`
/// drops anything flagged `INTERNAL`, `EXPERIMENTAL` or `ERROR_ONLY` and
/// anything whose console group is `NONE` before `/metrics` ever sees the
/// list, and keeps unregistered tags as-is. The native live table has no
/// plugin-metric producer, so the only unregistered rows are the controller's
/// synthetic snapshot keys (`time_to_first_token_ms_p1`, `requests_issued`, …),
/// which are not metrics, and the error-adjusted `adj_*` clones, which are.
/// Keep the latter, drop the former. The oracle's `ERROR_ONLY` flag is the
/// native `Capabilities::UNSUCCESSFUL` applicability.
#[must_use]
pub(crate) fn visible_rows(rows: &[MetricRow]) -> Vec<MetricRow> {
    use aiperf_core::model::metrics::capabilities::Capabilities;
    use aiperf_core::model::metrics::catalog::{MetricFlags, spec_for};
    use aiperf_core::model::report::console_group::MetricConsoleGroup;
    use aiperf_core::model::report::metric_tag::MetricTagId;

    const HIDDEN: MetricFlags = MetricFlags::INTERNAL.union(MetricFlags::EXPERIMENTAL);

    rows.iter()
        .filter(|row| {
            let Some(tag) = MetricTagId::resolve(&row.tag) else {
                return row.tag.starts_with("adj_");
            };
            let spec = spec_for(tag);
            !spec.flags.intersects(HIDDEN)
                && !spec.applies.contains(Capabilities::UNSUCCESSFUL)
                && spec.console_group != MetricConsoleGroup::None
        })
        .cloned()
        .collect()
}

/// Renders the exposition for `rows` with `info_labels`.
///
/// `info_labels` is ordered: the oracle builds it as a Python dict, so the
/// caller supplies the same insertion order and the label text matches.
#[must_use]
pub(crate) fn format_as_prometheus(rows: &[MetricRow], info_labels: &InfoLabels) -> String {
    let mut lines: Vec<String> = Vec::new();

    if !info_labels.is_empty() {
        lines.push(format_info_metric(info_labels));
    }

    let metric_labels: InfoLabels = info_labels
        .iter()
        .filter(|(key, _)| key != "config" && key != "version")
        .cloned()
        .collect();
    let base_labels = format_labels(&metric_labels);

    for row in rows {
        let base_name = format!("aiperf_{}", sanitize_metric_name(&row.tag));
        let unit_suffix = if row.unit.is_empty() {
            String::new()
        } else {
            format!("_{}", sanitize_unit(&row.unit))
        };
        let context = MetricContext {
            row,
            base_name,
            unit_suffix,
            metric_labels: &metric_labels,
            base_labels: &base_labels,
        };
        if context.has_quantiles() {
            lines.extend(format_summary(&context));
        }
        lines.extend(format_gauges(&context));
    }

    if lines.is_empty() {
        String::new()
    } else {
        let mut body = lines.join("\n");
        body.push('\n');
        body
    }
}

/// Shared context for formatting one metric row.
struct MetricContext<'a> {
    row: &'a MetricRow,
    base_name: String,
    unit_suffix: String,
    metric_labels: &'a InfoLabels,
    base_labels: &'a str,
}

impl MetricContext<'_> {
    fn has_quantiles(&self) -> bool {
        QUANTILE_STATS
            .iter()
            .any(|(stat, _)| self.percentile(stat).is_some())
    }

    fn percentile(&self, stat: &str) -> Option<f64> {
        match stat {
            "p1" => self.row.p1,
            "p5" => self.row.p5,
            "p10" => self.row.p10,
            "p25" => self.row.p25,
            "p50" => self.row.p50,
            "p75" => self.row.p75,
            "p90" => self.row.p90,
            "p95" => self.row.p95,
            "p99" => self.row.p99,
            _ => None,
        }
    }

    fn gauge(&self, stat: &str) -> Option<f64> {
        match stat {
            "avg" => self.row.avg,
            "min" => self.row.min,
            "max" => self.row.max,
            "std" => self.row.std,
            "current" => self.row.current,
            _ => None,
        }
    }
}

/// Formats a Summary block with quantile lines, `_sum`, and `_count`.
fn format_summary(context: &MetricContext<'_>) -> Vec<String> {
    let summary_name = format!("{}{}", context.base_name, context.unit_suffix);

    let quantile_lines: Vec<String> = QUANTILE_STATS
        .iter()
        .filter_map(|(stat, quantile)| {
            let value = context.percentile(stat)?;
            let mut labels = context.metric_labels.clone();
            labels.push(("quantile".to_owned(), (*quantile).to_owned()));
            Some(format!(
                "{summary_name}{} {}",
                format_labels(&labels),
                format_float(value)
            ))
        })
        .collect();

    if quantile_lines.is_empty() {
        return Vec::new();
    }

    let help_text = escape_help_text(&format!("{} (in {})", context.row.header, context.row.unit));
    let mut lines = vec![
        format!("# HELP {summary_name} {help_text}"),
        format!("# TYPE {summary_name} summary"),
    ];
    lines.extend(quantile_lines);
    if let Some(sum) = context.row.sum {
        lines.push(format!(
            "{summary_name}_sum{} {}",
            context.base_labels,
            format_sum_value(sum)
        ));
    }
    if let Some(count) = context.row.count {
        lines.push(format!(
            "{summary_name}_count{} {count}",
            context.base_labels
        ));
    }
    lines
}

/// Formats a single Gauge block.
///
/// `value` is already rendered: the oracle's `_format_value` keeps an integer
/// statistic's integer spelling (`98`), so a count is never widened to `98.0`.
fn format_gauge(
    context: &MetricContext<'_>,
    stat: &str,
    display: &str,
    value: &str,
) -> Vec<String> {
    let name = format!("{}_{stat}{}", context.base_name, context.unit_suffix);
    let help_text = escape_help_text(&format!(
        "{} {display} (in {})",
        context.row.header, context.row.unit
    ));
    vec![
        format!("# HELP {name} {help_text}"),
        format!("# TYPE {name} gauge"),
        format!("{name}{} {value}", context.base_labels),
    ]
}

/// Formats individual Gauge blocks for scalar statistics.
///
/// When percentiles are present, `count`/`sum` are emitted as part of the
/// Summary. When no percentiles exist, they are emitted here as gauges.
fn format_gauges(context: &MetricContext<'_>) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for (stat, display) in GAUGE_STATS {
        if let Some(value) = context.gauge(stat) {
            lines.extend(format_gauge(context, stat, display, &format_float(value)));
        }
    }

    if !context.has_quantiles() {
        if let Some(count) = context.row.count {
            lines.extend(format_gauge(
                context,
                "count",
                "observation count",
                &count.to_string(),
            ));
        }
        if let Some(sum) = context.row.sum {
            lines.extend(format_gauge(
                context,
                "sum",
                "observation sum",
                &format_sum_value(sum),
            ));
        }
    }

    lines
}

/// Formats the `aiperf_info` metadata gauge.
fn format_info_metric(info_labels: &InfoLabels) -> String {
    let mut labels = info_labels.clone();
    labels.push(("version".to_owned(), VERSION.to_owned()));
    let labels_str = format_labels(&labels);
    [
        "# HELP aiperf_info AIPerf benchmark information".to_owned(),
        "# TYPE aiperf_info gauge".to_owned(),
        format!("aiperf_info{labels_str} 1"),
    ]
    .join("\n")
        + "\n"
}

/// Formats a label set as `{key="value",…}`; empty when there are no labels.
fn format_labels(labels: &InfoLabels) -> String {
    if labels.is_empty() {
        return String::new();
    }
    let pairs: Vec<String> = labels
        .iter()
        .map(|(key, value)| format!("{key}=\"{}\"", escape_label_value(value)))
        .collect();
    format!("{{{}}}", pairs.join(","))
}

/// Escapes a label value per the exposition spec: backslash, double quote,
/// newline.
fn escape_label_value(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

/// Escapes `HELP` text per the exposition spec: backslash and newline.
fn escape_help_text(text: &str) -> String {
    text.replace('\\', "\\\\").replace('\n', "\\n")
}

/// Sanitizes a metric name: lowercase, non-`[a-zA-Z0-9_]` to `_`, and a
/// leading `_` when the name starts with a digit.
#[must_use]
pub(crate) fn sanitize_metric_name(name: &str) -> String {
    let mut sanitized: String = name
        .to_lowercase()
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || character == '_' {
                character
            } else {
                '_'
            }
        })
        .collect();
    if sanitized.starts_with(|character: char| character.is_ascii_digit()) {
        sanitized.insert(0, '_');
    }
    sanitized
}

/// Applies the unit replacement table and sanitizes the result.
fn sanitize_unit(unit: &str) -> String {
    let mut unit = unit.to_owned();
    for (from, to) in UNIT_REPLACE_MAP {
        unit = unit.replace(from, to);
    }
    sanitize_metric_name(&unit)
}

/// Renders one floating-point value the way CPython's `float.__repr__` does.
///
/// Rust's `Display` never uses an exponent and never appends `.0`, so the
/// shortest round-tripping digit sequence is taken from `{:e}` and re-laid-out
/// with CPython's fixed/exponential cut-over (`decpt <= -4` or `decpt > 16`).
#[expect(
    clippy::expect_used,
    reason = "invariant: std's `{:e}` for a finite f64 always emits `<mantissa>e<integer exponent>`"
)]
fn format_float(value: f64) -> String {
    if value.is_nan() {
        return "NaN".to_owned();
    }
    if value.is_infinite() {
        return if value.is_sign_positive() {
            "+Inf"
        } else {
            "-Inf"
        }
        .to_owned();
    }
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0.0"
        } else {
            "0.0"
        }
        .to_owned();
    }
    let scientific = format!("{value:e}");
    let (mantissa, exponent) = scientific
        .split_once('e')
        .expect("`{:e}` always emits an exponent");
    let exponent: i32 = exponent
        .parse()
        .expect("`{:e}` always emits an integer exponent");
    let negative = mantissa.starts_with('-');
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let decpt = exponent + 1;
    let body = if decpt <= -4 || decpt > 16 {
        let mut out = String::new();
        out.push(digits.as_bytes()[0] as char);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        out.push(if exponent < 0 { '-' } else { '+' });
        out.push_str(&format!("{:02}", exponent.unsigned_abs()));
        out
    } else if decpt <= 0 {
        format!("0.{}{digits}", "0".repeat(decpt.unsigned_abs() as usize))
    } else if decpt as usize >= digits.len() {
        format!("{digits}{}.0", "0".repeat(decpt as usize - digits.len()))
    } else {
        format!(
            "{}.{}",
            &digits[..decpt as usize],
            &digits[decpt as usize..]
        )
    };
    if negative { format!("-{body}") } else { body }
}

/// Renders a `_sum` companion: an integer sum keeps its integer spelling, a
/// distribution sum renders as a float.
fn format_sum_value(sum: MetricSum) -> String {
    match sum {
        MetricSum::Integer(value) => value.to_string(),
        MetricSum::Float(value) => format_float(value),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_results::live_view::value::DecimalI64;
    use aiperf_results::live_view::view::MetricScope;

    fn row(tag: &str, header: &str, unit: &str) -> MetricRow {
        MetricRow {
            tag: tag.to_owned(),
            header: header.to_owned(),
            unit: unit.to_owned(),
            scope: MetricScope::Run,
            observed_at_ns: DecimalI64(0),
            avg: None,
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

    fn distribution() -> MetricRow {
        MetricRow {
            avg: Some(100.0),
            min: Some(10.0),
            max: Some(200.0),
            p1: Some(11.0),
            p5: Some(12.0),
            p10: Some(13.0),
            p25: Some(14.0),
            p50: Some(95.0),
            p75: Some(150.0),
            p90: Some(180.0),
            p95: Some(190.0),
            p99: Some(195.0),
            std: Some(2.5),
            count: Some(500),
            sum: Some(MetricSum::Float(50000.0)),
            ..row("request_latency", "Request Latency", "ms")
        }
    }

    #[test]
    fn summary_and_gauges_match_the_oracle_bytes() {
        let text = format_as_prometheus(&[distribution()], &InfoLabels::new());
        assert_eq!(
            text,
            concat!(
                "# HELP aiperf_request_latency_ms Request Latency (in ms)\n",
                "# TYPE aiperf_request_latency_ms summary\n",
                "aiperf_request_latency_ms{quantile=\"0.01\"} 11.0\n",
                "aiperf_request_latency_ms{quantile=\"0.05\"} 12.0\n",
                "aiperf_request_latency_ms{quantile=\"0.1\"} 13.0\n",
                "aiperf_request_latency_ms{quantile=\"0.25\"} 14.0\n",
                "aiperf_request_latency_ms{quantile=\"0.5\"} 95.0\n",
                "aiperf_request_latency_ms{quantile=\"0.75\"} 150.0\n",
                "aiperf_request_latency_ms{quantile=\"0.9\"} 180.0\n",
                "aiperf_request_latency_ms{quantile=\"0.95\"} 190.0\n",
                "aiperf_request_latency_ms{quantile=\"0.99\"} 195.0\n",
                "aiperf_request_latency_ms_sum 50000.0\n",
                "aiperf_request_latency_ms_count 500\n",
                "# HELP aiperf_request_latency_avg_ms Request Latency average (in ms)\n",
                "# TYPE aiperf_request_latency_avg_ms gauge\n",
                "aiperf_request_latency_avg_ms 100.0\n",
                "# HELP aiperf_request_latency_min_ms Request Latency minimum (in ms)\n",
                "# TYPE aiperf_request_latency_min_ms gauge\n",
                "aiperf_request_latency_min_ms 10.0\n",
                "# HELP aiperf_request_latency_max_ms Request Latency maximum (in ms)\n",
                "# TYPE aiperf_request_latency_max_ms gauge\n",
                "aiperf_request_latency_max_ms 200.0\n",
                "# HELP aiperf_request_latency_std_ms Request Latency standard deviation (in ms)\n",
                "# TYPE aiperf_request_latency_std_ms gauge\n",
                "aiperf_request_latency_std_ms 2.5\n",
            )
        );
    }

    #[test]
    fn scalar_metric_emits_count_and_sum_as_gauges() {
        let scalar = MetricRow {
            avg: Some(98.0),
            count: Some(98),
            sum: Some(MetricSum::Float(98.0)),
            ..row("request_count", "Request Count", "requests")
        };
        let text = format_as_prometheus(&[scalar], &InfoLabels::new());
        assert_eq!(
            text,
            concat!(
                "# HELP aiperf_request_count_avg_requests Request Count average (in requests)\n",
                "# TYPE aiperf_request_count_avg_requests gauge\n",
                "aiperf_request_count_avg_requests 98.0\n",
                "# HELP aiperf_request_count_count_requests Request Count observation count (in requests)\n",
                "# TYPE aiperf_request_count_count_requests gauge\n",
                "aiperf_request_count_count_requests 98\n",
                "# HELP aiperf_request_count_sum_requests Request Count observation sum (in requests)\n",
                "# TYPE aiperf_request_count_sum_requests gauge\n",
                "aiperf_request_count_sum_requests 98.0\n",
            )
        );
    }

    #[test]
    fn info_metric_leads_and_labels_every_metric() {
        let labels = vec![
            ("benchmark_id".to_owned(), "bm-1".to_owned()),
            ("model".to_owned(), "m".to_owned()),
            ("streaming".to_owned(), "false".to_owned()),
        ];
        let text = format_as_prometheus(&[distribution()], &labels);
        let expected_info = format!(
            "# HELP aiperf_info AIPerf benchmark information\n# TYPE aiperf_info gauge\naiperf_info{{benchmark_id=\"bm-1\",model=\"m\",streaming=\"false\",version=\"{VERSION}\"}} 1\n\n"
        );
        assert!(text.starts_with(&expected_info), "{text}");
        assert!(
            text.contains(
                "aiperf_request_latency_ms{benchmark_id=\"bm-1\",model=\"m\",streaming=\"false\",quantile=\"0.01\"} 11.0"
            ),
            "{text}"
        );
        assert!(
            text.contains("aiperf_request_latency_ms_sum{benchmark_id=\"bm-1\",model=\"m\",streaming=\"false\"} 50000.0"),
            "{text}"
        );
    }

    #[test]
    fn integer_sum_keeps_its_integer_spelling() {
        let ratio = MetricRow {
            avg: Some(50.0),
            current: Some(50.0),
            count: Some(4),
            sum: Some(MetricSum::Integer(2)),
            ..row(
                "theoretical_prefix_cache_hit",
                "Theoretical Prefix Cache Hit",
                "%",
            )
        };
        let text = format_as_prometheus(&[ratio], &InfoLabels::new());
        assert!(
            text.contains("aiperf_theoretical_prefix_cache_hit_sum_percent 2\n"),
            "{text}"
        );
        assert!(
            text.contains("aiperf_theoretical_prefix_cache_hit_current_percent 50.0\n"),
            "{text}"
        );
    }

    #[test]
    fn empty_input_is_empty_output() {
        assert_eq!(format_as_prometheus(&[], &InfoLabels::new()), "");
    }

    #[test]
    fn visible_rows_keeps_the_display_set_and_drops_synthetic_keys() {
        let rows = vec![
            row("request_latency", "Request Latency", "ms"),
            // The controller's synthetic snapshot keys are not metrics.
            row("time_to_first_token_ms_p1", "", ""),
            row("requests_issued", "", ""),
            // An error-adjusted clone is a real metric the oracle keeps.
            row("adj_request_latency", "Request Latency", "ms"),
        ];
        let kept: Vec<String> = visible_rows(&rows).into_iter().map(|row| row.tag).collect();
        assert_eq!(kept, vec!["request_latency", "adj_request_latency"]);
    }

    #[test]
    fn names_and_units_are_sanitized() {
        assert_eq!(sanitize_metric_name("Request/Count"), "request_count");
        assert_eq!(sanitize_metric_name("2xx"), "_2xx");
        assert_eq!(sanitize_unit("tokens/sec"), "tps");
        assert_eq!(sanitize_unit("requests/sec"), "requests_per_sec");
        assert_eq!(sanitize_unit("%"), "percent");
    }

    #[test]
    fn label_and_help_escaping_follows_the_spec() {
        assert_eq!(escape_label_value("a\"b\\c\nd"), "a\\\"b\\\\c\\nd");
        assert_eq!(escape_help_text("a\\b\nc"), "a\\\\b\\nc");
    }

    #[test]
    fn float_rendering_matches_python_repr() {
        for (value, expected) in [
            (95.0, "95.0"),
            (0.5, "0.5"),
            (100.0, "100.0"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1.2345e-7, "1.2345e-07"),
            (-2.5, "-2.5"),
            (0.0, "0.0"),
        ] {
            assert_eq!(format_float(value), expected, "{value}");
        }
        assert_eq!(format_float(f64::NAN), "NaN");
        assert_eq!(format_float(f64::INFINITY), "+Inf");
        assert_eq!(format_float(f64::NEG_INFINITY), "-Inf");
    }
}
