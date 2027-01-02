// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! End-to-end coverage for `aiperf compare`.
//!
//! Small summary-export fixtures are written to a temp dir and diffed through the
//! same helpers the command uses. They exercise a `larger_is_better` metric
//! (`request_throughput`) and a `smaller_is_better` metric (`request_latency`)
//! so the direction-aware verdict is asserted in both polarities.

use std::io::Write;
use std::path::Path;

use super::{
    Comparison, MAX_DISCLOSED_ITEMS, MAX_DISCLOSED_TEXT_BYTES, NEUTRAL_COMPARISON_TAGS,
    NOT_COMPARABLE_TAG_SET, NOT_COMPARABLE_TAGS, RowPolicy, RunAdmissibility, RunHealth, Verdict,
    WORKLOAD_SHAPE_TAGS, WorkloadEquivalence, WorkloadShape, collect_stats, direction_by_tag,
    fmt_change, fmt_delta, fmt_value, read_summary, read_summary_with_limit, run_admissibility,
    workload_equivalence,
};

/// A workload declaration shared by both sides of a comparison whose
/// performance verdicts are meant to be admissible. The guarantee requires
/// positive evidence that the runs did the same work; a fixture that supplies
/// only latency/throughput metrics and no declaration is (correctly) withheld.
const MATCHING_WORKLOAD: &str = r#""input_config": {"datasets": [{"name": "main", "type": "synthetic", "prompts": {"isl": {"mean": 550.0}}}]}"#;

/// Summary A: baseline throughput and latency.
fn summary_a() -> &'static str {
    r#"{
        "schema_version": "1.7",
        "aiperf_version": "0.0.0",
        "request_throughput": {"unit": "requests/sec", "avg": 100.0},
        "request_latency": {"unit": "ms", "avg": 50.0, "p50": 48.0},
        "input_config": {"datasets": [{"name": "main", "type": "synthetic", "prompts": {"isl": {"mean": 550.0}}}]},
        "was_cancelled": false,
        "error_summary": []
    }"#
}

/// Summary B: throughput up, latency up, same declared workload.
fn summary_b() -> &'static str {
    r#"{
        "schema_version": "1.7",
        "aiperf_version": "0.0.0",
        "request_throughput": {"unit": "requests/sec", "avg": 120.0},
        "request_latency": {"unit": "ms", "avg": 60.0, "p50": 58.0},
        "input_config": {"datasets": [{"name": "main", "type": "synthetic", "prompts": {"isl": {"mean": 550.0}}}]},
        "was_cancelled": false,
        "error_summary": []
    }"#
}

fn write_fixture(dir: &Path, name: &str, contents: &str) -> std::path::PathBuf {
    let path = dir.join(name);
    let mut file = std::fs::File::create(&path).expect("create fixture");
    file.write_all(contents.as_bytes()).expect("write fixture");
    path
}

/// Build the shared-metric comparisons the way `run` does.
fn compare(dir: &Path) -> Vec<Comparison> {
    let file_a = write_fixture(dir, "a_aiperf.json", summary_a());
    let file_b = write_fixture(dir, "b_aiperf.json", summary_b());
    let summary_a = read_summary(&file_a).unwrap();
    let summary_b = read_summary(&file_b).unwrap();
    let left = collect_stats(&summary_a, "avg");
    let right = collect_stats(&summary_b, "avg");
    let direction = direction_by_tag();
    let workload = workload_equivalence(
        &WorkloadShape::from_summary(&summary_a),
        &WorkloadShape::from_summary(&summary_b),
    );

    let mut rows = Vec::new();
    for (tag, l) in &left {
        let Some(r) = right.get(tag) else { continue };
        rows.push(Comparison::new(
            tag.clone(),
            l.unit.clone(),
            &r.unit,
            l.value,
            r.value,
            RowPolicy {
                stat: "avg",
                direction: direction.get(tag.as_str()).copied(),
                workload,
                run: RunAdmissibility::Admissible,
            },
        ));
    }
    rows
}

#[test]
fn collect_stats_skips_envelope_keys() {
    let summary: serde_json::Value = serde_json::from_str(summary_a()).unwrap();
    let stats = collect_stats(&summary, "avg");
    assert_eq!(stats.len(), 2, "only the two metric objects are collected");
    assert!((stats["request_throughput"].value.unwrap() - 100.0).abs() < 1e-9);
    assert_eq!(stats["request_latency"].unit, "ms");
}

#[test]
fn verdict_follows_metric_direction() {
    let dir = tempfile::tempdir().unwrap();
    let rows = compare(dir.path());

    let throughput = rows
        .iter()
        .find(|r| r.tag == "request_throughput")
        .expect("throughput compared");
    // 100 -> 120, larger_is_better => better.
    assert_eq!(throughput.delta, Some(20.0));
    assert_eq!(throughput.percent, Some(20.0));
    assert_eq!(throughput.verdict, Verdict::Better);

    let latency = rows
        .iter()
        .find(|r| r.tag == "request_latency")
        .expect("latency compared");
    // 50 -> 60, smaller_is_better => worse.
    assert_eq!(latency.delta, Some(10.0));
    assert_eq!(latency.percent, Some(20.0));
    assert_eq!(latency.verdict, Verdict::Worse);
}

#[test]
fn bookkeeping_metrics_report_not_comparable() {
    // Run-load magnitudes must not read as quality verdicts — a
    // shorter run is not "better" on duration, and fewer requests is not
    // "better" on counts, whatever the catalog direction says.
    let dir = tempfile::tempdir().unwrap();
    let heavy = r#"{
        "benchmark_duration": {"unit": "ns", "avg": 100000000000.0},
        "completed_request_count": {"unit": "requests", "avg": 1000.0},
        "effective_concurrency": {"unit": "requests", "avg": 64.0}
    }"#;
    let light = r#"{
        "benchmark_duration": {"unit": "ns", "avg": 200000000.0},
        "completed_request_count": {"unit": "requests", "avg": 500.0},
        "effective_concurrency": {"unit": "requests", "avg": 128.0}
    }"#;
    let file_a = write_fixture(dir.path(), "heavy.json", heavy);
    let file_b = write_fixture(dir.path(), "light.json", light);
    let summary_a = read_summary(&file_a).unwrap();
    let summary_b = read_summary(&file_b).unwrap();
    let left = collect_stats(&summary_a, "avg");
    let right = collect_stats(&summary_b, "avg");
    let direction = direction_by_tag();
    for (tag, l) in &left {
        let r = &right[tag];
        let row = Comparison::new(
            tag.clone(),
            l.unit.clone(),
            &r.unit,
            l.value,
            r.value,
            RowPolicy {
                stat: "avg",
                direction: direction.get(tag.as_str()).copied(),
                workload: WorkloadEquivalence::Equivalent,
                run: RunAdmissibility::Admissible,
            },
        );
        assert_eq!(
            row.verdict,
            Verdict::NotComparable,
            "{tag} must not carry a quality verdict"
        );
        assert_eq!(row.verdict.label(), "not comparable");
    }
}

#[test]
fn every_exempt_tag_is_catalogued_and_classifies_not_comparable() {
    // The whole exemption catalog — including the token/energy totals and
    // per-phase concurrency added for the deliberate run-volume policy —
    // must classify NotComparable in both directions and on any nonzero
    // delta, and every entry must be a real catalog tag (a typo would
    // silently never match an export row).
    let directions = direction_by_tag();
    for tag in NOT_COMPARABLE_TAGS {
        assert!(
            directions.contains_key(tag),
            "exempt tag {tag:?} is not in the metrics catalog"
        );
        for direction in [
            aiperf_core::model::metrics::PlotMetricDirection::LargerIsBetter,
            aiperf_core::model::metrics::PlotMetricDirection::SmallerIsBetter,
        ] {
            assert_eq!(
                Verdict::classify(tag, "avg", 42.0, Some(direction)),
                Verdict::NotComparable,
                "{tag} must not carry a quality verdict"
            );
        }
    }
}

#[test]
fn normalized_and_per_request_metrics_stay_comparable() {
    // The deliberate boundary of the run-volume policy: rates, per-request
    // distributions, and ratios keep their catalog verdicts.
    use aiperf_core::model::metrics::PlotMetricDirection::*;
    let directions = direction_by_tag();
    let comparable = [
        // Per-second throughput: normalization removes the run size.
        "total_token_throughput",
        "effective_decode_throughput",
        // Per-request distributions: the matched-workload surface.
        "usage_total_tokens",
        "output_token_count",
        // Ratios and percentages carry the quality signal.
        "energy_per_total_token",
        "good_request_fraction",
        "request_error_rate",
    ];
    for tag in comparable {
        let direction = directions
            .get(tag)
            .unwrap_or_else(|| panic!("{tag:?} must be in the metrics catalog"));
        let delta = 1.0;
        let verdict = Verdict::classify(tag, "avg", delta, Some(*direction));
        let expected = match direction {
            LargerIsBetter => Verdict::Better,
            SmallerIsBetter => Verdict::Worse,
            Neutral => Verdict::Neutral,
        };
        assert_eq!(
            verdict, expected,
            "{tag} must keep its direction-aware verdict"
        );
    }
}

/// The workload-shape metrics carry no better/worse verdict.
///
/// The catalog cannot express "no preferred direction" — `Definition` has a
/// bare `larger_is_better: bool`, so `plot_direction_for` answers
/// `SmallerIsBetter` for every unflagged metric. `num_images` and
/// `audio_duration` describe what the *request* carried, so a bigger value is
/// not a worse run, so `compare` must not print `worse` for them.
///
/// Every entry must be a real catalog tag (a typo would silently never match an
/// export row), must resolve to `Neutral` through the comparison-direction
/// path, and must classify `Neutral` for a nonzero delta in **both** polarities
/// — the catalog flag is irrelevant once the tag is neutralized.
#[test]
fn neutral_workload_metrics_carry_no_quality_verdict() {
    use aiperf_core::model::metrics::PlotMetricDirection::Neutral;
    let directions = direction_by_tag();
    for tag in NEUTRAL_COMPARISON_TAGS {
        let direction = directions
            .get(tag)
            .unwrap_or_else(|| panic!("neutral tag {tag:?} is not in the metrics catalog"));
        assert_eq!(
            *direction, Neutral,
            "{tag} must resolve to no preferred direction in `compare`"
        );
        // `Verdict::classify` honours whatever direction it is handed; it does
        // not consult `NEUTRAL_COMPARISON_TAGS`. So the override can only be
        // observed through the *resolved* direction, which is what the command
        // itself uses. Feed that, for both delta polarities.
        for delta in [42.0, -42.0] {
            assert_eq!(
                Verdict::classify(tag, "avg", delta, Some(*direction)),
                Verdict::Neutral,
                "{tag} must not carry a quality verdict (delta {delta})"
            );
        }
        // A zero delta still reads `Same`: that is a statement about the two
        // values, not a quality judgment.
        assert_eq!(
            Verdict::classify(tag, "avg", 0.0, Some(Neutral)),
            Verdict::Same,
            "{tag} with equal values is still equal"
        );
    }
}

/// The neutral registry must not overlap the run-load exemption. A tag in both
/// would classify `NotComparable` (that check runs first), so the neutral entry
/// would be dead and the next reader would believe a verdict was withheld for
/// the neutral reason when it was withheld for the load reason.
#[test]
fn neutral_and_run_load_registries_are_disjoint() {
    for tag in NEUTRAL_COMPARISON_TAGS {
        assert!(
            !NOT_COMPARABLE_TAG_SET.contains(tag),
            "{tag} is in both NEUTRAL_COMPARISON_TAGS and NOT_COMPARABLE_TAGS"
        );
    }
}

/// The control that keeps the neutral registry from spreading: latency and
/// throughput metrics — the reason `compare` exists — still get a real verdict
/// through the same `direction_by_tag` path the command uses.
#[test]
fn latency_and_throughput_metrics_keep_their_verdict() {
    use aiperf_core::model::metrics::PlotMetricDirection::{LargerIsBetter, SmallerIsBetter};
    let directions = direction_by_tag();
    // Smaller is better: a positive delta is a regression.
    for tag in [
        "request_latency",
        "time_to_first_token",
        "inter_chunk_latency",
        "http_req_duration",
        "http_req_waiting",
    ] {
        assert_eq!(
            directions.get(tag).copied(),
            Some(SmallerIsBetter),
            "{tag} must keep its catalog direction"
        );
        assert_eq!(
            Verdict::classify(tag, "avg", 1.0, directions.get(tag).copied()),
            Verdict::Worse,
            "{tag} rising must read `worse`"
        );
        assert_eq!(
            Verdict::classify(tag, "avg", -1.0, directions.get(tag).copied()),
            Verdict::Better,
            "{tag} falling must read `better`"
        );
    }
    // Larger is better: a positive delta is an improvement.
    for tag in ["request_throughput", "total_token_throughput"] {
        assert_eq!(
            directions.get(tag).copied(),
            Some(LargerIsBetter),
            "{tag} must keep its catalog direction"
        );
        assert_eq!(
            Verdict::classify(tag, "avg", 1.0, directions.get(tag).copied()),
            Verdict::Better,
            "{tag} rising must read `better`"
        );
        assert_eq!(
            Verdict::classify(tag, "avg", -1.0, directions.get(tag).copied()),
            Verdict::Worse,
            "{tag} falling must read `worse`"
        );
    }
}

/// The rendered companion: a workload-shape metric that increased must print
/// both values, the delta and the change, and an **empty** verdict cell — not
/// `worse`. The numbers are real; only their interpretation is unsupported.
#[test]
fn rendered_neutral_metric_row_withholds_the_verdict() {
    let rendered = render_command_with(
        r#"{"num_images": {"unit": "images", "avg": 4.0}}"#,
        r#"{"num_images": {"unit": "images", "avg": 8.0, "std": 0.0}}"#,
        None,
    );
    let rows = data_rows(&rendered);
    assert_eq!(
        rows.len(),
        1,
        "the shared metric keeps its row:\n{rendered}"
    );
    assert_eq!(
        cells(&rows[0]),
        ["num_images", "images", "4", "8", "+4", "+100.00%", ""],
        "a workload-shape metric must not read as a regression:\n{rendered}"
    );

    // The same files through a latency metric still carry a verdict, so the
    // neutral path did not neutralize the whole table. Both sides declare the
    // same workload, so the performance verdict is admissible.
    let rendered = render_with_matching_workload(
        r#""request_latency": {"unit": "ms", "avg": 50.0}"#,
        r#""request_latency": {"unit": "ms", "avg": 60.0}"#,
    );
    let rows = data_rows(&rendered);
    assert_eq!(
        cells(&rows[0]),
        [
            "request_latency",
            "ms",
            "50",
            "60",
            "+10",
            "+20.00%",
            "worse"
        ],
        "latency keeps its direction-aware verdict:\n{rendered}"
    );
}

/// The whole registry in one table: every neutral metric doubled, rendered
/// through the command. Each row must keep its two values, delta and change and
/// report **no** verdict — the "16 metrics before/after" evidence, asserted
/// rather than eyeballed.
#[test]
fn rendered_all_neutral_metrics_withhold_the_verdict() {
    fn neutral_summary(scale: f64) -> String {
        let mut object = serde_json::Map::new();
        for tag in NEUTRAL_COMPARISON_TAGS {
            object.insert(
                (*tag).to_owned(),
                serde_json::json!({"unit": "count", "avg": 10.0 * scale}),
            );
        }
        serde_json::Value::Object(object).to_string()
    }

    let rendered = render_command_with(&neutral_summary(1.0), &neutral_summary(2.0), None);
    let rows = data_rows(&rendered);
    assert_eq!(
        rows.len(),
        NEUTRAL_COMPARISON_TAGS.len(),
        "every neutral metric keeps its row:\n{rendered}"
    );
    let mut seen: Vec<&str> = Vec::new();
    for row in &rows {
        let cells = cells(row);
        assert_eq!(cells.len(), 7, "row shape changed:\n{rendered}");
        seen.push(cells[0]);
        assert_eq!(
            cells[6], "",
            "{} must not carry a quality verdict:\n{rendered}",
            cells[0]
        );
        assert_eq!(
            cells[2..6].to_vec(),
            ["10", "20", "+10", "+100.00%"],
            "{} must keep its numbers, delta and change:\n{rendered}",
            cells[0]
        );
    }
    seen.sort_unstable();
    let mut expected: Vec<&str> = NEUTRAL_COMPARISON_TAGS.to_vec();
    expected.sort_unstable();
    assert_eq!(seen, expected, "the rendered set is the registry");
}

/// `Verdict::Neutral` also stays reachable for a metric the catalog does not
/// know. Keeping the two paths
/// distinct means a future "delete the dead variant" pass cannot quietly
/// remove the uncatalogued-metric behaviour.
#[test]
fn unknown_metric_tag_still_reaches_neutral() {
    let rendered = render_command_with(
        r#"{"plugin_custom_metric": {"unit": "count", "avg": 1.0}}"#,
        r#"{"plugin_custom_metric": {"unit": "count", "avg": 2.0}}"#,
        None,
    );
    let rows = data_rows(&rendered);
    assert_eq!(rows.len(), 1, "the row is still reported:\n{rendered}");
    assert_eq!(
        cells(&rows[0]),
        [
            "plugin_custom_metric",
            "count",
            "1",
            "2",
            "+1",
            "+100.00%",
            ""
        ],
        "an uncatalogued metric has no preferred direction:\n{rendered}"
    );
}

/// The run-load principle applied to the *stat* axis. `sum` and `count`
/// are run-volume magnitudes: `sum` is the total of a distribution over every
/// sampled request, `count` is how many requests were sampled. A run with ten
/// times the requests has ten times the `sum` and ten times the `count` without
/// being ten times better or worse, so neither may carry a quality verdict --
/// exactly as `benchmark_duration` and `request_count` may not.
///
/// The distributional stats (`avg`, `min`, `max`, `std`, the percentiles) are
/// scale-free and keep their direction-aware verdict; this test pins both
/// sides so the rule cannot silently neutralize the whole command.
#[test]
fn run_volume_stats_carry_no_quality_verdict() {
    use aiperf_core::model::metrics::PlotMetricDirection::{LargerIsBetter, SmallerIsBetter};
    for stat in ["sum", "count"] {
        for direction in [LargerIsBetter, SmallerIsBetter] {
            for delta in [42.0, -42.0, 0.0] {
                assert_eq!(
                    Verdict::classify("request_latency", stat, delta, Some(direction)),
                    Verdict::NotComparable,
                    "stat {stat:?} delta {delta} must not carry a verdict"
                );
            }
        }
    }
    for stat in ["avg", "min", "max", "std", "p50", "p90", "p99"] {
        assert_eq!(
            Verdict::classify("request_latency", stat, 1.0, Some(SmallerIsBetter)),
            Verdict::Worse,
            "distributional stat {stat:?} keeps its direction"
        );
        assert_eq!(
            Verdict::classify("request_throughput", stat, 1.0, Some(LargerIsBetter)),
            Verdict::Better,
            "distributional stat {stat:?} keeps its direction"
        );
    }
}

/// The rendered companion: a `--stat sum` row over two runs of different size
/// must print the numbers and the withheld verdict, not "worse".
#[test]
fn rendered_sum_stat_row_reports_not_comparable() {
    let rendered = render_command_with(
        r#"{"request_latency": {"unit": "ms", "avg": 50.0, "sum": 5000.0, "count": 100}}"#,
        r#"{"request_latency": {"unit": "ms", "avg": 50.0, "sum": 50000.0, "count": 1000}}"#,
        Some("sum"),
    );
    let rows = data_rows(&rendered);
    assert_eq!(
        rows.len(),
        1,
        "the shared metric keeps its row:\n{rendered}"
    );
    assert_eq!(
        cells(&rows[0]),
        [
            "request_latency",
            "ms",
            "5000",
            "50000",
            "+45000",
            "+900.00%",
            "not comparable"
        ],
        "a run-volume stat must not read as a quality regression:\n{rendered}"
    );
}

/// Two files that share metrics but neither of which carries the requested
/// stat must not be reported as sharing no metrics. They share plenty; the
/// stat is what is missing, and the message has to say so or the user
/// concludes their inputs are incompatible.
#[test]
fn a_stat_no_shared_metric_carries_names_the_stat_not_the_inputs() {
    let dir = tempfile::tempdir().unwrap();
    let a = write_fixture(
        dir.path(),
        "a.json",
        r#"{"request_throughput": {"unit": "requests/sec", "avg": 100.0},
            "request_latency": {"unit": "ms", "avg": 50.0}}"#,
    );
    let b = write_fixture(
        dir.path(),
        "b.json",
        r#"{"request_throughput": {"unit": "requests/sec", "avg": 120.0},
            "request_latency": {"unit": "ms", "avg": 60.0}}"#,
    );
    let mut out = Vec::new();
    let error = super::run_into(
        &[
            a.display().to_string(),
            b.display().to_string(),
            "--stat".to_owned(),
            "p99".to_owned(),
        ],
        &mut out,
        false,
    )
    .expect_err("no shared metric carries p99");
    let message = error.to_string();
    assert!(
        !message.contains("no metrics are shared"),
        "the files DO share metrics; the stat is what is missing: {message}"
    );
    assert!(
        message.contains("p99"),
        "the message must name the requested stat: {message}"
    );
    assert!(
        message.contains("none of the 2 metrics shared"),
        "the message must say how many metrics are shared: {message}"
    );

    // The genuinely-disjoint-input case keeps its own message.
    let disjoint = write_fixture(
        dir.path(),
        "c.json",
        r#"{"good_request_fraction": {"unit": "ratio", "avg": 0.9}}"#,
    );
    let error = super::run_into(
        &[a.display().to_string(), disjoint.display().to_string()],
        &mut out,
        false,
    )
    .expect_err("disjoint inputs share nothing");
    assert!(
        error.to_string().contains("no metrics are shared"),
        "disjoint inputs must still say so: {error}"
    );
}

/// The remediation must name the stats the summary export actually writes.
///
/// The exporter declares nine discrete percentiles (`genai_perf.rs`'s
/// `PERCENTILE_LABELS`: `p1`, `p5`, `p10`, `p25`, `p50`, `p75`, `p90`, `p95`,
/// `p99`). Offering the range `p50..p99` would tell a user who asked for
/// `--stat p80` to retry inside a range that contains `p80` — and get this
/// identical error again. The remediation lists the labels that exist and
/// names no percentile the artifact never writes.
#[test]
fn the_stat_remediation_names_only_percentiles_the_export_writes() {
    let dir = tempfile::tempdir().unwrap();
    let a = write_fixture(
        dir.path(),
        "a.json",
        r#"{"request_throughput": {"unit": "requests/sec", "avg": 100.0}}"#,
    );
    let b = write_fixture(
        dir.path(),
        "b.json",
        r#"{"request_throughput": {"unit": "requests/sec", "avg": 120.0}}"#,
    );
    let mut out = Vec::new();
    let error = super::run_into(
        &[
            a.display().to_string(),
            b.display().to_string(),
            "--stat".to_owned(),
            "p80".to_owned(),
        ],
        &mut out,
        false,
    )
    .expect_err("the export writes no p80");
    let message = error.to_string();

    // The requested stat is still named, so the user can see what failed.
    assert!(
        message.contains("\"p80\""),
        "the message must name the requested stat: {message}"
    );

    // Only the remediation is judged: the `--stat p80` echo above legitimately
    // contains `p80`, and a range-style wording's defect is in the advice.
    let remediation = message
        .split_once("pass --stat with a stat a summary export can write")
        .map(|(_, rest)| rest)
        .expect("the message carries the remediation");
    assert!(
        !remediation.contains("p50..p99"),
        "a range promises percentiles the export does not write: {message}"
    );
    assert!(
        !remediation.contains("p80"),
        "the remediation must not name a percentile the export never writes: {message}"
    );
    let tokens: Vec<_> = remediation
        .trim()
        .strip_prefix('(')
        .and_then(|rest| rest.strip_suffix(')'))
        .expect("parenthesized format vocabulary")
        .split(", ")
        .collect();
    assert_eq!(
        tokens,
        [
            "avg", "min", "max", "sum", "count", "p1", "p5", "p10", "p25", "p50", "p75", "p90",
            "p95", "p99", "std",
        ],
        "every discrete label must be a complete token, not a substring"
    );
}

#[test]
fn not_comparable_tag_set_matches_the_array() {
    // `Verdict::classify` consults the set while the policy and the catalog
    // guard below read the array, so the two must not diverge.
    assert_eq!(NOT_COMPARABLE_TAG_SET.len(), NOT_COMPARABLE_TAGS.len());
    for tag in NOT_COMPARABLE_TAGS {
        assert!(
            NOT_COMPARABLE_TAG_SET.contains(tag),
            "{tag:?} missing from the membership set"
        );
    }
}

/// The documented run-load bookkeeping classes (see the `NOT_COMPARABLE_TAGS`
/// policy comment), as name patterns over the metric catalog. Returns the
/// class name when `tag` falls into one. Per-request (`Record`) metrics are
/// never run-load bookkeeping — the matched-workload comparison surface —
/// so callers restrict the predicate to Aggregate/Derived kinds.
fn run_load_bookkeeping_class(tag: &str) -> Option<&'static str> {
    if tag.contains("timestamp") {
        return Some("run-window timestamp");
    }
    if tag.ends_with("_duration") {
        return Some("run duration");
    }
    if tag.ends_with("_count") || tag.ends_with("_records") || tag.ends_with("_requests") {
        return Some("request/event counter");
    }
    if tag.starts_with("nvidia_total_") || tag.starts_with("amd_total_") {
        return Some("vendor GPU sample total");
    }
    // Run-wide totals — but per-second throughput rates stay comparable:
    // normalization removes the run size.
    if tag.starts_with("total_") && !tag.ends_with("_throughput") {
        return Some("run-wide token/asset total");
    }
    if tag.starts_with("effective_") && tag.ends_with("_concurrency") {
        return Some("effective concurrency");
    }
    None
}

#[test]
fn every_run_load_bookkeeping_metric_is_exempt_and_vice_versa() {
    // Future-omission guard: a new catalog metric that falls into one of the
    // documented run-load bookkeeping classes must NOT silently start
    // carrying a quality verdict — it fails here until either added to
    // NOT_COMPARABLE_TAGS or the class predicate is deliberately refined.
    // The inverse direction pins every exemption to a documented class, so
    // the list cannot grow ad-hoc entries the policy comment does not cover.
    let mut missing_exemption = Vec::new();
    let mut undocumented_exemption = Vec::new();
    for spec in aiperf_core::model::metrics::CATALOG.iter() {
        if spec.kind == aiperf_core::model::metrics::MetricType::Record {
            continue;
        }
        let tag = spec.tag.as_str();
        match (
            run_load_bookkeeping_class(tag),
            NOT_COMPARABLE_TAGS.contains(&tag),
        ) {
            (Some(class), false) => missing_exemption.push(format!("{tag} ({class})")),
            (None, true) => undocumented_exemption.push(tag.to_string()),
            _ => {}
        }
    }
    assert!(
        missing_exemption.is_empty(),
        "catalog metrics matching a run-load bookkeeping class are not \
         exempt; add them to NOT_COMPARABLE_TAGS or refine the class \
         predicate: {missing_exemption:?}"
    );
    assert!(
        undocumented_exemption.is_empty(),
        "NOT_COMPARABLE_TAGS entries match no documented class; extend the \
         policy comment and run_load_bookkeeping_class, or drop the entries: \
         {undocumented_exemption:?}"
    );
}

#[test]
fn directory_inputs_resolve_the_summary_export_inside() {
    // Run artifact directories are valid compare inputs; the
    // summary export is selected inside them.
    let dir = tempfile::tempdir().unwrap();
    let run_a = dir.path().join("run_a");
    let run_b = dir.path().join("run_b");
    std::fs::create_dir_all(&run_a).unwrap();
    std::fs::create_dir_all(&run_b).unwrap();
    write_fixture(&run_a, "profile_export_aiperf.json", summary_a());
    write_fixture(&run_b, "profile_export_aiperf.json", summary_b());

    let args = vec![run_a.display().to_string(), run_b.display().to_string()];
    assert_eq!(super::run(&args).unwrap(), 0);

    // A directory without the export names what is missing.
    let empty = dir.path().join("empty_run");
    std::fs::create_dir_all(&empty).unwrap();
    let args = vec![empty.display().to_string(), run_b.display().to_string()];
    let error = super::run(&args).expect_err("directory without export must fail");
    assert!(
        error.to_string().contains("profile_export_aiperf.json"),
        "unexpected error: {error}"
    );
}

#[test]
fn read_summary_picks_last_jsonl_record() {
    let dir = tempfile::tempdir().unwrap();
    let stream = format!("{}\n{}\n", summary_a(), summary_b());
    let path = write_fixture(dir.path(), "stream.jsonl", &stream);
    let summary = read_summary(&path).unwrap();
    let stats = collect_stats(&summary, "avg");
    // Final record (120) is selected over the first (100).
    assert!((stats["request_throughput"].value.unwrap() - 120.0).abs() < 1e-9);
}

/// A summary export larger than the cap is refused, and the refusal names the
/// file, the size it actually found, and the limit — the user pointed at the
/// wrong path, so the message has to say what it opened.
#[test]
fn read_summary_refuses_a_file_over_the_byte_cap() {
    let dir = tempfile::tempdir().unwrap();
    let body = summary_a();
    let path = write_fixture(dir.path(), "wrong-artifact.json", body);
    let limit = (body.len() - 1) as u64;
    let error = read_summary_with_limit(&path, limit)
        .expect_err("a file over the cap must be refused, not parsed");
    let message = error.to_string();
    assert!(message.contains("wrong-artifact.json"), "{message}");
    assert!(message.contains("artifact is"), "{message}");
    assert!(message.contains("profile_export_aiperf.json"), "{message}");
    assert!(message.contains("run directory"), "{message}");
    assert!(
        message.contains(&format!("{} bytes", body.len())),
        "{message}"
    );
    assert!(
        message.contains(&format!("{limit}-byte limit")),
        "{message}"
    );
}

/// Exercise the production limit rather than only a tiny-limit reader seam.
#[test]
fn read_summary_production_limit_refuses_a_sparse_oversized_file() {
    assert_eq!(crate::MAX_SUMMARY_EXPORT_BYTES, 128 * 1024 * 1024);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("profile_export_aiperf.json");
    std::fs::File::create(&path)
        .unwrap()
        .set_len(crate::MAX_SUMMARY_EXPORT_BYTES + 1)
        .unwrap();
    let error = read_summary(&path).expect_err("production summary limit must be wired");
    let message = error.to_string();
    assert!(message.contains("134217729 bytes"), "{message}");
    assert!(message.contains("134217728-byte limit"), "{message}");
}

/// The config allowance is additive to the summary envelope, not its total cap.
#[test]
fn read_summary_accepts_a_near_ceiling_inline_config_plus_metrics() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("profile_export_aiperf.json");
    let mut file = std::fs::File::create(&path).unwrap();
    let config_limit =
        aiperf_core::model::report::export_config::PROJECTED_CONFIG_LIMITS.max_bytes as u64;
    file.write_all(br#"{"input_config":{"datasets":[{"records":[{"text":""#)
        .unwrap();
    std::io::copy(
        &mut std::io::Read::take(std::io::repeat(b'a'), config_limit - 128),
        &mut file,
    )
    .unwrap();
    file.write_all(br#""}]}]},"#).unwrap();
    file.write_all(br#""request_throughput":{"unit":"requests/sec","avg":100.0},"padding":""#)
        .unwrap();
    file.write_all(&[b'b'; 512]).unwrap();
    file.write_all(br#""}"#).unwrap();
    drop(file);
    assert!(std::fs::metadata(&path).unwrap().len() > config_limit);
    let summary = read_summary(&path).expect("the config allowance leaves room for metrics");
    assert_eq!(summary["request_throughput"]["avg"], 100.0);
}

/// The workflow a regular-file-only reader would refuse: `aiperf compare
/// <(cmd) <(cmd)` hands the command a FIFO. A summary export must still be read
/// from one, because the cap — not the file type — is what bounds memory.
#[cfg(unix)]
#[test]
fn read_summary_accepts_a_fifo() {
    let dir = tempfile::tempdir().unwrap();
    let fifo = dir.path().join("summary.fifo");
    let name = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
    assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
    let writer_path = fifo.clone();
    let writer = std::thread::spawn(move || {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .open(&writer_path)
            .unwrap();
        file.write_all(summary_a().as_bytes()).unwrap();
    });
    let summary = read_summary(&fifo).expect("a FIFO summary export must be read");
    let stats = collect_stats(&summary, "avg");
    assert!((stats["request_throughput"].value.unwrap() - 100.0).abs() < 1e-9);
    writer.join().unwrap();
}

#[test]
fn missing_result_file_is_an_error_from_function_and_command() {
    let missing = tempfile::tempdir().unwrap().path().join("missing.json");
    let args = vec![missing.display().to_string(), missing.display().to_string()];

    let error = super::run(&args).expect_err("missing input must fail");
    assert!(error.to_string().contains("Result file not found"));

    let mut command = vec!["compare".to_owned()];
    command.extend(args);
    let error = crate::dispatch::run(&command).expect_err("compare command must fail");
    assert!(error.to_string().contains("Result file not found"));
}

/// A present-but-non-finite stat is JSON `null` in a real export
/// (`genai_perf.rs`: "Present non-finite values are JSON null … absent values
/// remain omitted"). `compare` must report the metric as unavailable, not
/// silently pretend it is absent: the artifact says the metric exists.
#[test]
fn a_present_but_non_finite_stat_is_reported_not_silently_dropped() {
    let dir = tempfile::tempdir().unwrap();
    let a = write_fixture(
        dir.path(),
        "a.json",
        r#"{
            "request_throughput": {"unit": "requests/sec", "avg": 100.0},
            "request_latency": {"unit": "ms", "avg": null}
        }"#,
    );
    let b = write_fixture(
        dir.path(),
        "b.json",
        r#"{
            "request_throughput": {"unit": "requests/sec", "avg": 120.0},
            "request_latency": {"unit": "ms", "avg": 60.0}
        }"#,
    );

    let summary_a = read_summary(&a).unwrap();
    let summary_b = read_summary(&b).unwrap();
    let left = collect_stats(&summary_a, "avg");
    let right = collect_stats(&summary_b, "avg");
    assert!(
        left.contains_key("request_latency"),
        "a null stat is present, not absent"
    );
    assert_eq!(left["request_latency"].value, None);

    let row = Comparison::new(
        "request_latency".to_owned(),
        "ms".to_owned(),
        "ms",
        left["request_latency"].value,
        right["request_latency"].value,
        RowPolicy {
            stat: "avg",
            direction: Some(aiperf_core::model::metrics::PlotMetricDirection::SmallerIsBetter),
            workload: WorkloadEquivalence::Equivalent,
            run: RunAdmissibility::Admissible,
        },
    );
    assert_eq!(row.verdict, Verdict::Unavailable);
    assert_eq!(row.verdict.label(), "unavailable");
    assert_eq!(row.delta, None, "no delta can be derived from a null stat");
    assert_eq!(row.percent, None);

    // The command still succeeds and does not drop the metric.
    assert_eq!(
        super::run(&[a.display().to_string(), b.display().to_string()]).unwrap(),
        0
    );
}

/// The companion boundary: a metric that does not carry the selected stat key
/// at all (e.g. a derived metric under `--stat p99`) is genuinely absent for
/// that stat and stays skipped. Only a *present* null is reported.
#[test]
fn a_metric_without_the_selected_stat_key_is_still_skipped() {
    let summary: serde_json::Value = serde_json::from_str(
        r#"{
            "request_throughput": {"unit": "requests/sec", "avg": 100.0},
            "request_latency": {"unit": "ms", "avg": 50.0, "p99": null}
        }"#,
    )
    .unwrap();

    let p99 = collect_stats(&summary, "p99");
    assert!(
        !p99.contains_key("request_throughput"),
        "an absent stat key is still a skip"
    );
    assert!(
        p99.contains_key("request_latency"),
        "a present null stat is reported"
    );
    assert_eq!(p99["request_latency"].value, None);
}

/// Two files that declare different units for the same metric are not on a
/// common scale. Computing a delta across them yields a meaningless number
/// (50 ms against 0.05 s reads as a 99.9% improvement), so the row must be
/// marked and the derived columns withheld rather than printed as a verdict.
#[test]
fn a_unit_mismatch_withholds_the_delta_and_verdict() {
    use aiperf_core::model::metrics::PlotMetricDirection::SmallerIsBetter;

    let mismatched = Comparison::new(
        "request_latency".to_owned(),
        "s".to_owned(),
        "ms",
        Some(0.05),
        Some(60.0),
        RowPolicy {
            stat: "avg",
            direction: Some(SmallerIsBetter),
            workload: WorkloadEquivalence::Equivalent,
            run: RunAdmissibility::Admissible,
        },
    );
    assert_eq!(mismatched.verdict, Verdict::UnitMismatch);
    assert_eq!(mismatched.verdict.label(), "unit mismatch");
    assert_eq!(mismatched.delta, None);
    assert_eq!(mismatched.percent, None);
    // Both values are still reported so the user can see the disagreement.
    assert_eq!(mismatched.left, Some(0.05));
    assert_eq!(mismatched.right, Some(60.0));

    // Matching units keep the normal direction-aware comparison.
    let matched = Comparison::new(
        "request_latency".to_owned(),
        "ms".to_owned(),
        "ms",
        Some(50.0),
        Some(60.0),
        RowPolicy {
            stat: "avg",
            direction: Some(SmallerIsBetter),
            workload: WorkloadEquivalence::Equivalent,
            run: RunAdmissibility::Admissible,
        },
    );
    assert_eq!(matched.verdict, Verdict::Worse);
    assert_eq!(matched.delta, Some(10.0));
    assert_eq!(matched.percent, Some(20.0));
    // A matched row renders its single shared unit, not `ms / ms`.
    assert_eq!(matched.unit_cell(), "ms");
    // A mismatched row keeps B's unit and renders both, in A/B column order.
    assert_eq!(mismatched.right_unit, "ms");
    assert_eq!(mismatched.unit_cell(), "s / ms");
}

// ---------------------------------------------------------------------------
// Rendered-row assertions
//
// The tests above assert the *model*: verdicts, withheld columns, retained
// units. A model that is right but a row that is missing, or mislabelled, is
// still a wrong reading for the user — so these assert the table the command
// actually prints. They drive `run_into`, the same entry point `run` uses, so a
// change that drops or mislabels a row on the way out fails here rather than
// passing on an exit code.
// ---------------------------------------------------------------------------

/// Run the command against two fixture bodies and return the rendered table.
fn render_command(a: &str, b: &str) -> String {
    render_command_with(a, b, None)
}

/// [`render_command`] with an explicit `--stat`.
fn render_command_with(a: &str, b: &str, stat: Option<&str>) -> String {
    let dir = tempfile::tempdir().unwrap();
    render_command_with_in(dir.path(), a, b, stat, false)
}

/// [`render_command`] with the policy's decision forced on — what `run` passes
/// when the shared color policy says this stream may carry SGR. Off a tty that
/// happens only under `CLICOLOR_FORCE`, so a sink buffer is the only way to
/// assert the colored bytes without a PTY.
fn render_command_colored(dir: &Path, a: &str, b: &str) -> String {
    render_command_with_in(dir, a, b, None, true)
}

/// Run the command against fixtures in `dir` with an explicit color decision.
fn render_command_with_in(dir: &Path, a: &str, b: &str, stat: Option<&str>, color: bool) -> String {
    let file_a = write_fixture(dir, "a.json", a);
    let file_b = write_fixture(dir, "b.json", b);
    let mut args = vec![file_a.display().to_string(), file_b.display().to_string()];
    if let Some(stat) = stat {
        args.push("--stat".to_owned());
        args.push(stat.to_owned());
    }
    let mut out = Vec::new();
    // Pass the policy decision explicitly: the bytes must not depend on the
    // test environment, where `CLICOLOR_FORCE` would otherwise style a tty.
    super::run_into(&args, &mut out, color).expect("compare succeeds");
    String::from_utf8(out).expect("table output is UTF-8")
}

/// [`render_command`] with both sides declaring the same workload, which is the
/// positive evidence the performance verdict requires. Tests that assert a
/// real `better`/`worse` verdict use this; tests that assert withholding use
/// [`render_command`] with a workload that is missing or disagreeing.
fn render_with_matching_workload(a_body: &str, b_body: &str) -> String {
    render_command(
        &format!("{{{a_body}, {MATCHING_WORKLOAD}}}"),
        &format!("{{{b_body}, {MATCHING_WORKLOAD}}}"),
    )
}

/// The rendered data rows, exactly as printed: the bordered lines with the
/// header row (always first) dropped. The `A:`/`B:` path lines and the border
/// separators do not start with the row glyph, so they are excluded.
fn data_rows(rendered: &str) -> Vec<String> {
    let mut rows: Vec<String> = rendered
        .lines()
        .filter(|line| line.starts_with('│'))
        .map(str::to_owned)
        .collect();
    if !rows.is_empty() {
        rows.remove(0);
    }
    rows
}

/// One rendered row's cells, trimmed. Column padding depends on the table's
/// other rows, so the assertion is on every cell's *content* and order — the
/// exact row, without pinning cosmetic width. The `UTF8_FULL_CONDENSED` preset
/// draws the outer border with `│` and the inner column separators with `┆`.
fn cells(row: &str) -> Vec<&str> {
    row.trim_matches('│').split('┆').map(str::trim).collect()
}

/// Control: a finite, unit-matched row renders exactly as it did before both
/// units were retained — one unit cell, a real delta, a direction-aware
/// verdict. The matched path of `unit_cell` returns the same string the cell
/// carried before, so this row is byte-identical.
#[test]
fn rendered_matched_row_is_unchanged() {
    let rendered = render_with_matching_workload(
        r#""request_latency": {"unit": "ms", "avg": 50.0}"#,
        r#""request_latency": {"unit": "ms", "avg": 60.0}"#,
    );
    let rows = data_rows(&rendered);
    assert_eq!(
        rows.len(),
        1,
        "one shared metric renders one row:\n{rendered}"
    );
    assert_eq!(
        cells(&rows[0]),
        [
            "request_latency",
            "ms",
            "50",
            "60",
            "+10",
            "+20.00%",
            "worse"
        ],
        "matched-unit row:\n{rendered}"
    );
}

/// A finite pair whose ratio overflows `f64` must not print `+inf%`. The delta
/// is a real finite number and stays; the *change* is not representable, so it
/// is withheld with the same `-` marker every other unavailable cell uses
/// rather than rendered as a measurement.
#[test]
fn rendered_percentage_overflow_is_withheld_not_printed_as_infinity() {
    let rendered = render_with_matching_workload(
        r#""request_latency": {"unit": "ms", "avg": 1e-300}"#,
        r#""request_latency": {"unit": "ms", "avg": 1e10}"#,
    );
    let rows = data_rows(&rendered);
    // Scoped to the data rows: the `A:`/`B:` path lines above the table carry a
    // temp-dir name, and a `TMPDIR` containing `inf` would fail a whole-output
    // scan without any rendering defect.
    assert!(
        rows.iter().all(|row| !row.contains("inf")),
        "a finite pair must not render a non-finite percentage:\n{rendered}"
    );
    assert_eq!(
        rows.len(),
        1,
        "one shared metric renders one row:\n{rendered}"
    );
    assert_eq!(
        cells(&rows[0]),
        [
            "request_latency",
            "ms",
            "0.0000",
            "10000000000",
            "+10000000000",
            "-",
            "worse"
        ],
        "overflowing change must be withheld:\n{rendered}"
    );
}

/// The second overflow path: `right - left` of two finite opposite-sign
/// extremes is `+inf`. The delta magnitude is not representable, so the Delta
/// cell is withheld with the same `-` marker as every other unavailable cell
/// instead of printing `+inf`. Both inputs stay finite and are still rendered —
/// this is not the `null`/unavailable path. The change *is* representable and
/// must be printed from the ratio form, and the verdict must keep reading the
/// exact sign of the overflowed delta.
#[test]
fn rendered_delta_overflow_is_withheld_not_printed_as_infinity() {
    let rendered = render_with_matching_workload(
        r#""request_latency": {"unit": "ms", "avg": -1e308}"#,
        r#""request_latency": {"unit": "ms", "avg": 1e308}"#,
    );
    let rows = data_rows(&rendered);
    assert!(
        rows.iter().all(|row| !row.contains("inf")),
        "a finite pair must not render a non-finite delta:\n{rendered}"
    );
    assert_eq!(
        rows.len(),
        1,
        "one shared metric renders one row:\n{rendered}"
    );
    let row = cells(&rows[0]);
    assert_ne!(row[2], "-", "A is finite and must render:\n{rendered}");
    assert_ne!(row[3], "-", "B is finite and must render:\n{rendered}");
    assert_eq!(
        row[4], "-",
        "overflowing delta must be withheld:\n{rendered}"
    );
    assert_eq!(
        row[5], "+200.00%",
        "the change is representable and must not be withheld:\n{rendered}"
    );
    assert_eq!(
        row[6], "worse",
        "the overflowed delta still carries an exact sign:\n{rendered}"
    );
}

/// The same overflow with the operands reversed yields `-inf`; it must be
/// withheld identically, so the guard is on finiteness and not on one sign, and
/// the verdict must flip with the sign.
#[test]
fn rendered_negative_delta_overflow_is_withheld_not_printed_as_infinity() {
    let rendered = render_with_matching_workload(
        r#""request_latency": {"unit": "ms", "avg": 1e308}"#,
        r#""request_latency": {"unit": "ms", "avg": -1e308}"#,
    );
    let rows = data_rows(&rendered);
    assert!(
        rows.iter().all(|row| !row.contains("inf")),
        "a finite pair must not render a non-finite delta:\n{rendered}"
    );
    assert_eq!(
        rows.len(),
        1,
        "one shared metric renders one row:\n{rendered}"
    );
    let row = cells(&rows[0]);
    assert_eq!(
        row[4], "-",
        "negative overflowing delta must be withheld:\n{rendered}"
    );
    assert_eq!(
        row[5], "-200.00%",
        "the change is representable and must not be withheld:\n{rendered}"
    );
    assert_eq!(
        row[6], "better",
        "the negative overflowed delta is a real improvement here:\n{rendered}"
    );
}

/// The producer pins that the overflowed delta is *retained*, not dropped: the
/// rendered table cannot tell `Some(±inf)` from `None` (both render `-`), so the
/// design claim "the delta is kept so the verdict keeps an honest direction" is
/// only observable here. A producer change to `(None, None,
/// Verdict::Unavailable)` — or to a `NaN` delta, which classifies `Worse` on a
/// `smaller_is_better` tag without an honest sign — fails this test while every
/// rendered-row assertion still passes.
#[test]
fn overflowing_delta_is_retained_with_an_exact_sign() {
    let directions = direction_by_tag();
    let latency = directions.get("request_latency").copied();
    let throughput = directions.get("request_throughput").copied();

    // -1e308 -> 1e308: the subtraction overflows, the sign does not.
    let worse = Comparison::new(
        "request_latency".to_owned(),
        "ms".to_owned(),
        "ms",
        Some(-1e308),
        Some(1e308),
        RowPolicy {
            stat: "avg",
            direction: latency,
            workload: WorkloadEquivalence::Equivalent,
            run: RunAdmissibility::Admissible,
        },
    );
    assert_eq!(worse.delta, Some(f64::INFINITY));
    assert_eq!(worse.verdict, Verdict::Worse);
    // The change is representable even though the delta is not.
    assert_eq!(worse.percent, Some(200.0));

    // The same delta on a `larger_is_better` metric is an improvement.
    let better = Comparison::new(
        "request_throughput".to_owned(),
        "requests/sec".to_owned(),
        "requests/sec",
        Some(-1e308),
        Some(1e308),
        RowPolicy {
            stat: "avg",
            direction: throughput,
            workload: WorkloadEquivalence::Equivalent,
            run: RunAdmissibility::Admissible,
        },
    );
    assert_eq!(better.delta, Some(f64::INFINITY));
    assert_eq!(better.verdict, Verdict::Better);
    assert_eq!(better.percent, Some(200.0));

    // Reversed operands overflow the other way and classify the other way.
    let reversed = Comparison::new(
        "request_latency".to_owned(),
        "ms".to_owned(),
        "ms",
        Some(1e308),
        Some(-1e308),
        RowPolicy {
            stat: "avg",
            direction: latency,
            workload: WorkloadEquivalence::Equivalent,
            run: RunAdmissibility::Admissible,
        },
    );
    assert_eq!(reversed.delta, Some(f64::NEG_INFINITY));
    assert_eq!(reversed.verdict, Verdict::Better);
    assert_eq!(reversed.percent, Some(-200.0));
}

/// The producer keeps an unrepresentable percentage as computed; the renderer's
/// single finiteness guard withholds it. The two halves are pinned together so
/// the guard cannot be deleted (the `fmt_change` assertion fails) and a producer
/// filter cannot quietly return (the `Some(INFINITY)` assertion fails, which is
/// invisible from the rendered table).
#[test]
fn unrepresentable_percentage_is_kept_for_the_renderer_to_withhold() {
    let directions = direction_by_tag();
    let row = Comparison::new(
        "request_latency".to_owned(),
        "ms".to_owned(),
        "ms",
        Some(1e-300),
        Some(1e10),
        RowPolicy {
            stat: "avg",
            direction: directions.get("request_latency").copied(),
            workload: WorkloadEquivalence::Equivalent,
            run: RunAdmissibility::Admissible,
        },
    );
    assert_eq!(row.delta, Some(1e10), "the delta itself is finite");
    assert_eq!(row.percent, Some(f64::INFINITY), "no producer filter");
    assert_eq!(fmt_change(row.percent), "-", "the renderer withholds it");
    assert_eq!(row.verdict, Verdict::Worse);
}

/// The render boundary is the single point every numeric cell passes through, so
/// each of the three cell formatters is pinned directly: all three must withhold
/// a non-finite value, and all three must leave the finite rendering untouched.
/// Before this test only the delta path was exercised, through the table.
#[test]
fn render_guard_withholds_every_non_finite_numeric_cell() {
    for non_finite in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert_eq!(fmt_value(Some(non_finite)), "-");
        assert_eq!(fmt_delta(Some(non_finite)), "-");
        assert_eq!(fmt_change(Some(non_finite)), "-");
    }
    // The unavailable path is unchanged.
    assert_eq!(fmt_value(None), "-");
    assert_eq!(fmt_delta(None), "-");
    assert_eq!(fmt_change(None), "-");
    // ... and so is every finite rendering.
    assert_eq!(fmt_value(Some(2.5)), "2.5000");
    assert_eq!(fmt_delta(Some(10.0)), "+10");
    assert_eq!(fmt_change(Some(20.0)), "+20.00%");
    assert_eq!(fmt_change(Some(-20.0)), "-20.00%");
}

/// A present-but-non-finite stat (JSON `null`) must render as its own row,
/// labelled unavailable, alongside the finite metric. A second finite metric is
/// present on purpose: without it, dropping the unavailable row would leave the
/// table empty and the command would fail for an unrelated reason. With it,
/// dropping the row silently removes exactly one line and this assertion is the
/// only thing that notices.
#[test]
fn rendered_null_stat_row_is_present_and_labelled_unavailable() {
    let rendered = render_with_matching_workload(
        r#""request_latency": {"unit": "ms", "avg": null},
            "request_throughput": {"unit": "requests/sec", "avg": 100.0}"#,
        r#""request_latency": {"unit": "ms", "avg": 60.0},
            "request_throughput": {"unit": "requests/sec", "avg": 120.0}"#,
    );
    let rows = data_rows(&rendered);
    assert_eq!(
        rows.len(),
        2,
        "the null-stat metric must keep its row:\n{rendered}"
    );
    assert_eq!(
        cells(&rows[0]),
        ["request_latency", "ms", "-", "60", "-", "-", "unavailable"],
        "null-stat row:\n{rendered}"
    );
    assert_eq!(
        cells(&rows[1]),
        [
            "request_throughput",
            "requests/sec",
            "100",
            "120",
            "+20",
            "+20.00%",
            "better"
        ],
        "finite row beside the null-stat row:\n{rendered}"
    );
}

/// The companion boundary: a metric that does not carry the selected stat key
/// at all is genuinely absent for that stat and gets no row, while a metric
/// that does carry it still renders.
#[test]
fn rendered_absent_stat_row_is_skipped() {
    let rendered = render_command_with(
        &format!(
            r#"{{"request_latency": {{"unit": "ms", "avg": 50.0}},
                "request_throughput": {{"unit": "requests/sec", "avg": 100.0, "p99": 120.0}},
                {MATCHING_WORKLOAD}}}"#
        ),
        &format!(
            r#"{{"request_latency": {{"unit": "ms", "avg": 60.0, "p99": 70.0}},
                "request_throughput": {{"unit": "requests/sec", "avg": 110.0, "p99": 130.0}},
                {MATCHING_WORKLOAD}}}"#
        ),
        Some("p99"),
    );
    let rows = data_rows(&rendered);
    assert_eq!(
        rows.len(),
        1,
        "the metric without a p99 key must not render:\n{rendered}"
    );
    assert_eq!(
        cells(&rows[0]),
        [
            "request_throughput",
            "requests/sec",
            "120",
            "130",
            "+10",
            "+8.33%",
            "better"
        ],
        "absent-stat row:\n{rendered}"
    );
    // The metric gets no row, but it is named in the disclosure rather than
    // silently dropped: A carries `request_latency` without `p99`.
    assert!(
        rendered.contains(
            "Not compared: shared metrics lacking the \"p99\" stat in A: request_latency."
        ),
        "an absent stat key is a skip from the table, disclosed by name:\n{rendered}"
    );
    assert!(
        !rendered.contains("in B:"),
        "B carries p99 for both metrics:\n{rendered}"
    );
}

/// A mismatched-unit row must show both original units. Rendering `0.05` and
/// `60` under a single `s` column is the original defect with the arithmetic
/// removed: the reader concludes B is 1200x larger. The unit cell carries both
/// units in A/B column order, so each value stays under its own unit.
#[test]
fn rendered_unit_mismatch_row_shows_both_units() {
    let rendered = render_command(
        r#"{"request_latency": {"unit": "s", "avg": 0.05}}"#,
        r#"{"request_latency": {"unit": "ms", "avg": 60.0}}"#,
    );
    let rows = data_rows(&rendered);
    assert_eq!(
        rows.len(),
        1,
        "a unit mismatch must not drop the row:\n{rendered}"
    );
    assert_eq!(
        cells(&rows[0]),
        [
            "request_latency",
            "s / ms",
            "0.0500",
            "60",
            "-",
            "-",
            "unit mismatch"
        ],
        "mismatched-unit row must label each value with its own unit:\n{rendered}"
    );
    // Stated directly: both original units are visible, in A/B order.
    assert!(
        rendered.contains("s / ms"),
        "both original units must remain visible:\n{rendered}"
    );
    // And the withheld derived columns stay withheld.
    assert!(
        !rendered.contains('%'),
        "no percent change across mismatched units:\n{rendered}"
    );
}

// ---------------------------------------------------------------------------
// Workload-equivalence guarantee
//
// A better/worse verdict claims the *system* did better or worse on the *same
// work*. These tests pin the guarantee: the verdict is withheld whenever the
// two runs' workload shape is not established as equivalent, and it survives
// when it is. `NEUTRAL_COMPARISON_TAGS` is not the mechanism — the gate is a
// property of the pair of runs, so a workload signal the catalog has never
// heard of cannot slip past it.
// ---------------------------------------------------------------------------

/// The retrospective scenario, rendered through the command: run B serves
/// eight times as many images per request, so its 4x latency is more work, not
/// a regression. The image row was already neutral; the latency row must be
/// withheld too — it must not print "worse (+300%)".
///
/// Every directional row is asserted, not just latency. The gate lives in the
/// pair-level policy that each row consults, so a regression that wired it into
/// one row's classification (or into one verdict direction) would leave the
/// others reporting a performance verdict — a partial regression a
/// latency-only assertion cannot see. `request_latency` is
/// `smaller_is_better` and `request_throughput` is `larger_is_better`, so both
/// polarities are covered.
#[test]
fn rendered_workload_mismatch_withholds_the_performance_verdict() {
    let rendered = render_command(
        r#"{"num_images": {"unit": "images", "avg": 1.0, "std": 0.0},
            "request_latency": {"unit": "ms", "avg": 100.0},
            "request_throughput": {"unit": "requests/sec", "avg": 100.0}}"#,
        r#"{"num_images": {"unit": "images", "avg": 8.0, "std": 0.0},
            "request_latency": {"unit": "ms", "avg": 400.0},
            "request_throughput": {"unit": "requests/sec", "avg": 120.0}}"#,
    );
    let rows = data_rows(&rendered);
    // The exact rendered row for every metric: tag, unit, A, B, delta, change,
    // verdict. `num_images` keeps its neutral (empty) verdict; both directional
    // rows must be withheld.
    for expected in [
        ["num_images", "images", "1", "8", "+7", "+700.00%", ""],
        [
            "request_latency",
            "ms",
            "100",
            "400",
            "+300",
            "+300.00%",
            "workload mismatch",
        ],
        [
            "request_throughput",
            "requests/sec",
            "100",
            "120",
            "+20",
            "+20.00%",
            "workload mismatch",
        ],
    ] {
        let row = rows
            .iter()
            .find(|row| cells(row)[0] == expected[0])
            .unwrap_or_else(|| panic!("{} keeps its row:\n{rendered}", expected[0]));
        assert_eq!(
            cells(row),
            expected,
            "{} across different workloads must be withheld:\n{rendered}",
            expected[0]
        );
    }
    assert!(
        !rendered.contains("worse") && !rendered.contains("better"),
        "no row may report a performance verdict:\n{rendered}"
    );
}

/// `input_sequence_length` is `larger_is_better` in the catalog, but a larger
/// input is more work, not a better run. It carries no preferred direction, so
/// the catalog direction never surfaces as a verdict — whether the workload
/// gate is established or not.
#[test]
fn input_sequence_length_is_workload_shape_not_a_performance_win() {
    // No declared workload: the gate is `Unknown`, and the neutral direction
    // still leaves the row without a quality verdict.
    let rendered = render_command(
        r#"{"input_sequence_length": {"unit": "token", "avg": 100.0}}"#,
        r#"{"input_sequence_length": {"unit": "token", "avg": 200.0}}"#,
    );
    let rows = data_rows(&rendered);
    assert_eq!(
        cells(&rows[0]),
        [
            "input_sequence_length",
            "token",
            "100",
            "200",
            "+100",
            "+100.00%",
            ""
        ],
        "a larger input is not a performance win:\n{rendered}"
    );
    assert!(
        !rendered.contains("better"),
        "the catalog's larger-is-better direction must not surface:\n{rendered}"
    );

    // With the workload established, the row still carries no verdict: the
    // neutral direction is independent of the gate.
    let rendered = render_with_matching_workload(
        r#""input_sequence_length": {"unit": "token", "avg": 100.0}"#,
        r#""input_sequence_length": {"unit": "token", "avg": 200.0}"#,
    );
    assert_eq!(
        cells(&data_rows(&rendered)[0])[6],
        "",
        "a declared, matching workload must not turn a larger input into a win:\n{rendered}"
    );
}

/// Positive control: when both runs declare the same workload, the verdict is
/// admissible and the gate adds nothing. This is the boundary that stops the
/// guarantee from neutralizing the whole command.
#[test]
fn matching_declared_workload_admits_the_performance_verdict() {
    let rendered = render_with_matching_workload(
        r#""request_latency": {"unit": "ms", "avg": 50.0}"#,
        r#""request_latency": {"unit": "ms", "avg": 60.0}"#,
    );
    assert_eq!(
        cells(&data_rows(&rendered)[0])[6],
        "worse",
        "equal workloads keep the direction-aware verdict:\n{rendered}"
    );
    assert!(
        !rendered.contains("withheld"),
        "no withholding note when equivalence is established:\n{rendered}"
    );
}

/// Two runs that declare different workloads did different work, whatever the
/// numbers say.
#[test]
fn differing_declared_workload_withholds_the_performance_verdict() {
    let rendered = render_command(
        r#"{"request_latency": {"unit": "ms", "avg": 50.0},
            "input_config": {"datasets": [{"type": "synthetic", "prompts": {"isl": {"mean": 100.0}}}]}}"#,
        r#"{"request_latency": {"unit": "ms", "avg": 60.0},
            "input_config": {"datasets": [{"type": "synthetic", "prompts": {"isl": {"mean": 4000.0}}}]}}"#,
    );
    assert_eq!(
        cells(&data_rows(&rendered)[0])[6],
        "workload mismatch",
        "different declared workloads must withhold:\n{rendered}"
    );
}

/// A summary that declares no workload cannot establish equivalence, so its
/// performance verdicts are withheld rather than assumed. The note says why.
#[test]
fn missing_workload_declaration_withholds_the_performance_verdict() {
    let rendered = render_command(
        r#"{"request_latency": {"unit": "ms", "avg": 50.0}}"#,
        r#"{"request_latency": {"unit": "ms", "avg": 60.0}}"#,
    );
    assert_eq!(
        cells(&data_rows(&rendered)[0])[6],
        "workload unknown",
        "missing workload metadata must withhold:\n{rendered}"
    );
    assert!(
        rendered.contains("cannot be established as equivalent"),
        "the report must explain the withholding:\n{rendered}"
    );
}

/// `workload_equivalence` fails closed: only positive, agreeing evidence is
/// `Equivalent`.
#[test]
fn workload_equivalence_fails_closed() {
    fn shape(summary: &serde_json::Value) -> WorkloadShape<'_> {
        WorkloadShape::from_summary(summary)
    }
    let declared = |isl: f64| {
        serde_json::json!({
            "input_config": {"datasets": [{"type": "synthetic", "prompts": {"isl": {"mean": isl}}}]}
        })
    };

    // Same declaration, no observed shape metrics.
    assert_eq!(
        workload_equivalence(&shape(&declared(550.0)), &shape(&declared(550.0))),
        WorkloadEquivalence::Equivalent
    );
    // Different declaration.
    assert_eq!(
        workload_equivalence(&shape(&declared(550.0)), &shape(&declared(1024.0))),
        WorkloadEquivalence::Mismatch
    );
    // Key order inside the declaration is not a workload difference.
    let ordered: serde_json::Value = serde_json::from_str(
        r#"{"input_config":{"datasets":[{"type":"synthetic","prompts":{"isl":{"mean":550.0}}}]}}"#,
    )
    .unwrap();
    let reordered: serde_json::Value = serde_json::from_str(
        r#"{"input_config":{"datasets":[{"prompts":{"isl":{"mean":550.0}},"type":"synthetic"}]}}"#,
    )
    .unwrap();
    assert_eq!(
        workload_equivalence(&shape(&ordered), &shape(&reordered)),
        WorkloadEquivalence::Equivalent
    );
    // No declaration at all.
    let bare = serde_json::json!({"request_latency": {"unit": "ms", "avg": 50.0}});
    assert_eq!(
        workload_equivalence(&shape(&bare), &shape(&bare)),
        WorkloadEquivalence::Unknown
    );
    // Observed shape disagrees even though neither declares a workload.
    let one = serde_json::json!({"num_images": {"unit": "images", "avg": 1.0, "std": 0.0}});
    let eight = serde_json::json!({"num_images": {"unit": "images", "avg": 8.0, "std": 0.0}});
    assert_eq!(
        workload_equivalence(&shape(&one), &shape(&eight)),
        WorkloadEquivalence::Mismatch
    );
    // Reported by one side only: equivalence cannot be established.
    assert_eq!(
        workload_equivalence(&shape(&one), &shape(&serde_json::json!({}))),
        WorkloadEquivalence::Unknown
    );
    // A present-but-non-finite shape stat establishes nothing.
    let null_stat = serde_json::json!({"num_images": {"unit": "images", "avg": null}});
    assert_eq!(
        workload_equivalence(&shape(&one), &shape(&null_stat)),
        WorkloadEquivalence::Unknown
    );
}

/// Identical nonzero-variance distributions can yield different per-run means.
/// Neither exact equality nor an arbitrary tolerance should turn that sampling
/// noise into a positive different-work claim (or an equivalence assertion).
#[test]
fn noisy_observed_means_remain_unknown_not_mismatched() {
    for dispersion in [
        serde_json::json!(0.8),
        serde_json::Value::Null,
        serde_json::json!(0.0),
    ] {
        let summary = |mean, latency| {
            serde_json::json!({
                "input_config": {"datasets": [{"type": "synthetic", "audio": {
                    "length": {"mean": 2.0, "stddev": 0.8}
                }}]},
                "audio_duration": {"unit": "s", "avg": mean, "std": dispersion},
                "request_latency": {"unit": "ms", "avg": latency}
            })
        };
        let left = summary(2.001, 100.0);
        let right = summary(2.002, 110.0);
        assert_eq!(
            workload_equivalence(
                &WorkloadShape::from_summary(&left),
                &WorkloadShape::from_summary(&right)
            ),
            WorkloadEquivalence::Unknown
        );
        let rendered = render_command(&left.to_string(), &right.to_string());
        assert!(rendered.contains("workload unknown"), "{rendered}");
        assert!(!rendered.contains("did different work"), "{rendered}");
    }
}

/// A file-backed declaration names a path, not the bytes behind it. The same
/// relative path can resolve to different files, and a file can change between
/// runs, so equal path-only declarations do not establish equal work: they are
/// `Unknown` — withheld, never admitted.
#[test]
fn file_backed_declaration_requires_content_identity() {
    fn shape(summary: &serde_json::Value) -> WorkloadShape<'_> {
        WorkloadShape::from_summary(summary)
    }
    let file = |extra: serde_json::Value| {
        let mut dataset =
            serde_json::json!({"name": "main", "type": "file", "path": "prompts.jsonl"});
        dataset
            .as_object_mut()
            .expect("dataset object")
            .extend(extra.as_object().expect("extra object").clone());
        serde_json::json!({"input_config": {"datasets": [dataset]}})
    };

    // Path-only on both sides: the declarations compare equal, but they say
    // nothing about the content that was loaded.
    assert_eq!(
        workload_equivalence(
            &shape(&file(serde_json::json!({}))),
            &shape(&file(serde_json::json!({})))
        ),
        WorkloadEquivalence::Unknown
    );
    // There is no exported digest contract. Neither speculative field names
    // nor counts/sizes bind content, even when nonempty and equal.
    for extra in [
        serde_json::json!({"sha256": "a".repeat(64)}),
        serde_json::json!({"entries": 1000}),
        serde_json::json!({"row_count": 1000, "size_bytes": 2048}),
        serde_json::json!({"sha256": "", "entries": 0, "records": []}),
    ] {
        let summary = file(extra);
        assert_eq!(
            workload_equivalence(&shape(&summary), &shape(&summary)),
            WorkloadEquivalence::Unknown
        );
    }
    // Different request-count backfills do not prove different file content.
    assert_eq!(
        workload_equivalence(
            &shape(&file(serde_json::json!({"entries": 1000}))),
            &shape(&file(serde_json::json!({"entries": 2000})))
        ),
        WorkloadEquivalence::Unknown
    );
    // Inline records are the content itself.
    let inline = |records: serde_json::Value| {
        serde_json::json!({"input_config": {"datasets": [
            {"type": "file", "records": records}
        ]}})
    };
    assert_eq!(
        workload_equivalence(
            &shape(&inline(serde_json::json!([{"prompt": "short"}]))),
            &shape(&inline(serde_json::json!([{"prompt": "short"}])))
        ),
        WorkloadEquivalence::Equivalent
    );
    assert_eq!(
        workload_equivalence(
            &shape(&inline(serde_json::json!([{"prompt": "short"}]))),
            &shape(&inline(
                serde_json::json!([{"prompt": "a much longer prompt"}])
            ))
        ),
        WorkloadEquivalence::Mismatch
    );
    // A non-file dataset is fully stated by its declaration.
    let synthetic = serde_json::json!({"input_config": {"datasets": [
        {"type": "synthetic", "prompts": {"isl": {"mean": 550.0}}}
    ]}});
    assert_eq!(
        workload_equivalence(&shape(&synthetic), &shape(&synthetic)),
        WorkloadEquivalence::Equivalent
    );
}

/// The concrete scenario behind the content requirement: both runs declare the
/// same file-backed dataset by path only, the file's content changed between
/// them, and neither reports an image/audio metric. The declarations compare
/// equal, so a path-only gate printed the 4x latency as "worse"; a path is not
/// evidence that the same bytes were loaded.
#[test]
fn path_only_file_dataset_withholds_the_performance_verdict() {
    let declaration = r#""input_config": {"datasets": [{"name": "main", "type": "file", "path": "prompts.jsonl"}]}"#;
    let rendered = render_command(
        &format!(r#"{{"request_latency": {{"unit": "ms", "avg": 100.0}}, {declaration}}}"#),
        &format!(r#"{{"request_latency": {{"unit": "ms", "avg": 400.0}}, {declaration}}}"#),
    );
    assert_eq!(
        cells(&data_rows(&rendered)[0])[6],
        "workload unknown",
        "a path-only file declaration cannot establish equal work:\n{rendered}"
    );
    assert!(
        !rendered.contains("worse"),
        "no performance verdict may be printed:\n{rendered}"
    );
    assert!(
        rendered.contains("content identity"),
        "the report must name the missing evidence:\n{rendered}"
    );
}

/// A file-backed declaration that carries a content identity does establish
/// equal work, so the verdict survives. This is the boundary that keeps the
/// content requirement from neutralizing every file-backed comparison.
#[test]
fn file_dataset_with_content_identity_admits_the_performance_verdict() {
    let declaration = r#""input_config": {"datasets": [{"name": "main", "type": "file", "records": [{"prompt": "hello"}]}]}"#;
    let rendered = render_command(
        &format!(r#"{{"request_latency": {{"unit": "ms", "avg": 50.0}}, {declaration}}}"#),
        &format!(r#"{{"request_latency": {{"unit": "ms", "avg": 60.0}}, {declaration}}}"#),
    );
    assert_eq!(
        cells(&data_rows(&rendered)[0])[6],
        "worse",
        "equal content identity keeps the direction-aware verdict:\n{rendered}"
    );
}

/// A request-count backfill is run volume, not per-request work. The producer
/// writes `entries` for both synthetic and file inputs; compare must ignore it
/// for shape without using it to certify a mutable file's content.
#[test]
fn request_count_backfill_does_not_define_workload_or_content() {
    for (kind, payload, expected) in [
        (
            "synthetic",
            serde_json::json!({"prompts": {"isl": {"mean": 100.0}}}),
            "worse",
        ),
        (
            "file",
            serde_json::json!({"path": "prompts.jsonl"}),
            "workload unknown",
        ),
    ] {
        for right_count in [100, 1000] {
            let summary = |count, latency| {
                let mut dataset = payload.clone();
                dataset["type"] = serde_json::json!(kind);
                dataset["name"] = serde_json::json!("main");
                dataset["entries"] = serde_json::json!(count);
                serde_json::json!({
                    "input_config": {"datasets": [dataset]},
                    "request_count": {"unit": "requests", "avg": count},
                    "request_latency": {"unit": "ms", "avg": latency}
                })
            };
            let rendered = render_command(
                &summary(100, 100.0).to_string(),
                &summary(right_count, 400.0).to_string(),
            );
            let rows = data_rows(&rendered);
            let row = rows
                .iter()
                .find(|row| cells(row)[0] == "request_latency")
                .unwrap();
            assert_eq!(cells(row)[6], expected, "{rendered}");
        }
    }
}

/// Captured native exports are the contract, not a handwritten approximation.
/// Replacing a same-path corpus while keeping request count fixed must remain
/// Unknown because neither old nor current file bytes attest the earlier run.
#[test]
fn captured_exports_do_not_certify_a_replaced_same_path_corpus() {
    let golden: serde_json::Value = serde_json::from_str(include_str!(
        "../../../results/src/export/golden/oracle_summary.json"
    ))
    .unwrap();
    assert_eq!(
        workload_equivalence(
            &WorkloadShape::from_summary(&golden),
            &WorkloadShape::from_summary(&golden)
        ),
        WorkloadEquivalence::Equivalent
    );
    let oracle: serde_json::Value = serde_json::from_str(include_str!(
        "../../tests/fixtures/authored_input_config_oracle.json"
    ))
    .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let corpus = write_fixture(dir.path(), "prompts.jsonl", "{\"prompt\":\"short\"}\n");
    let mut config = oracle["cases"]["file"].clone();
    assert_eq!(config["datasets"][0]["type"], "file");
    assert!(config["datasets"][0].get("entries").is_none());
    config["datasets"][0]["path"] = serde_json::json!(corpus);
    let baseline = serde_json::json!({
        "input_config": config,
        "request_latency": {"unit": "ms", "avg": 100.0}
    });
    let count_free = WorkloadShape::from_summary(&baseline);
    assert_eq!(
        workload_equivalence(&count_free, &count_free),
        WorkloadEquivalence::Unknown
    );
    write_fixture(
        dir.path(),
        "prompts.jsonl",
        "{\"prompt\":\"a much longer replacement\"}\n",
    );
    let mut left = baseline.clone();
    let mut right = baseline;
    for summary in [&mut left, &mut right] {
        summary["input_config"]["datasets"][0]["entries"] = serde_json::json!(100);
    }
    right["request_latency"]["avg"] = serde_json::json!(400.0);
    let rendered = render_command(&left.to_string(), &right.to_string());
    assert_eq!(
        cells(&data_rows(&rendered)[0])[6],
        "workload unknown",
        "{rendered}"
    );
    assert!(!rendered.contains("worse"), "{rendered}");
}

/// Both the current agent-task source shape and the older path-only shape
/// name mutable files. Empty/malformed declarations likewise establish nothing.
#[test]
fn empty_and_external_declarations_cannot_establish_equivalence() {
    for datasets in [
        serde_json::json!([]),
        serde_json::json!([{}]),
        serde_json::json!([{"type": "file", "records": []}]),
        serde_json::json!([{"type": "file", "path": "p.jsonl", "records": [{"prompt": "x"}]}]),
        serde_json::json!([{"type": "agent_tasks", "source": {"instructions": "tasks.jsonl"}}]),
        serde_json::json!([{"type": "agent_tasks", "path": "tasks.jsonl"}]),
    ] {
        let summary = serde_json::json!({"input_config": {"datasets": datasets}});
        assert_eq!(
            workload_equivalence(
                &WorkloadShape::from_summary(&summary),
                &WorkloadShape::from_summary(&summary)
            ),
            WorkloadEquivalence::Unknown,
            "{summary}"
        );
    }
}

/// Borrow identity is the guard against cloning an inline corpus;
/// an equality-only test would pass with an allocation-heavy canonicalizer.
#[test]
fn native_declaration_borrows_inline_records_without_copying() {
    let summary = serde_json::json!({"input_config": {"datasets": [{
        "type": "file", "records": [{"prompt": "hello"}]
    }]}});
    let shape = WorkloadShape::from_summary(&summary);
    let std::borrow::Cow::Borrowed(declared) = shape.declared.unwrap() else {
        panic!("native declarations must borrow, never duplicate records");
    };
    assert!(std::ptr::eq(declared, &summary["input_config"]["datasets"]));
}

/// The legacy `input_config.input` block and the native `datasets` array
/// describe the same work. The legacy block is translated into the native
/// dataset shape before comparing, so an equivalent pair keeps its verdict
/// instead of reporting an array-vs-object mismatch.
#[test]
fn legacy_and_native_declarations_compare_equivalent() {
    let native = serde_json::json!({"input_config": {"datasets": [{
        "type": "synthetic",
        "prompts": {"isl": {"mean": 100.0, "stddev": 0.0}, "osl": {"mean": 200.0, "stddev": 0.0}},
        "sampling": "shuffle",
        "random_seed": 100
    }]}});
    let legacy = serde_json::json!({"input_config": {"input": {
        "dataset_sampling_strategy": "shuffle",
        "random_seed": 100,
        "prompt": {
            "input_tokens": {"mean": 100.0, "stddev": 0.0},
            "output_tokens": {"mean": 200.0, "stddev": 0.0}
        }
    }}});
    assert_eq!(
        workload_equivalence(
            &WorkloadShape::from_summary(&native),
            &WorkloadShape::from_summary(&legacy)
        ),
        WorkloadEquivalence::Equivalent
    );
    // Incomplete cross-generation declarations do not justify a positive
    // different-work claim; the performance verdict is still withheld.
    let longer = serde_json::json!({"input_config": {"input": {
        "dataset_sampling_strategy": "shuffle",
        "random_seed": 100,
        "prompt": {"input_tokens": {"mean": 4000.0, "stddev": 0.0}}
    }}});
    assert_eq!(
        workload_equivalence(
            &WorkloadShape::from_summary(&native),
            &WorkloadShape::from_summary(&longer)
        ),
        WorkloadEquivalence::Unknown
    );
}

/// A legacy export compared against a native export of the same workload keeps
/// its verdict: the two shapes are normalized before comparing, so the row is
/// not withheld as an array-vs-object mismatch.
#[test]
fn legacy_and_native_equivalent_workloads_admit_the_verdict() {
    let rendered = render_command(
        r#"{"request_latency": {"unit": "ms", "avg": 50.0},
            "input_config": {"datasets": [{"name": "main", "type": "synthetic",
                "prompts": {"isl": {"mean": 100.0}, "osl": {"mean": 200.0}},
                "random_seed": 100}]}}"#,
        r#"{"request_latency": {"unit": "ms", "avg": 60.0},
            "input_config": {"input": {"dataset_sampling_strategy": "sequential", "random_seed": 100,
                "prompt": {"input_tokens": {"mean": 100}, "output_tokens": {"mean": 200}}}}}"#,
    );
    assert_eq!(
        cells(&data_rows(&rendered)[0])[6],
        "worse",
        "equivalent native and legacy workloads keep the verdict:\n{rendered}"
    );
}

/// Exercise the actual authored exporter, not a native-shaped handwritten
/// summary. Omitted sampling means sequential in Config-v2; legacy shuffle is
/// not silently treated as that default. The legacy fixture's integer means
/// and the exporter's materialized float distributions must compare correctly.
#[test]
fn exporter_output_compares_with_producer_shaped_legacy_input() {
    let captured: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../tests/unit/plot/fixtures/qwen_concurrency1/profile_export_aiperf.json"
    ))
    .unwrap();
    // This capture has nonempty request extras: retain it as a negative control
    // rather than silently erasing the only provable dropped legacy member.
    assert_eq!(
        workload_equivalence(
            &WorkloadShape::from_summary(&captured),
            &WorkloadShape::from_summary(&captured)
        ),
        WorkloadEquivalence::Unknown
    );
    for sampling in ["sequential", "shuffle"] {
        let mut legacy = captured.clone();
        legacy["input_config"]["input"]["extra"] = serde_json::json!([]);
        legacy["input_config"]["input"]["dataset_sampling_strategy"] = serde_json::json!(sampling);
        let full = serde_json::json!({"datasets": [{
            "type": "synthetic", "sampling": sampling,
            "prompts": {
                "isl": {"mean": 100.0, "stddev": 0.0},
                "osl": {"mean": 200.0, "stddev": 0.0}
            }
        }]});
        let mut fields: std::collections::BTreeSet<String> = [
            "datasets.0.type",
            "datasets.0.prompts.isl.mean",
            "datasets.0.prompts.osl.mean",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        if sampling == "shuffle" {
            fields.insert("datasets.0.sampling".to_owned());
        }
        let mut config =
            aiperf_core::model::report::input_config::project_authored(full.clone(), Some(&fields))
                .view;
        aiperf_core::model::report::input_config::reattach_materialized_dataset_blocks(
            &full,
            &mut config,
        );
        aiperf_core::model::report::input_config::add_reference_keys(
            &mut config,
            "capture/compare",
            Some(100),
        );
        aiperf_core::model::report::input_config::order_like_reference(&mut config);
        assert_eq!(config["datasets"][0]["name"], "main");
        assert_eq!(
            config["datasets"][0].get("sampling").is_some(),
            sampling == "shuffle"
        );
        let native = serde_json::json!({
            "input_config": config,
            "request_latency": {"unit": "ms", "avg": 50.0}
        });
        legacy["request_latency"] = serde_json::json!({"unit": "ms", "avg": 60.0});
        assert_eq!(
            workload_equivalence(
                &WorkloadShape::from_summary(&native),
                &WorkloadShape::from_summary(&legacy)
            ),
            WorkloadEquivalence::Equivalent
        );
        let rendered = render_command(&native.to_string(), &legacy.to_string());
        assert_eq!(cells(&data_rows(&rendered)[0])[6], "worse", "{rendered}");
        legacy["input_config"]["input"]["dataset_sampling_strategy"] = serde_json::json!("random");
        assert_eq!(
            workload_equivalence(
                &WorkloadShape::from_summary(&native),
                &WorkloadShape::from_summary(&legacy)
            ),
            WorkloadEquivalence::Unknown
        );
    }
}

/// Future/unsupported legacy members cannot be discarded to manufacture
/// synthetic identity, including nested prompt members and nonempty extras.
#[test]
fn unmapped_legacy_members_withhold_instead_of_disappearing() {
    for extra in [
        serde_json::json!({"extra": [["min_tokens", 200]]}),
        serde_json::json!({"future_input_member": "unmapped"}),
        serde_json::json!({"prompt": {"input_tokens": {"mean": 100}, "future_prompt_member": 3}}),
    ] {
        let mut input = serde_json::json!({"prompt": {"input_tokens": {"mean": 100}}});
        input
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let summary = serde_json::json!({"input_config": {"input": input}});
        assert_eq!(
            workload_equivalence(
                &WorkloadShape::from_summary(&summary),
                &WorkloadShape::from_summary(&summary)
            ),
            WorkloadEquivalence::Unknown
        );
    }
}

/// Numeric normalization is distribution-local, never an excuse to round wide
/// IDs or rewrite the content of inline records.
#[test]
fn distribution_numbers_normalize_without_rounding_record_identities() {
    assert_eq!(
        super::shared_values_differ(&serde_json::json!(100), &serde_json::json!(100.0), true),
        Some(false)
    );
    assert_eq!(
        super::shared_values_differ(
            &serde_json::json!(9_007_199_254_740_993_u64),
            &serde_json::json!(9_007_199_254_740_992.0),
            true
        ),
        Some(true)
    );
    let summary = |id| {
        serde_json::json!({"input_config": {"datasets": [{
            "type": "file", "records": [{"id": id, "prompt": "hello"}]
        }]}})
    };
    assert_eq!(
        workload_equivalence(
            &WorkloadShape::from_summary(&summary(serde_json::json!(100))),
            &WorkloadShape::from_summary(&summary(serde_json::json!(100.0)))
        ),
        WorkloadEquivalence::Mismatch
    );
}

/// Every workload-shape tag must be a real catalog tag; a typo would silently
/// never match an export row and the evidence would vanish.
#[test]
fn workload_shape_tags_are_catalogued() {
    for tag in WORKLOAD_SHAPE_TAGS {
        assert!(
            aiperf_core::model::metrics::CATALOG
                .iter()
                .any(|spec| spec.tag.as_str() == *tag),
            "workload-shape tag {tag:?} is not in the metrics catalog"
        );
    }
}

/// The note describes actual withheld rows, not merely a non-equivalent pair.
/// Load-volume, neutral, same, unavailable and unit-mismatch rows never had a
/// performance verdict to suppress.
#[test]
fn withholding_note_requires_a_withheld_row() {
    for stat in ["sum", "count"] {
        let left = format!(r#"{{"request_latency": {{"unit": "ms", "{stat}": 100}}}}"#);
        let right = format!(r#"{{"request_latency": {{"unit": "ms", "{stat}": 200}}}}"#);
        let rendered = render_command_with(&left, &right, Some(stat));
        assert!(
            !rendered.contains("Performance verdicts withheld"),
            "{rendered}"
        );
    }
    for (left, right) in [
        (
            r#"{"num_images":{"unit":"images","avg":1,"std":0}}"#,
            r#"{"num_images":{"unit":"images","avg":8,"std":0}}"#,
        ),
        (
            r#"{"request_latency":{"unit":"ms","avg":100}}"#,
            r#"{"request_latency":{"unit":"ms","avg":100}}"#,
        ),
        (
            r#"{"request_latency":{"unit":"ms","avg":null}}"#,
            r#"{"request_latency":{"unit":"ms","avg":200}}"#,
        ),
        (
            r#"{"request_latency":{"unit":"ms","avg":100}}"#,
            r#"{"request_latency":{"unit":"s","avg":200}}"#,
        ),
    ] {
        let rendered = render_command(left, right);
        assert!(
            !rendered.contains("Performance verdicts withheld"),
            "{rendered}"
        );
    }
}

/// Legacy diagnostics must name the actual declaration surface. File-path
/// diagnostics disclose the current export limitation, not an imaginary flag
/// or fabricated request-count identity.
#[test]
fn unknown_note_explains_legacy_and_path_backed_export_limitations() {
    let rendered = render_command(
        r#"{"request_latency":{"unit":"ms","avg":100},"input_config":{"input":{}}}"#,
        r#"{"request_latency":{"unit":"ms","avg":200},"input_config":{"input":{}}}"#,
    );
    assert!(rendered.contains("legacy input_config.input"), "{rendered}");
    assert!(
        rendered.contains("no content digest contract"),
        "{rendered}"
    );
    assert!(
        rendered.contains("matching paths or request counts cannot certify content"),
        "{rendered}"
    );
}

/// A summary export can carry a server-discovered model id or a hand-edited
/// tag. A raw ESC would start an escape sequence on the reader's terminal and a
/// raw newline would split the table row, so both are rendered as visible
/// escapes instead of being emitted.
#[test]
fn control_characters_in_a_metric_tag_or_unit_are_escaped_not_emitted() {
    let rendered = render_command(
        r#"{
            "evil\u001b[31mTAG\u001b[0m": {"unit": "模型/ms", "avg": 10.0},
            "line1\nline2": {"unit": "ms", "avg": 1.0}
        }"#,
        r#"{
            "evil\u001b[31mTAG\u001b[0m": {"unit": "模型/ms", "avg": 12.0},
            "line1\nline2": {"unit": "ms", "avg": 2.0}
        }"#,
    );

    assert!(
        !rendered.contains('\u{1b}'),
        "no raw escape sequence may reach the terminal: {rendered:?}"
    );
    assert!(
        rendered.contains("evil\\u{1b}[31mTAG\\u{1b}[0m"),
        "the escape is shown as visible text: {rendered:?}"
    );
    assert!(
        rendered.contains("line1\\nline2"),
        "a newline in a tag stays on one row: {rendered:?}"
    );
    // Printable wide text is preserved, not escaped.
    assert!(rendered.contains("模型/ms"), "{rendered:?}");
    // One data row per tag: the newline did not split a row in two.
    assert_eq!(data_rows(&rendered).len(), 2, "{rendered:?}");
}

/// `--stat` is an unrestricted user string and `collect_stats` looks up that
/// exact key, so a summary whose stat key carries a control character lets the
/// user select it. The raw ESC must not reach the column headers or the report
/// heading; the escaped display form must, and the row must still render.
#[test]
fn control_characters_in_the_selected_stat_are_escaped_in_headers_and_heading() {
    let rendered = render_command_with(
        r#"{"request_latency": {"unit": "ms", "x\u001b[31m": 10.0}}"#,
        r#"{"request_latency": {"unit": "ms", "x\u001b[31m": 12.0}}"#,
        Some("x\u{1b}[31m"),
    );

    assert!(
        !rendered.contains('\u{1b}'),
        "no raw escape sequence may reach the terminal: {rendered:?}"
    );
    assert!(
        rendered.contains("A (x\\u{1b}[31m)"),
        "the A column header shows the escaped stat: {rendered:?}"
    );
    assert!(
        rendered.contains("B (x\\u{1b}[31m)"),
        "the B column header shows the escaped stat: {rendered:?}"
    );
    assert!(
        rendered.contains("Comparison (x\\u{1b}[31m)"),
        "the report heading shows the escaped stat: {rendered:?}"
    );
    // The lookup still used the raw key, so the selected metric is present.
    let rows = data_rows(&rendered);
    assert_eq!(
        rows.len(),
        1,
        "escaping must not drop the row: {rendered:?}"
    );
    assert_eq!(cells(&rows[0])[0], "request_latency", "{rendered:?}");
}

// ---------------------------------------------------------------------------
// Re-review fixes: public content identity, object records, declared audio
// variation, and the legacy known-vs-sparse distinction.
// ---------------------------------------------------------------------------

/// A public declaration names a catalog entry whose upstream source floats; the
/// export carries no resolved commit or digest. Equal declarations therefore do
/// not establish equal corpus bytes, even when the exported `entries` count is
/// identical. The rendered verdict must be `workload unknown`, never `worse`.
#[test]
fn public_declaration_without_content_identity_withholds_the_verdict() {
    let declaration = |entries: u32| {
        format!(
            r#""input_config": {{"datasets": [{{"name": "sharegpt", "type": "public", "dataset": "sharegpt", "entries": {entries}}}]}}"#
        )
    };

    // Same declaration and same entries: still no resolved content identity.
    let rendered = render_command(
        &format!(
            r#"{{"request_latency": {{"unit": "ms", "avg": 100.0}}, {}}}"#,
            declaration(100)
        ),
        &format!(
            r#"{{"request_latency": {{"unit": "ms", "avg": 400.0}}, {}}}"#,
            declaration(100)
        ),
    );
    assert_eq!(
        cells(&data_rows(&rendered)[0])[6],
        "workload unknown",
        "a public declaration cannot certify equal corpus bytes:\n{rendered}"
    );
    assert!(!rendered.contains("worse"), "{rendered}");
    assert!(
        rendered.contains("public dataset declaration carries no resolved content identity"),
        "the note must name the missing public evidence:\n{rendered}"
    );

    // A different exported `entries` count is also not a proved mismatch: the
    // count can be an inert backfill, so it must not become "did different
    // work" (and must not be filtered into an equivalence claim either).
    let rendered = render_command(
        &format!(
            r#"{{"request_latency": {{"unit": "ms", "avg": 100.0}}, {}}}"#,
            declaration(100)
        ),
        &format!(
            r#"{{"request_latency": {{"unit": "ms", "avg": 400.0}}, {}}}"#,
            declaration(1000)
        ),
    );
    assert_eq!(
        cells(&data_rows(&rendered)[0])[6],
        "workload unknown",
        "an inert public entry-count difference is not proved different work:\n{rendered}"
    );
    assert!(!rendered.contains("workload mismatch"), "{rendered}");
    assert!(!rendered.contains("worse"), "{rendered}");
}

/// Inline file records can be a row list or a supported object form. A
/// `random_pool` dictionary of nonempty pools and a single `aiperf_trace` /
/// `otel_genai` object document are content identity, so equal exports keep the
/// verdict instead of being withheld as unbound.
#[test]
fn object_shaped_inline_records_bind_content() {
    let cases = [
        (
            "random_pool",
            serde_json::json!({"pool_a": [{"prompt": "hello"}], "pool_b": [{"prompt": "world"}]}),
        ),
        (
            "aiperf_trace",
            serde_json::json!({"version": 1, "traces": [{"spans": []}]}),
        ),
        (
            "otel_genai",
            serde_json::json!({"resourceSpans": [{"scopeSpans": []}]}),
        ),
    ];
    for (format, records) in cases {
        let declaration = serde_json::json!({
            "input_config": {"datasets": [{
                "name": "main", "type": "file", "format": format, "records": records
            }]},
            "request_latency": {"unit": "ms", "avg": 50.0}
        });
        let mut right = declaration.clone();
        right["request_latency"]["avg"] = serde_json::json!(60.0);
        assert_eq!(
            workload_equivalence(
                &WorkloadShape::from_summary(&declaration),
                &WorkloadShape::from_summary(&right)
            ),
            WorkloadEquivalence::Equivalent,
            "{format} object records are content identity"
        );
        let rendered = render_command(&declaration.to_string(), &right.to_string());
        assert_eq!(
            cells(&data_rows(&rendered)[0])[6],
            "worse",
            "{format} object records keep the verdict:\n{rendered}"
        );
    }
}

/// Object records are compared literally and only nonempty supported forms bind.
/// An empty object, an all-empty pool map, a malformed scalar, and a path-backed
/// object all remain unknown rather than being admitted or called a mismatch.
#[test]
fn empty_or_malformed_object_records_do_not_bind_content() {
    for (format, records) in [
        ("random_pool", serde_json::json!({})),
        ("random_pool", serde_json::json!({"pool": []})),
        ("aiperf_trace", serde_json::json!({})),
        ("otel_genai", serde_json::json!({})),
        ("random_pool", serde_json::json!("not-an-object")),
        ("aiperf_trace", serde_json::json!(42)),
    ] {
        let summary = serde_json::json!({"input_config": {"datasets": [{
            "name": "main", "type": "file", "format": format, "records": records
        }]}});
        assert_eq!(
            workload_equivalence(
                &WorkloadShape::from_summary(&summary),
                &WorkloadShape::from_summary(&summary)
            ),
            WorkloadEquivalence::Unknown,
            "{format} {records} must not bind content"
        );
    }
    // Path-backed evidence is refused even when an object is also present.
    let path_backed = serde_json::json!({"input_config": {"datasets": [{
        "name": "main", "type": "file", "path": "p.jsonl",
        "format": "random_pool", "records": {"pool": [{"prompt": "x"}]}
    }]}});
    assert_eq!(
        workload_equivalence(
            &WorkloadShape::from_summary(&path_backed),
            &WorkloadShape::from_summary(&path_backed)
        ),
        WorkloadEquivalence::Unknown
    );

    // Rendered companion: an empty object document must withhold the verdict,
    // not be admitted as content identity.
    let empty = serde_json::json!({
        "input_config": {"datasets": [{
            "name": "main", "type": "file", "format": "aiperf_trace", "records": {}
        }]},
        "request_latency": {"unit": "ms", "avg": 100.0}
    });
    let mut right = empty.clone();
    right["request_latency"]["avg"] = serde_json::json!(400.0);
    let rendered = render_command(&empty.to_string(), &right.to_string());
    assert_eq!(
        cells(&data_rows(&rendered)[0])[6],
        "workload unknown",
        "an empty object document must not bind content:\n{rendered}"
    );
}

/// Different object-record content is proved different work, rendered as a
/// mismatch rather than silently admitted.
#[test]
fn differing_object_records_prove_a_mismatch() {
    let summary = |prompt: &str| {
        serde_json::json!({
            "input_config": {"datasets": [{
                "name": "main", "type": "file", "format": "random_pool",
                "records": {"pool": [{"prompt": prompt}]}
            }]},
            "request_latency": {"unit": "ms", "avg": 100.0}
        })
    };
    let left = summary("short");
    let mut right = summary("a much longer prompt");
    right["request_latency"]["avg"] = serde_json::json!(400.0);
    let rendered = render_command(&left.to_string(), &right.to_string());
    assert_eq!(
        cells(&data_rows(&rendered)[0])[6],
        "workload mismatch",
        "different object records are different content:\n{rendered}"
    );
}

/// The accepted audio length distribution has log-normal (`median`),
/// multimodal (`peaks`) and empirical (`points`) forms that vary without a
/// `stddev` member. A one-request sample legitimately reports `std: 0` with
/// `min`/`max` equal to its draw, so differing observed means must stay
/// `workload unknown`, not become "did different work".
#[test]
fn declared_audio_variants_do_not_prove_a_mismatch() {
    let variants = [
        serde_json::json!({"mean": 10.0, "median": 6.0}),
        serde_json::json!({"peaks": [
            {"distribution": {"mean": 10.0, "stddev": 1.0}, "weight": 0.5},
            {"distribution": {"mean": 20.0, "stddev": 1.0}, "weight": 0.5}
        ]}),
        serde_json::json!({"points": [
            {"value": 8.0, "weight": 1.0},
            {"value": 14.0, "weight": 1.0}
        ]}),
    ];
    for length in variants {
        let summary = |observed: f64| {
            serde_json::json!({
                "input_config": {"datasets": [{"name": "main", "type": "synthetic", "audio": {
                    "length": length.clone()
                }}]},
                "audio_duration": {
                    "unit": "s", "avg": observed, "std": 0.0, "min": observed, "max": observed
                },
                "request_latency": {"unit": "ms", "avg": 100.0}
            })
        };
        let left = summary(8.0);
        let right = summary(14.0);
        assert_eq!(
            workload_equivalence(
                &WorkloadShape::from_summary(&left),
                &WorkloadShape::from_summary(&right)
            ),
            WorkloadEquivalence::Unknown,
            "{length} is stochastic without stddev"
        );
        let mut rendered_right = right.clone();
        rendered_right["request_latency"]["avg"] = serde_json::json!(400.0);
        let rendered = render_command(&left.to_string(), &rendered_right.to_string());
        let row = data_rows(&rendered)
            .into_iter()
            .find(|row| cells(row)[0] == "request_latency")
            .expect("latency row renders");
        assert_eq!(
            cells(&row)[6],
            "workload unknown",
            "{length} must not prove different work:\n{rendered}"
        );
        assert!(!rendered.contains("workload mismatch"), "{rendered}");
    }
}

/// Genuinely fixed audio declarations still prove a mismatch: a scalar `value`
/// and a normal with materialized zero `stddev` are constant shapes. This is the
/// control that keeps the variant recognition from neutralizing real
/// differences.
#[test]
fn fixed_audio_shapes_still_prove_a_mismatch() {
    for length in [
        serde_json::json!({"value": 5.0}),
        serde_json::json!({"mean": 5.0, "stddev": 0.0}),
    ] {
        let summary = |observed: f64| {
            serde_json::json!({
                "input_config": {"datasets": [{"name": "main", "type": "synthetic", "audio": {
                    "length": length.clone()
                }}]},
                "audio_duration": {
                    "unit": "s", "avg": observed, "std": 0.0, "min": observed, "max": observed
                }
            })
        };
        assert_eq!(
            workload_equivalence(
                &WorkloadShape::from_summary(&summary(5.0)),
                &WorkloadShape::from_summary(&summary(10.0))
            ),
            WorkloadEquivalence::Mismatch,
            "{length} is a fixed shape"
        );
    }
}

/// Two successfully translated legacy declarations with the same known prompt
/// key shape and different input-token means did different work; the verdict is
/// a mismatch with the declared-work reason, not a missing/unsupported-evidence
/// unknown. Key-presence and non-prompt differences stay conservatively unknown.
#[test]
fn legacy_known_prompt_difference_is_a_mismatch_but_sparsity_is_unknown() {
    let legacy = |isl: f64, osl: Option<f64>, seed: Option<u64>| {
        let mut prompt = serde_json::json!({"input_tokens": {"mean": isl}});
        if let Some(osl) = osl {
            prompt["output_tokens"] = serde_json::json!({"mean": osl});
        }
        let mut input =
            serde_json::json!({"dataset_sampling_strategy": "sequential", "prompt": prompt});
        if let Some(seed) = seed {
            input["random_seed"] = serde_json::json!(seed);
        }
        serde_json::json!({"input_config": {"input": input}})
    };

    // Same known key shape, different input-token mean: proved difference.
    let left = legacy(100.0, Some(200.0), Some(100));
    let right = legacy(4000.0, Some(200.0), Some(100));
    assert_eq!(
        workload_equivalence(
            &WorkloadShape::from_summary(&left),
            &WorkloadShape::from_summary(&right)
        ),
        WorkloadEquivalence::Mismatch
    );
    let mut rendered_left = left.clone();
    rendered_left["request_latency"] = serde_json::json!({"unit": "ms", "avg": 100.0});
    let mut rendered_right = right.clone();
    rendered_right["request_latency"] = serde_json::json!({"unit": "ms", "avg": 400.0});
    let rendered = render_command(&rendered_left.to_string(), &rendered_right.to_string());
    let row = data_rows(&rendered)
        .into_iter()
        .find(|row| cells(row)[0] == "request_latency")
        .expect("latency row renders");
    assert_eq!(
        cells(&row)[6],
        "workload mismatch",
        "a known legacy prompt difference is proved different work:\n{rendered}"
    );
    assert!(rendered.contains("did different work"), "{rendered}");

    // One side omits output_tokens: key-presence sparsity, not a proved
    // difference, even though the input-token means also differ.
    let sparse = legacy(4000.0, None, Some(100));
    assert_eq!(
        workload_equivalence(
            &WorkloadShape::from_summary(&left),
            &WorkloadShape::from_summary(&sparse)
        ),
        WorkloadEquivalence::Unknown
    );

    // One side omits the seed: non-prompt sparsity stays unknown.
    let seedless = legacy(4000.0, Some(200.0), None);
    assert_eq!(
        workload_equivalence(
            &WorkloadShape::from_summary(&left),
            &WorkloadShape::from_summary(&seedless)
        ),
        WorkloadEquivalence::Unknown
    );

    // A non-prompt value difference (sampling order) stays conservatively
    // unknown rather than being misreported as proved different work.
    let mut shuffled = legacy(100.0, Some(200.0), Some(100));
    shuffled["input_config"]["input"]["dataset_sampling_strategy"] = serde_json::json!("shuffle");
    assert_eq!(
        workload_equivalence(
            &WorkloadShape::from_summary(&left),
            &WorkloadShape::from_summary(&shuffled)
        ),
        WorkloadEquivalence::Unknown
    );
}

/// Native producer sparsity is not positive evidence of different work. A seed
/// present on only one side and a null/omitted prompt member stay unknown;
/// fully stated prompt differences and literal inline-record differences keep
/// their existing mismatch behavior.
#[test]
fn native_declaration_asymmetries_stay_unknown_not_mismatched() {
    let declaration = || {
        serde_json::json!({"input_config": {"datasets": [{
            "name": "main",
            "type": "synthetic",
            "sampling": "sequential",
            "prompts": {"isl": {"mean": 550.0}, "osl": {"mean": 100.0}}
        }]}})
    };
    let plain = declaration();
    let mut seeded = declaration();
    seeded["input_config"]["datasets"][0]["random_seed"] = serde_json::json!(100);
    assert_eq!(
        workload_equivalence(
            &WorkloadShape::from_summary(&plain),
            &WorkloadShape::from_summary(&seeded)
        ),
        WorkloadEquivalence::Unknown,
        "one-sided random_seed is unresolved producer sparsity"
    );

    let mut null_prompt = declaration();
    null_prompt["input_config"]["datasets"][0]["prompts"]["isl"]["stddev"] =
        serde_json::Value::Null;
    assert_eq!(
        workload_equivalence(
            &WorkloadShape::from_summary(&plain),
            &WorkloadShape::from_summary(&null_prompt)
        ),
        WorkloadEquivalence::Unknown,
        "a null/omitted prompt member is unresolved"
    );

    let mut different = declaration();
    different["input_config"]["datasets"][0]["prompts"]["isl"]["mean"] = serde_json::json!(1024.0);
    assert_eq!(
        workload_equivalence(
            &WorkloadShape::from_summary(&plain),
            &WorkloadShape::from_summary(&different)
        ),
        WorkloadEquivalence::Mismatch,
        "a fully stated mean difference remains a positive control"
    );

    let mut left = plain;
    left["request_latency"] = serde_json::json!({"unit": "ms", "avg": 100.0});
    let mut right = seeded;
    right["request_latency"] = serde_json::json!({"unit": "ms", "avg": 400.0});
    let rendered = render_command(&left.to_string(), &right.to_string());
    assert_eq!(
        cells(&data_rows(&rendered)[0])[6],
        "workload unknown",
        "a native/native sparse pair must not claim different work:\n{rendered}"
    );
    assert!(!rendered.contains("did different work"), "{rendered}");
}

/// The leading SGR sequence of a styled cell: `comfy_table` wraps the padded
/// cell content when `verdict_cell` sets a foreground color.
fn sgr_prefix(cell: &str) -> Option<&str> {
    let rest = cell.strip_prefix("\x1b[")?;
    let end = rest.find('m')?;
    Some(&cell[..end + 3])
}

/// A cell's visible text, with every CSI sequence removed.
///
/// A CSI sequence is `ESC [` followed by parameter bytes (`0x30..=0x3F`:
/// digits and `;`), then optional intermediate bytes (`0x20..=0x2F`), then one
/// final byte (`0x40..=0x7E`). `'['` is the introducer and never a final byte,
/// so it must be consumed before the scan — a stripper that takes the next
/// character in `'@'..='~'` stops on the `[` and leaves `31m` behind.
/// `comfy_table` nests sequences here: `crossterm` emits the foreground run and
/// each attribute as its own `ESC [ … m`, so a cell can carry
/// `ESC [ 31 m ESC [ 1 m` before its text and a `ESC [ 0 m` after it.
fn strip_sgr(text: &str) -> String {
    let mut visible = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find('\x1b') {
        visible.push_str(&rest[..start]);
        match escape_end(rest, start) {
            Some(end) => rest = &rest[end..],
            None => return visible,
        }
    }
    visible.push_str(rest);
    visible
}

/// The byte index just past the escape sequence at `start` (`ESC`) in `text`,
/// or `None` when the sequence is unterminated — the caller then drops the
/// remainder, which is what a terminal does with a truncated sequence.
fn escape_end(text: &str, start: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    match *bytes.get(start + 1)? {
        // CSI: parameters, intermediates, then exactly one final byte.
        b'[' => {
            let mut end = start + 2;
            while matches!(bytes.get(end), Some(byte) if (0x30..=0x3f).contains(byte)) {
                end += 1;
            }
            while matches!(bytes.get(end), Some(byte) if (0x20..=0x2f).contains(byte)) {
                end += 1;
            }
            let final_byte = *bytes.get(end)?;
            (0x40..=0x7e).contains(&final_byte).then_some(end + 1)
        }
        // OSC: an arbitrary string terminator, BEL or `ESC \`.
        b']' => {
            let mut end = start + 2;
            while let Some(byte) = bytes.get(end) {
                if *byte == 0x07 {
                    return Some(end + 1);
                }
                if *byte == 0x1b && bytes.get(end + 1) == Some(&b'\\') {
                    return Some(end + 2);
                }
                end += 1;
            }
            None
        }
        // Any other ASCII escape takes its one following byte; a stray `ESC`
        // before a multi-byte character is dropped alone, so the returned index
        // always lands on a character boundary.
        next if next.is_ascii() => Some(start + 2),
        _ => Some(start + 1),
    }
}

/// The introducer rule the stripper depends on: `'['` never ends a CSI
/// sequence, and `crossterm` nests one sequence per color and attribute.
#[test]
fn strip_sgr_removes_nested_and_parameterised_sequences() {
    assert_eq!(strip_sgr("\x1b[1m\x1b[32mworse\x1b[0m"), "worse");
    assert_eq!(strip_sgr("\x1b[31m\x1b[1mworse\x1b[0m"), "worse");
    assert_eq!(strip_sgr("\x1b[90msame\x1b[39m"), "same");
    assert_eq!(strip_sgr("\x1b[38;5;208mbetter\x1b[0m"), "better");
    assert_eq!(strip_sgr("\x1b[38;2;1;2;3mrgb\x1b[0m"), "rgb");
    assert_eq!(strip_sgr("\x1b[4:3mcurly\x1b[0m"), "curly");
    assert_eq!(
        strip_sgr("a \x1b[31m\x1b[1mworse\x1b[0m and \x1b[32mbetter\x1b[39m b"),
        "a worse and better b"
    );
    assert_eq!(strip_sgr("plain"), "plain");
}

/// The colored path, which no other test drives: every `run_into` caller above
/// passes `color: false`, so a transposed `color` argument, a dropped
/// `enforce_styling`, or a broken `verdict_cell` arm would pass the whole suite.
/// That matters beyond cosmetics: `comfy_table` styles on nothing but its own
/// stdout `is_terminal()` probe, so a piped `CLICOLOR_FORCE=1 aiperf compare`
/// would print a plain table while the `config validate` diagnostics beside it
/// honoured the same policy.
#[test]
fn rendered_verdict_cells_carry_sgr_only_when_color_is_enabled() {
    // One row per colored arm a reader acts on: worse, better, and same.
    let a = format!(
        r#"{{"request_latency": {{"unit": "ms", "avg": 50.0}},
        "request_throughput": {{"unit": "requests/sec", "avg": 100.0}},
        "time_to_first_token": {{"unit": "ms", "avg": 25.0}}, {MATCHING_WORKLOAD}}}"#
    );
    let b = format!(
        r#"{{"request_latency": {{"unit": "ms", "avg": 60.0}},
        "request_throughput": {{"unit": "requests/sec", "avg": 120.0}},
        "time_to_first_token": {{"unit": "ms", "avg": 25.0}}, {MATCHING_WORKLOAD}}}"#
    );

    let dir = tempfile::tempdir().unwrap();
    let plain = render_command_with_in(dir.path(), &a, &b, None, false);
    assert!(
        !plain.contains('\x1b'),
        "color: false must emit no SGR: {plain:?}"
    );

    let colored = render_command_colored(dir.path(), &a, &b);
    assert_eq!(
        strip_sgr(&colored),
        plain,
        "styling must not change the text"
    );

    let mut verdicts: Vec<(String, String)> = Vec::new();
    for row in data_rows(&colored) {
        let cell = *cells(&row).last().expect("a verdict cell");
        let Some(sgr) = sgr_prefix(cell) else {
            panic!("verdict cell carries no SGR: {row:?}");
        };
        verdicts.push((sgr.to_owned(), strip_sgr(cell).trim().to_owned()));
    }
    let labels: Vec<&str> = verdicts.iter().map(|(_, label)| label.as_str()).collect();
    assert_eq!(
        labels,
        ["worse", "better", "same"],
        "the colored path labels rows as the plain one does: {colored:?}"
    );
    let (worse, better, same) = (&verdicts[0].0, &verdicts[1].0, &verdicts[2].0);
    assert_ne!(worse, better, "worse and better must differ: {colored:?}");
    assert_ne!(
        same, worse,
        "same must be dimmed, not painted worse: {colored:?}"
    );
    assert_ne!(
        same, better,
        "same must be dimmed, not painted better: {colored:?}"
    );
}

// ---------------------------------------------------------------------------
// Run-status guarantee: a performance verdict needs two finished, admissible
// runs. Native extension (the Python `aiperf` has no compare command): every control
// below pins that a cancelled, incomplete or runtime-invalid run carries no
// performance verdict.
// ---------------------------------------------------------------------------

/// A pair whose latency got worse and throughput got better under the matching
/// workload, with `a_extra`/`b_extra` (each empty or starting `, `) appended to
/// the respective summary's envelope.
fn render_status_pair(a_extra: &str, b_extra: &str) -> String {
    let summary = |latency: f64, throughput: f64, extra: &str| {
        format!(
            r#"{{"request_latency": {{"unit": "ms", "avg": {latency}}},
                "request_throughput": {{"unit": "requests/sec", "avg": {throughput}}},
                {MATCHING_WORKLOAD}{extra}}}"#
        )
    };
    render_command(
        &summary(50.0, 100.0, a_extra),
        &summary(60.0, 120.0, b_extra),
    )
}

/// The verdict cell of every rendered row, in row order.
fn verdict_column(rendered: &str) -> Vec<String> {
    data_rows(rendered)
        .iter()
        .map(|row| (*cells(row).last().expect("verdict cell")).to_owned())
        .collect()
}

/// Control: complete, valid status members do not change the verdicts or add a
/// disclosure line, so existing runs render exactly as before.
#[test]
fn clean_run_status_keeps_the_performance_verdicts() {
    let clean = r#", "was_cancelled": false, "is_complete": true,
        "runtime_submission_invalid_reasons": []"#;
    let rendered = render_status_pair(clean, clean);
    assert_eq!(verdict_column(&rendered), ["worse", "better"], "{rendered}");
    assert!(!rendered.contains("Run status"), "{rendered}");
    assert!(!rendered.contains("withheld"), "{rendered}");
}

#[test]
fn run_health_reads_each_status_member_and_ignores_absent_ones() {
    let parse = |json: &str| RunHealth::from_summary(&serde_json::from_str(json).unwrap());

    assert_eq!(
        parse("{}"),
        RunHealth::default(),
        "absent members say nothing"
    );
    assert_eq!(
        parse(
            r#"{"was_cancelled": false, "is_complete": true, "incomplete_reason": null,
                  "runtime_submission_invalid_reasons": null}"#
        ),
        RunHealth::default()
    );
    assert!(parse(r#"{"was_cancelled": true}"#).is_incomplete());
    assert!(parse(r#"{"is_complete": false}"#).is_incomplete());
    let reason = parse(r#"{"incomplete_reason": "worker group evicted"}"#);
    assert!(reason.is_incomplete());
    assert_eq!(
        reason.incomplete_reason.as_deref(),
        Some("worker group evicted")
    );
    // An empty reason string is still a stated reason.
    assert!(parse(r#"{"incomplete_reason": ""}"#).is_incomplete());

    let invalid = parse(r#"{"runtime_submission_invalid_reasons": ["a", 7]}"#);
    assert!(invalid.is_invalid());
    assert!(!invalid.is_incomplete());
    assert_eq!(invalid.invalid_reasons, ["a", "7"]);
    assert!(!parse(r#"{"runtime_submission_invalid_reasons": []}"#).is_invalid());

    // Present with the wrong JSON type: unverifiable, which fails closed.
    for (json, member) in [
        (r#"{"was_cancelled": "no"}"#, "was_cancelled"),
        (r#"{"was_cancelled": null}"#, "was_cancelled"),
        (r#"{"is_complete": 1}"#, "is_complete"),
        (r#"{"incomplete_reason": 5}"#, "incomplete_reason"),
        (
            r#"{"runtime_submission_invalid_reasons": "bad"}"#,
            "runtime_submission_invalid_reasons",
        ),
    ] {
        let health = parse(json);
        assert_eq!(health.malformed, [member], "{json}");
        assert!(health.is_incomplete(), "{json}");
    }
    assert_eq!(
        parse("[]"),
        RunHealth::default(),
        "non-object roots are not metadata"
    );
}

#[test]
fn selected_summary_status_is_read_from_native_metadata() {
    let parse = |json: &str| RunHealth::from_summary(&serde_json::from_str(json).unwrap());
    let clean = parse(
        r#"{"was_cancelled": false, "metadata": {"aiperf_native": {
            "profile_artifact_contract": "agentx-1.0.12",
            "is_complete": true, "runtime_submission_invalid_reasons": []}}}"#,
    );
    assert_eq!(clean, RunHealth::default());

    let incomplete = parse(
        r#"{"metadata": {"aiperf_native": {
            "profile_artifact_contract": "agentx-1.0.12",
            "is_complete": false, "incomplete_reason": "worker group evicted",
            "runtime_submission_invalid_reasons": []}}}"#,
    );
    assert!(incomplete.is_incomplete());
    assert_eq!(
        incomplete.incomplete_reason.as_deref(),
        Some("worker group evicted")
    );

    let invalid = parse(
        r#"{"metadata": {"aiperf_native": {
            "profile_artifact_contract": "agentx-1.0.12",
            "is_complete": true, "runtime_submission_invalid_reasons": ["error rate"]}}}"#,
    );
    assert!(invalid.is_invalid());
    assert!(!invalid.is_incomplete());

    for (json, malformed) in [
        (
            r#"{"metadata": {"aiperf_native": {"is_complete": 1}}}"#,
            "is_complete",
        ),
        (
            r#"{"metadata": {"aiperf_native": {"runtime_submission_invalid_reasons": "bad"}}}"#,
            "runtime_submission_invalid_reasons",
        ),
        (
            r#"{"metadata": {"aiperf_native": null}}"#,
            "metadata.aiperf_native",
        ),
        (
            r#"{"metadata": {"aiperf_native": false}}"#,
            "metadata.aiperf_native",
        ),
        (
            r#"{"metadata": {"aiperf_native": 0}}"#,
            "metadata.aiperf_native",
        ),
        (
            r#"{"metadata": {"aiperf_native": "bad"}}"#,
            "metadata.aiperf_native",
        ),
        (
            r#"{"metadata": {"aiperf_native": []}}"#,
            "metadata.aiperf_native",
        ),
    ] {
        let health = parse(json);
        assert_eq!(health.malformed, [malformed], "{json}");
        assert!(health.is_incomplete(), "{json}");
    }
}

#[test]
fn non_object_metadata_is_malformed_not_absent() {
    let parse = |json: &str| RunHealth::from_summary(&serde_json::from_str(json).unwrap());
    for json in [
        r#"{"metadata": null}"#,
        r#"{"metadata": false}"#,
        r#"{"metadata": 0}"#,
        r#"{"metadata": "bad"}"#,
        r#"{"metadata": []}"#,
    ] {
        let health = parse(json);
        assert_eq!(health.malformed, ["metadata"], "{json}");
        assert!(health.is_incomplete(), "{json}");
    }

    // Older exports can omit metadata entirely, and an object without the
    // native namespace carries no status facts. Neither is malformed.
    for json in [
        r#"{}"#,
        r#"{"metadata": {}}"#,
        r#"{"metadata": {"unrelated": true}}"#,
    ] {
        assert_eq!(parse(json), RunHealth::default(), "{json}");
    }

    let rendered = render_status_pair(r#", "metadata": false"#, "");
    assert_eq!(
        verdict_column(&rendered),
        ["run incomplete", "run incomplete"],
        "{rendered}"
    );
    assert!(
        rendered.contains("Run status A: status unverifiable: malformed metadata."),
        "{rendered}"
    );
}

#[test]
fn selected_root_status_named_custom_metrics_are_not_status() {
    let health = RunHealth::from_summary(&serde_json::json!({
        "is_complete": {"unit": "requests", "avg": 1.0},
        "incomplete_reason": {"unit": "requests", "avg": 1.0},
        "runtime_submission_invalid_reasons": {"unit": "requests", "avg": 0.0},
        "metadata": {"aiperf_native": {
            "profile_artifact_contract": "agentx-1.0.12",
            "is_complete": true,
            "runtime_submission_invalid_reasons": []
        }}
    }));
    assert_eq!(health, RunHealth::default());
}

#[test]
fn non_selected_native_metadata_does_not_exempt_root_status() {
    for native in [
        serde_json::json!({}),
        serde_json::json!({"profile_artifact_contract": "native"}),
    ] {
        let health = RunHealth::from_summary(&serde_json::json!({
            "is_complete": {"unit": "requests", "avg": 1.0},
            "metadata": {"aiperf_native": native}
        }));
        assert!(health.is_incomplete(), "{native}");
    }
}

#[test]
fn conflicting_status_locations_fail_closed() {
    let parse = |json: &str| RunHealth::from_summary(&serde_json::from_str(json).unwrap());
    for json in [
        r#"{"is_complete": true, "metadata": {"aiperf_native": {"is_complete": false}}}"#,
        r#"{"is_complete": false, "metadata": {"aiperf_native": {"is_complete": true}}}"#,
        r#"{"was_cancelled": true, "metadata": {"aiperf_native": {"was_cancelled": false}}}"#,
    ] {
        assert!(parse(json).is_incomplete(), "{json}");
    }
    let reasons = parse(
        r#"{"incomplete_reason": "root", "metadata": {"aiperf_native": {
            "incomplete_reason": "nested", "runtime_submission_invalid_reasons": ["invalid"]}}}"#,
    );
    assert!(reasons.is_incomplete());
    assert!(reasons.is_invalid());
    assert_eq!(reasons.malformed, ["conflicting incomplete_reason"]);
}

#[test]
fn run_status_gate_precedence() {
    let incomplete = RunHealth {
        was_cancelled: true,
        ..RunHealth::default()
    };
    let invalid = RunHealth {
        invalid_reasons: vec!["x".to_owned()],
        ..RunHealth::default()
    };
    assert_eq!(
        run_admissibility(&[RunHealth::default(), RunHealth::default()]),
        RunAdmissibility::Admissible
    );
    assert_eq!(
        run_admissibility(&[RunHealth::default(), invalid]),
        RunAdmissibility::Invalid
    );
    let invalid = RunHealth {
        invalid_reasons: vec!["x".to_owned()],
        ..RunHealth::default()
    };
    assert_eq!(
        run_admissibility(&[incomplete, invalid]),
        RunAdmissibility::Incomplete,
        "an unfinished run outranks an invalid one"
    );
}

/// Failing control: a cancelled run on either side withholds both directional
/// verdicts but keeps the values, deltas and changes, names the side, and the
/// command still exits 0 (exit behavior is a product-review decision).
#[test]
fn cancelled_run_withholds_the_verdict_but_keeps_the_deltas() {
    for (a_extra, b_extra, side) in [
        (r#", "was_cancelled": true"#, "", "A"),
        ("", r#", "was_cancelled": true"#, "B"),
    ] {
        let rendered = render_status_pair(a_extra, b_extra);
        assert_eq!(
            verdict_column(&rendered),
            ["run incomplete", "run incomplete"],
            "{rendered}"
        );
        assert!(
            !rendered.contains("worse") && !rendered.contains("better"),
            "{rendered}"
        );
        assert!(
            rendered.contains(&format!(
                "Run status {side}: cancelled (was_cancelled: true)."
            )),
            "{rendered}"
        );
        assert!(
            rendered.contains("Performance verdicts withheld"),
            "{rendered}"
        );
        let rows = data_rows(&rendered);
        assert_eq!(
            cells(&rows[0])[2..6],
            ["50", "60", "+10", "+20.00%"],
            "deltas stay visible:\n{rendered}"
        );
        assert_eq!(
            cells(&rows[1])[2..6],
            ["100", "120", "+20", "+20.00%"],
            "{rendered}"
        );
    }
}

#[test]
fn incomplete_runs_withhold_the_verdict_and_name_the_reason() {
    let rendered = render_status_pair(r#", "is_complete": false"#, "");
    assert_eq!(
        verdict_column(&rendered),
        ["run incomplete", "run incomplete"],
        "{rendered}"
    );
    assert!(
        rendered.contains("Run status A: incomplete (is_complete: false)."),
        "{rendered}"
    );

    let rendered = render_status_pair(
        "",
        r#", "is_complete": false, "incomplete_reason": "worker group wg-2 evicted""#,
    );
    assert_eq!(
        verdict_column(&rendered),
        ["run incomplete", "run incomplete"],
        "{rendered}"
    );
    assert!(
        rendered.contains(
            "Run status B: incomplete (is_complete: false); \
             incomplete_reason: \"worker group wg-2 evicted\"."
        ),
        "{rendered}"
    );

    // A reason alone (no `is_complete` member) is enough.
    let rendered = render_status_pair(r#", "incomplete_reason": "cancelled early""#, "");
    assert_eq!(
        verdict_column(&rendered),
        ["run incomplete", "run incomplete"],
        "{rendered}"
    );
}

#[test]
fn runtime_invalid_runs_withhold_the_verdict_and_name_the_reasons() {
    let rendered = render_status_pair(
        "",
        r#", "runtime_submission_invalid_reasons": ["error rate above limit", "short run"]"#,
    );
    assert_eq!(
        verdict_column(&rendered),
        ["run invalid", "run invalid"],
        "{rendered}"
    );
    assert!(
        rendered.contains(
            "Run status B: runtime_submission_invalid_reasons: \
             error rate above limit; short run."
        ),
        "{rendered}"
    );
    let rows = data_rows(&rendered);
    assert_eq!(cells(&rows[0])[4..6], ["+10", "+20.00%"], "{rendered}");
}

#[test]
fn malformed_status_metadata_withholds_the_verdict_by_name() {
    let rendered = render_status_pair(r#", "was_cancelled": "false""#, "");
    assert_eq!(
        verdict_column(&rendered),
        ["run incomplete", "run incomplete"],
        "{rendered}"
    );
    assert!(
        rendered.contains("Run status A: status unverifiable: malformed was_cancelled."),
        "{rendered}"
    );
}

/// Run status outranks the workload gate in the verdict cell, and run status
/// leaves the workload note alone (it is emitted only for workload withholds).
#[test]
fn run_status_outranks_the_workload_gate() {
    let rendered = render_command(
        r#"{"request_latency": {"unit": "ms", "avg": 50.0}, "was_cancelled": true}"#,
        r#"{"request_latency": {"unit": "ms", "avg": 60.0}}"#,
    );
    // No workload declaration at all: unknown on its own, yet the run is the
    // stronger reason.
    assert_eq!(verdict_column(&rendered), ["run incomplete"], "{rendered}");
    assert!(!rendered.contains("workload unknown"), "{rendered}");
    assert!(!rendered.contains("cannot be established"), "{rendered}");

    let rendered = render_status_pair(
        r#", "was_cancelled": true"#,
        r#", "runtime_submission_invalid_reasons": ["x"]"#,
    );
    assert_eq!(
        verdict_column(&rendered),
        ["run incomplete", "run incomplete"],
        "{rendered}"
    );
    assert!(rendered.contains("Run status A:"), "{rendered}");
    assert!(
        rendered.contains("Run status B:"),
        "both sides are disclosed:\n{rendered}"
    );
}

/// Only directional verdicts are replaced. `same`, not-comparable, neutral,
/// unavailable and unit-mismatch rows keep their own labels, and a status line
/// is still printed when no verdict needed withholding.
#[test]
fn run_status_leaves_non_directional_verdicts_untouched() {
    let cancelled = r#", "was_cancelled": true"#;
    let rendered = render_command(
        &format!(
            r#"{{"time_to_first_token": {{"unit": "ms", "avg": 25.0}},
                "benchmark_duration": {{"unit": "sec", "avg": 10.0}},
                "num_images": {{"unit": "images", "avg": 1.0}},
                "request_latency": {{"unit": "ms", "avg": null}},
                "inter_chunk_latency": {{"unit": "ms", "avg": 1.0}},
                {MATCHING_WORKLOAD}{cancelled}}}"#
        ),
        &format!(
            r#"{{"time_to_first_token": {{"unit": "ms", "avg": 25.0}},
                "benchmark_duration": {{"unit": "sec", "avg": 20.0}},
                "num_images": {{"unit": "images", "avg": 2.0}},
                "request_latency": {{"unit": "ms", "avg": 5.0}},
                "inter_chunk_latency": {{"unit": "s", "avg": 1.0}},
                {MATCHING_WORKLOAD}}}"#
        ),
    );
    let by_tag: std::collections::BTreeMap<String, String> = data_rows(&rendered)
        .iter()
        .map(|row| {
            let cells = cells(row);
            (cells[0].to_owned(), (*cells.last().unwrap()).to_owned())
        })
        .collect();
    assert_eq!(by_tag["time_to_first_token"], "same", "{rendered}");
    assert_eq!(by_tag["benchmark_duration"], "not comparable", "{rendered}");
    assert_eq!(by_tag["num_images"], "", "{rendered}");
    assert_eq!(by_tag["request_latency"], "unavailable", "{rendered}");
    assert_eq!(by_tag["inter_chunk_latency"], "unit mismatch", "{rendered}");
    assert!(
        rendered.contains("Run status A: cancelled (was_cancelled: true)."),
        "{rendered}"
    );
    assert!(
        !rendered.contains("Performance verdicts withheld"),
        "no verdict was replaced, so no withholding sentence:\n{rendered}"
    );
}

/// The exit code is unchanged: a withheld pair is still a successful report.
#[test]
fn withheld_run_status_pair_still_exits_zero() {
    let dir = tempfile::tempdir().unwrap();
    let a = write_fixture(
        dir.path(),
        "a.json",
        r#"{"request_latency": {"unit": "ms", "avg": 50.0}, "was_cancelled": true,
            "runtime_submission_invalid_reasons": ["x"]}"#,
    );
    let b = write_fixture(
        dir.path(),
        "b.json",
        r#"{"request_latency": {"unit": "ms", "avg": 60.0}}"#,
    );
    let mut out = Vec::new();
    let code = super::run_into(
        &[a.display().to_string(), b.display().to_string()],
        &mut out,
        false,
    )
    .expect("a withheld pair is a report, not an error");
    assert_eq!(code, 0);
}

/// Hand-edited status text is escaped and each fragment is cut at the byte cap
/// on a character boundary; the list count is exact.
#[test]
fn status_reasons_are_escaped_and_bounded() {
    // 'é' is two bytes, so an odd cap would split it if cut by bytes naively.
    let long = "é".repeat(MAX_DISCLOSED_TEXT_BYTES);
    let reasons: Vec<String> = (0..MAX_DISCLOSED_ITEMS + 3)
        .map(|index| {
            if index == 0 {
                format!("bad\u{1b}[31m{long}")
            } else {
                format!("r{index}")
            }
        })
        .collect();
    let body = serde_json::json!({
        "request_latency": {"unit": "ms", "avg": 50.0},
        "runtime_submission_invalid_reasons": reasons,
    })
    .to_string();
    let rendered = render_command(&body, r#"{"request_latency": {"unit": "ms", "avg": 60.0}}"#);
    assert!(!rendered.contains('\u{1b}'), "{rendered:?}");
    assert!(rendered.contains("bad\\u{1b}[31m"), "{rendered}");
    assert!(rendered.contains("[truncated]"), "{rendered}");
    assert!(rendered.contains("(+3 more)"), "{rendered}");
    assert!(
        !rendered.contains("r64"),
        "the 65th reason is not named:\n{rendered}"
    );
    let status_line = rendered
        .lines()
        .find(|line| line.starts_with("Run status A"))
        .unwrap();
    assert!(
        status_line.len() < 64 * (MAX_DISCLOSED_TEXT_BYTES + 32),
        "bounded output, got {} bytes",
        status_line.len()
    );
}

// ---------------------------------------------------------------------------
// One-sided metrics are named, never silently dropped.
// ---------------------------------------------------------------------------

#[test]
fn one_sided_metrics_are_named_not_silently_dropped() {
    let rendered = render_command(
        &format!(
            r#"{{"request_latency": {{"unit": "ms", "avg": 50.0}},
                "only_in_a": {{"unit": "ms", "avg": 1.0}},
                "also_only_in_a": {{"unit": "ms", "avg": 1.0}},
                "error_summary": [], {MATCHING_WORKLOAD}}}"#
        ),
        &format!(
            r#"{{"request_latency": {{"unit": "ms", "avg": 60.0}},
                "only_in_b": {{"unit": "ms", "avg": 2.0}}, {MATCHING_WORKLOAD}}}"#
        ),
    );
    assert_eq!(
        verdict_column(&rendered),
        ["worse"],
        "shared row unchanged:\n{rendered}"
    );
    assert!(
        rendered.contains("Not compared: metrics only in A: also_only_in_a, only_in_a."),
        "{rendered}"
    );
    assert!(
        rendered.contains("Not compared: metrics only in B: only_in_b."),
        "{rendered}"
    );
    // Envelope members (no string `unit`) are not metrics and are not named.
    assert!(!rendered.contains("error_summary"), "{rendered}");
    assert!(!rendered.contains("input_config"), "{rendered}");
}

#[test]
fn a_shared_metric_missing_the_stat_on_either_side_is_named_for_that_side() {
    let rendered = render_command_with(
        &format!(
            r#"{{"request_latency": {{"unit": "ms", "p99": 50.0}},
                "request_throughput": {{"unit": "requests/sec", "p99": 100.0}},
                "time_to_first_token": {{"unit": "ms", "avg": 1.0}}, {MATCHING_WORKLOAD}}}"#
        ),
        &format!(
            r#"{{"request_latency": {{"unit": "ms", "p99": 60.0}},
                "request_throughput": {{"unit": "requests/sec", "avg": 120.0}},
                "time_to_first_token": {{"unit": "ms", "avg": 1.0}}, {MATCHING_WORKLOAD}}}"#
        ),
        Some("p99"),
    );
    assert_eq!(verdict_column(&rendered), ["worse"], "{rendered}");
    assert!(
        rendered.contains(
            "Not compared: shared metrics lacking the \"p99\" stat in A: time_to_first_token."
        ),
        "{rendered}"
    );
    assert!(
        rendered.contains(
            "Not compared: shared metrics lacking the \"p99\" stat in B: \
             request_throughput, time_to_first_token."
        ),
        "{rendered}"
    );
}

/// Identical metric sets disclose nothing, so a clean pair renders as before.
#[test]
fn matched_metric_sets_add_no_disclosure_line() {
    let rendered = render_status_pair("", "");
    assert!(!rendered.contains("Not compared"), "{rendered}");
}

#[test]
fn one_sided_metric_lists_are_escaped_and_bounded() {
    let mut a = serde_json::Map::new();
    a.insert(
        "request_latency".to_owned(),
        serde_json::json!({"unit": "ms", "avg": 1.0}),
    );
    for index in 0..MAX_DISCLOSED_ITEMS + 5 {
        a.insert(
            format!("extra_{index:03}"),
            serde_json::json!({"unit": "ms", "avg": 1.0}),
        );
    }
    a.insert(
        format!(
            "evil\n\u{1b}]0;title{}",
            "x".repeat(MAX_DISCLOSED_TEXT_BYTES * 2)
        ),
        serde_json::json!({"unit": "ms", "avg": 1.0}),
    );
    let rendered = render_command(
        &serde_json::Value::Object(a).to_string(),
        r#"{"request_latency": {"unit": "ms", "avg": 2.0}}"#,
    );
    assert!(!rendered.contains('\u{1b}'), "{rendered:?}");
    assert!(rendered.contains("(+6 more)"), "{rendered}");
    assert!(rendered.contains("evil\\n\\u{1b}]0;title"), "{rendered}");
    assert!(rendered.contains("[truncated]"), "{rendered}");
}
