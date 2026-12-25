// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! `comparison.txt` producer.
//!
//! Mirrors `aiperf.dataset.agentic_code_gen.reporting.comparison.render_comparison_text`
//! from the upstream Python implementation, which is rich-free (only `str.format`
//! and integer/float printing). The order of `w()` calls and the exact `"{:,.0f}"`
//! format strings determine the byte output.

use std::fmt::Write as _;
use std::path::Path;

use aiperf_core::fsio::number_format::{comma_fixed, comma_u64};
use serde_json::Value;

use super::report::PercentileStats;

const TITLE: &str = "Agentic Code Session Profile: Target vs Synthesized Dataset";
const SEP: &str = "============================================================";

/// Render the shareable target-vs-dataset comparison text after count validation.
fn render_comparison_text(
    quality: &Value,
    session_duration_stats: Option<&PercentileStats>,
) -> String {
    let cfg = &quality["config_summary"];
    let ovt = &quality["observed_vs_target"];
    let sess = &quality["session_stats"];
    let ends = &quality["session_end_stats"];

    let total_sessions = ends["total_sessions"].as_u64().unwrap_or(0);
    let total_turns = ovt
        .get("generation_length")
        .and_then(|g| g.get("observed"))
        .and_then(|o| o.get("count"))
        .and_then(Value::as_u64)
        .unwrap_or(0);

    let mut out = String::new();
    w(&mut out, TITLE);
    w(&mut out, SEP);
    w(&mut out, "");
    let total_sessions_str = comma_u64(total_sessions);
    let total_turns_str = comma_u64(total_turns);
    writeln!(
        &mut out,
        "{total_sessions_str} sessions | {total_turns_str} turns | block_size={}",
        cfg["block_size"]
    )
    .ok();
    w(&mut out, "");
    w(
        &mut out,
        &format!(
            "{:<40} {:>12} {:>12} {:>8}",
            "", "Target", "Dataset", "Error"
        ),
    );
    w(&mut out, &"-".repeat(76));

    metric_block(&mut out, "Initial Context (tokens)", "initial_context", ovt);
    w(&mut out, "");
    metric_block(&mut out, "New Tokens Per Turn", "new_tokens_per_turn", ovt);
    w(&mut out, "");

    // Generation Length (tokens) — also p05/p99 with literal targets.
    let gen_metric = &ovt["generation_length"];
    let gen_obs = &gen_metric["observed"];
    w(&mut out, "Generation Length (tokens)");
    row(
        &mut out,
        "mean",
        gen_metric.get("target_mean").and_then(Value::as_f64),
        gen_obs.get("mean").and_then(Value::as_f64),
        gen_metric.get("pct_error_mean").and_then(Value::as_f64),
    );
    row(
        &mut out,
        "median",
        gen_metric.get("target_median").and_then(Value::as_f64),
        gen_obs.get("median").and_then(Value::as_f64),
        gen_metric.get("pct_error_median").and_then(Value::as_f64),
    );
    row(
        &mut out,
        "p05",
        Some(30.0),
        gen_obs.get("p05").and_then(Value::as_f64),
        None,
    );
    row(
        &mut out,
        "p99",
        Some(3_750.0),
        gen_obs.get("p99").and_then(Value::as_f64),
        None,
    );
    w(&mut out, "");

    // Prompt
    w(&mut out, "Prompt");
    let mpt = cfg["max_prompt_tokens"].as_i64().unwrap_or(0);
    let mpt_str = aiperf_core::fsio::number_format::comma_int(mpt);
    writeln!(
        &mut out,
        "  {:<38}{:>12}{:>12}",
        "max_prompt_tokens", mpt_str, mpt_str
    )
    .ok();
    w(&mut out, "");

    w(&mut out, "Additional Dataset Statistics");
    w(&mut out, &"-".repeat(76));

    w(&mut out, "Turns Per Session");
    for label in ["mean", "median", "p05", "p25", "p75", "p95", "p99"] {
        let val = sess.get(label).and_then(Value::as_f64).unwrap_or(0.0);
        writeln!(&mut out, "  {:<38}{:>12}{:>12.1}", label, "-", val).ok();
    }
    w(&mut out, "");

    if let Some(delay) = ovt
        .get("inter_turn_delay_ms")
        .and_then(|d| d.get("observed"))
        && !delay.is_null()
    {
        w(&mut out, "Inter-Turn Delay (ms)");
        for label in ["mean", "median", "p05", "p95"] {
            let val = delay.get(label).and_then(Value::as_f64).unwrap_or(0.0);
            let val_str = comma_int(val);
            writeln!(&mut out, "  {:<38}{:>12}{:>12}", label, "-", val_str).ok();
        }
        let af = cfg
            .get("inter_turn_delay_agentic_fraction")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let am = cfg
            .get("inter_turn_delay_agentic_mean_ms")
            .and_then(Value::as_f64)
            .unwrap_or(0.0)
            / 1000.0;
        let hm = cfg
            .get("inter_turn_delay_human_mean_ms")
            .and_then(Value::as_f64)
            .unwrap_or(0.0)
            / 1000.0;
        let af_pct = bank_round(af * 100.0) as i64;
        let one_minus_af_pct = bank_round((1.0 - af) * 100.0) as i64;
        let am_s = bank_round(am) as i64;
        let hm_s = bank_round(hm) as i64;
        writeln!(
            &mut out,
            "  ({af_pct}% agentic ~{am_s}s, {one_minus_af_pct}% human ~{hm_s}s)"
        )
        .ok();
        w(&mut out, "");
    }

    if let Some(sd) = session_duration_stats {
        let prefill_s = comma_int(20_000.0_f64);
        let decode_s = comma_int(60.0_f64);
        writeln!(
            &mut out,
            "Session Duration (estimated @ {prefill_s} prefill tok/s, {decode_s} decode tok/s)"
        )
        .ok();
        writeln!(&mut out, "  {:<38}{:>12}{:>12.1} min", "mean", "-", sd.mean).ok();
        writeln!(
            &mut out,
            "  {:<38}{:>12}{:>12.1} min",
            "median", "-", sd.median
        )
        .ok();
        w(&mut out, "");
    }

    w(&mut out, "Session Endings");
    writeln!(
        &mut out,
        "  {:<38}{:>12}{:>12}",
        "forced retires (hit context limit)",
        "-",
        ends["forced_retires"].as_u64().unwrap_or(0)
    )
    .ok();
    writeln!(
        &mut out,
        "  {:<38}{:>12}{:>12}",
        "probabilistic resets",
        "-",
        ends["probabilistic_resets"].as_u64().unwrap_or(0)
    )
    .ok();
    writeln!(
        &mut out,
        "  {:<38}{:>12}{:>12}",
        "restart splits",
        "-",
        ends.get("restart_splits")
            .and_then(Value::as_u64)
            .unwrap_or(0)
    )
    .ok();

    out
}

fn w(out: &mut String, line: &str) {
    out.push_str(line);
    out.push('\n');
}

fn metric_block(out: &mut String, label: &str, key: &str, ovt: &Value) {
    w(out, label);
    let metric = ovt.get(key).cloned().unwrap_or(Value::Null);
    let observed = metric.get("observed").cloned().unwrap_or(Value::Null);
    row(
        out,
        "mean",
        metric.get("target_mean").and_then(Value::as_f64),
        observed.get("mean").and_then(Value::as_f64),
        metric.get("pct_error_mean").and_then(Value::as_f64),
    );
    row(
        out,
        "median",
        metric.get("target_median").and_then(Value::as_f64),
        observed.get("median").and_then(Value::as_f64),
        metric.get("pct_error_median").and_then(Value::as_f64),
    );
}

fn row(
    out: &mut String,
    label: &str,
    target: Option<f64>,
    observed: Option<f64>,
    pct_err: Option<f64>,
) {
    let target_str = match target {
        Some(v) => format!("{:>12}", comma_int(v)),
        None => format!("{:>12}", "-"),
    };
    let observed_str = match observed {
        Some(v) => format!("{:>12}", comma_fixed(v, 1)),
        None => format!("{:>12}", "-"),
    };
    let err_suffix = match pct_err {
        None => String::new(),
        Some(p) => {
            let sign = if observed.is_none()
                || target.is_none()
                || p.abs() == 0.0
                || observed.unwrap_or(0.0) >= target.unwrap_or(0.0)
            {
                "+"
            } else {
                "-"
            };
            format!("  {}{:.1}%", sign, p.abs())
        }
    };
    writeln!(
        out,
        "  {:38}{}{}{}",
        label, target_str, observed_str, err_suffix
    )
    .ok();
}

/// Match the oracle's count contract: required fields reject absence and
/// malformed values; only these two optional fields default to zero when absent.
fn validate_comparison_counts(quality: &Value, quality_path: &Path) -> anyhow::Result<()> {
    let required_u64 = |pointer: &str, field: &str| -> anyhow::Result<()> {
        if quality.pointer(pointer).and_then(Value::as_u64).is_some() {
            return Ok(());
        }
        Err(anyhow::anyhow!(
            "{}: required count `{field}` is absent or is not a non-negative integer",
            quality_path.display()
        ))
    };
    for (pointer, field) in [
        (
            "/session_end_stats/total_sessions",
            "session_end_stats.total_sessions",
        ),
        (
            "/session_end_stats/forced_retires",
            "session_end_stats.forced_retires",
        ),
        (
            "/session_end_stats/probabilistic_resets",
            "session_end_stats.probabilistic_resets",
        ),
    ] {
        required_u64(pointer, field)?;
    }
    if !quality
        .pointer("/config_summary/max_prompt_tokens")
        .and_then(Value::as_i64)
        .is_some_and(|value| value >= 0)
    {
        return Err(anyhow::anyhow!(
            "{}: required count `config_summary.max_prompt_tokens` is absent or is not a non-negative integer",
            quality_path.display()
        ));
    }
    if quality
        .pointer("/config_summary/block_size")
        .and_then(Value::as_u64)
        .is_none()
    {
        return Err(anyhow::anyhow!(
            "{}: required integer `config_summary.block_size` is absent or is not a non-negative integer",
            quality_path.display()
        ));
    }
    for field in ["observed_vs_target", "session_stats"] {
        if !quality.get(field).is_some_and(Value::is_object) {
            return Err(anyhow::anyhow!(
                "{}: required object `{field}` is absent or is not an object",
                quality_path.display()
            ));
        }
    }
    for (pointer, field) in [
        (
            "/observed_vs_target/generation_length/observed/count",
            "observed_vs_target.generation_length.observed.count",
        ),
        (
            "/session_end_stats/restart_splits",
            "session_end_stats.restart_splits",
        ),
    ] {
        let malformed = || {
            anyhow::anyhow!(
                "{}: optional count `{field}` is not a non-negative integer, or one of its ancestors is not an object",
                quality_path.display()
            )
        };
        let mut container = quality;
        let mut segments = pointer.trim_start_matches('/').split('/').peekable();
        while let Some(segment) = segments.next() {
            let Some(object) = container.as_object() else {
                return Err(malformed());
            };
            let Some(value) = object.get(segment) else {
                // A missing key short-circuits the oracle's chained `.get`
                // defaults, but a present non-object ancestor does not.
                break;
            };
            if segments.peek().is_none() {
                if value.as_u64().is_none() {
                    return Err(malformed());
                }
                break;
            }
            container = value;
        }
    }
    Ok(())
}

/// Read `quality.json` and write `comparison.txt` next to it.
pub fn write_comparison(
    quality_path: &Path,
    output_path: &Path,
    session_duration_stats: Option<&PercentileStats>,
) -> anyhow::Result<()> {
    let bytes = std::fs::read(quality_path)
        .map_err(|e| anyhow::anyhow!("failed to read {}: {e}", quality_path.display()))?;
    let quality: Value = serde_json::from_slice(&bytes)
        .map_err(|e| anyhow::anyhow!("quality.json is not valid JSON: {e}"))?;
    validate_comparison_counts(&quality, quality_path)?;
    let text = render_comparison_text(&quality, session_duration_stats);
    std::fs::write(output_path, text)
        .map_err(|e| anyhow::anyhow!("failed to write {}: {e}", output_path.display()))?;
    Ok(())
}

/// Python's `{:,.0f}` thousands separator for whole-number f64 input: round,
/// then group via the shared `aiperf_core::fsio::number_format` helper.
fn comma_int(v: f64) -> String {
    aiperf_core::fsio::number_format::comma_int(v.round() as i64)
}

/// Python's `round()` uses banker's rounding (round-half-to-even), whereas
/// Rust's `f64::round()` rounds half-away-from-zero. Copy of Python semantics
/// for the handful of values where Python's `:.0f` was the source of truth.
fn bank_round(v: f64) -> f64 {
    let r = v.round();
    // f64::round() matches Python for non-half cases; the only divergence is
    // at exact half-step boundaries. Detect and snap to the even neighbor.
    if (v - r).abs() == 0.5 {
        if v.is_sign_positive() {
            (v.floor() / 2.0).round() * 2.0
        } else {
            -(v.abs().floor() / 2.0).round() * 2.0
        }
    } else {
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn quality_document() -> Value {
        json!({
            "config_summary": {"block_size": 512, "max_prompt_tokens": 128},
            "observed_vs_target": {
                "generation_length": {"observed": {"count": 4}}
            },
            "session_stats": {},
            "session_end_stats": {
                "total_sessions": 1,
                "forced_retires": 0,
                "probabilistic_resets": 0,
                "restart_splits": 0
            }
        })
    }

    fn remove_field(quality: &mut Value, pointer: &str) {
        let (parent, field) = pointer.rsplit_once('/').unwrap();
        quality
            .pointer_mut(parent)
            .and_then(Value::as_object_mut)
            .unwrap()
            .remove(field);
    }

    #[test]
    fn malformed_required_count_errors_with_field_and_file() {
        let directory = tempfile::tempdir().unwrap();
        let quality_path = directory.path().join("quality.json");
        let output_path = directory.path().join("comparison.txt");
        let mut quality = quality_document();
        quality["session_end_stats"]["total_sessions"] = json!("1");
        std::fs::write(&quality_path, serde_json::to_vec(&quality).unwrap()).unwrap();

        let error = match write_comparison(&quality_path, &output_path, None) {
            Ok(()) => panic!(
                "malformed total_sessions rendered this artifact:\n{}",
                std::fs::read_to_string(&output_path).unwrap()
            ),
            Err(error) => error,
        };
        let message = format!("{error:#}");
        assert!(
            message.contains("session_end_stats.total_sessions"),
            "{message}"
        );
        assert!(
            message.contains(&quality_path.display().to_string()),
            "{message}"
        );
        assert!(!output_path.exists());
    }

    #[test]
    fn every_required_count_is_required() {
        for pointer in [
            "/session_end_stats/total_sessions",
            "/config_summary/max_prompt_tokens",
            "/config_summary/block_size",
            "/session_end_stats/forced_retires",
            "/session_end_stats/probabilistic_resets",
        ] {
            let directory = tempfile::tempdir().unwrap();
            let quality_path = directory.path().join("quality.json");
            let output_path = directory.path().join("comparison.txt");
            let mut quality = quality_document();
            remove_field(&mut quality, pointer);
            std::fs::write(&quality_path, serde_json::to_vec(&quality).unwrap()).unwrap();

            let error = write_comparison(&quality_path, &output_path, None)
                .expect_err("missing required count must fail");
            let message = format!("{error:#}");
            let field = pointer.trim_start_matches('/').replace('/', ".");
            assert!(message.contains(&field), "{message}");
            assert!(
                message.contains(&quality_path.display().to_string()),
                "{message}"
            );
            assert!(!output_path.exists());
        }
    }

    #[test]
    fn malformed_block_size_errors() {
        for malformed in [Value::Null, json!("512"), json!(-1), json!([])] {
            let directory = tempfile::tempdir().unwrap();
            let quality_path = directory.path().join("quality.json");
            let output_path = directory.path().join("comparison.txt");
            let mut quality = quality_document();
            quality["config_summary"]["block_size"] = malformed;
            std::fs::write(&quality_path, serde_json::to_vec(&quality).unwrap()).unwrap();

            let error = write_comparison(&quality_path, &output_path, None)
                .expect_err("malformed block_size must fail");
            let message = format!("{error:#}");
            assert!(message.contains("config_summary.block_size"), "{message}");
            assert!(
                message.contains(&quality_path.display().to_string()),
                "{message}"
            );
            assert!(!output_path.exists());
        }
    }

    #[test]
    fn malformed_oracle_defaulted_counts_error() {
        for pointer in [
            "/observed_vs_target/generation_length/observed/count",
            "/session_end_stats/restart_splits",
        ] {
            let directory = tempfile::tempdir().unwrap();
            let quality_path = directory.path().join("quality.json");
            let output_path = directory.path().join("comparison.txt");
            let mut quality = quality_document();
            *quality.pointer_mut(pointer).unwrap() = json!("0");
            std::fs::write(&quality_path, serde_json::to_vec(&quality).unwrap()).unwrap();

            let error = write_comparison(&quality_path, &output_path, None)
                .expect_err("malformed optional count must fail");
            let message = format!("{error:#}");
            let field = pointer.trim_start_matches('/').replace('/', ".");
            assert!(message.contains(&field), "{message}");
            assert!(
                message.contains(&quality_path.display().to_string()),
                "{message}"
            );
            assert!(!output_path.exists());
        }
    }

    #[test]
    fn malformed_optional_count_ancestors_error() {
        for pointer in [
            "/observed_vs_target",
            "/observed_vs_target/generation_length",
            "/observed_vs_target/generation_length/observed",
        ] {
            for malformed in [Value::Null, json!(7), json!([])] {
                let directory = tempfile::tempdir().unwrap();
                let quality_path = directory.path().join("quality.json");
                let output_path = directory.path().join("comparison.txt");
                let mut quality = quality_document();
                *quality.pointer_mut(pointer).unwrap() = malformed;
                std::fs::write(&quality_path, serde_json::to_vec(&quality).unwrap()).unwrap();

                let error = write_comparison(&quality_path, &output_path, None)
                    .expect_err("malformed optional-count ancestor must fail");
                let message = format!("{error:#}");
                if pointer == "/observed_vs_target" {
                    assert!(
                        message.contains("required object `observed_vs_target`"),
                        "{message}"
                    );
                } else {
                    assert!(
                        message.contains("observed_vs_target.generation_length.observed.count"),
                        "{message}"
                    );
                    assert!(
                        message.contains("one of its ancestors is not an object"),
                        "{message}"
                    );
                }
                assert!(
                    message.contains(&quality_path.display().to_string()),
                    "{message}"
                );
                assert!(!output_path.exists());
            }
        }
    }

    #[test]
    fn required_top_level_objects_are_validated() {
        for field in ["observed_vs_target", "session_stats"] {
            for malformed in [None, Some(Value::Null), Some(json!(7)), Some(json!([]))] {
                let directory = tempfile::tempdir().unwrap();
                let quality_path = directory.path().join("quality.json");
                let output_path = directory.path().join("comparison.txt");
                let mut quality = quality_document();
                if let Some(value) = malformed {
                    quality[field] = value;
                } else {
                    quality.as_object_mut().unwrap().remove(field);
                }
                std::fs::write(&quality_path, serde_json::to_vec(&quality).unwrap()).unwrap();

                let error = write_comparison(&quality_path, &output_path, None)
                    .expect_err("missing or malformed required object must fail");
                let message = format!("{error:#}");
                assert!(
                    message.contains(&format!("required object `{field}`")),
                    "{message}"
                );
                assert!(
                    message.contains(&quality_path.display().to_string()),
                    "{message}"
                );
                assert!(!output_path.exists());
            }
        }
    }

    #[test]
    fn absent_oracle_defaulted_count_ancestors_remain_zero() {
        for pointer in [
            "/observed_vs_target/generation_length/observed/count",
            "/observed_vs_target/generation_length/observed",
            "/observed_vs_target/generation_length",
        ] {
            let directory = tempfile::tempdir().unwrap();
            let quality_path = directory.path().join("quality.json");
            let output_path = directory.path().join("comparison.txt");
            let mut quality = quality_document();
            remove_field(&mut quality, pointer);
            std::fs::write(&quality_path, serde_json::to_vec(&quality).unwrap()).unwrap();

            write_comparison(&quality_path, &output_path, None).unwrap();
            let rendered = std::fs::read_to_string(&output_path).unwrap();
            assert!(rendered.contains("0 turns"), "{rendered}");
        }
    }

    #[test]
    fn integer_counts_render_without_float_rounding_or_saturation() {
        let directory = tempfile::tempdir().unwrap();
        let quality_path = directory.path().join("quality.json");
        let output_path = directory.path().join("comparison.txt");
        let mut quality = quality_document();
        quality["session_end_stats"]["total_sessions"] = json!(9_007_199_254_740_993_u64);
        quality["observed_vs_target"]["generation_length"]["observed"]["count"] = json!(u64::MAX);
        quality["config_summary"]["max_prompt_tokens"] = json!(9_007_199_254_740_993_i64);
        std::fs::write(&quality_path, serde_json::to_vec(&quality).unwrap()).unwrap();

        write_comparison(&quality_path, &output_path, None).unwrap();
        let rendered = std::fs::read_to_string(&output_path).unwrap();
        assert!(
            rendered.contains("9,007,199,254,740,993 sessions | 18,446,744,073,709,551,615 turns"),
            "{rendered}"
        );
        let prompt = rendered
            .lines()
            .find(|line| line.contains("max_prompt_tokens"))
            .unwrap();
        assert_eq!(prompt.matches("9,007,199,254,740,993").count(), 2);
    }

    #[test]
    fn absent_oracle_defaulted_counts_remain_zero() {
        let directory = tempfile::tempdir().unwrap();
        let quality_path = directory.path().join("quality.json");
        let output_path = directory.path().join("comparison.txt");
        let mut quality = quality_document();
        remove_field(
            &mut quality,
            "/observed_vs_target/generation_length/observed/count",
        );
        remove_field(&mut quality, "/session_end_stats/restart_splits");
        std::fs::write(&quality_path, serde_json::to_vec(&quality).unwrap()).unwrap();

        write_comparison(&quality_path, &output_path, None).unwrap();
        let rendered = std::fs::read_to_string(&output_path).unwrap();
        assert!(rendered.contains("0 turns"), "{rendered}");
        let restart_splits = rendered
            .lines()
            .find(|line| line.contains("restart splits"))
            .unwrap();
        assert_eq!(restart_splits.split_whitespace().last(), Some("0"));
    }
}
