// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Mooncake trace analysis for `aiperf analyze-trace`.
//!
//! Percentiles use linear interpolation and standard deviation uses the
//! population formula to preserve the command's JSON contract.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use aiperf_workloads::dataset::pydantic_lax::{lax_number_i64, lax_vec_number_i64};
use serde::Serialize;

use crate::stats::percentile_linear as percentile;

#[derive(Serialize)]
struct MetricStats {
    mean: f64,
    std_dev: f64,
    min: f64,
    p25: f64,
    median: f64,
    p75: f64,
    max: f64,
}

/// Field order is part of the serialized report contract.
#[derive(Serialize)]
struct AnalysisStats {
    total_requests: usize,
    unique_prefixes: usize,
    num_prefix_groups: usize,
    cache_hit_rate: f64,
    min_isl: i64,
    max_isl: i64,
    avg_isl: f64,
    min_osl: i64,
    max_osl: i64,
    avg_osl: f64,
    prefix_reuse_ratio: f64,
    isl_stats: Option<MetricStats>,
    osl_stats: Option<MetricStats>,
    context_length_stats: Option<MetricStats>,
    unique_prompt_length_stats: Option<MetricStats>,
    hit_rate_stats: Option<MetricStats>,
}

/// Lengths accept integral JSON floats through the dataset-owned numeric arm
/// of pydantic-lax coercion. At oracle pin `62510dc2b`, raw lengths are read at
/// `prefix_analyzer.py:97-98`; the extrema become pydantic `int` fields at
/// `synthesis/models.py:40-41,43-44`, so a fractional length that is the column
/// min or max fails upstream too.
///
/// This is deliberately narrower than the oracle analyzer, not its complete
/// boundary. Every fractional length is refused, including one that is neither
/// the column min nor max: upstream only the extrema pass through those `int`
/// fields (`prefix_analyzer.py:197-202`) while every other statistic is cast to
/// `float` (`prefix_analyzer.py:153-177`), so a trace carrying `1`, `2.5`, `3`
/// analyzes there. Boolean lengths are refused even in mixed boolean/numeric
/// traces that numpy can analyze upstream. Quoted lengths also refuse (the
/// oracle sums raw lengths at `prefix_analyzer.py:199`, before pydantic). Hash
/// ids are opaque keys upstream (`prefix_analyzer.py:99,104-116`), not pydantic
/// ints; the native requires an array of number-only i64 values, refusing
/// fractional, out-of-range, boolean, string and null elements and an explicit
/// null container. Missing fields retain their defaults. Float bounds share the
/// owner's open interval `(-2^63, 2^63)`; rejecting `-2^63.0` for hash ids is
/// also a deliberate narrowing.
#[derive(serde::Deserialize)]
struct TraceRecord {
    #[serde(default, deserialize_with = "lax_number_i64")]
    input_length: i64,
    #[serde(default, deserialize_with = "lax_number_i64")]
    output_length: i64,
    #[serde(default, deserialize_with = "lax_vec_number_i64")]
    hash_ids: Vec<i64>,
}

fn metric_stats(values: &[f64]) -> Option<MetricStats> {
    if values.is_empty() {
        return None;
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    Some(MetricStats {
        mean,
        std_dev: var.sqrt(),
        min: sorted[0],
        p25: percentile(&sorted, 25.0),
        median: percentile(&sorted, 50.0),
        p75: percentile(&sorted, 75.0),
        max: sorted[sorted.len() - 1],
    })
}

fn analyze(records: &[TraceRecord], block_size: i64) -> AnalysisStats {
    let isls: Vec<i64> = records.iter().map(|r| r.input_length).collect();
    let osls: Vec<i64> = records.iter().map(|r| r.output_length).collect();
    let hash_ids_per_trace: Vec<&[i64]> = records.iter().map(|r| r.hash_ids.as_slice()).collect();

    let mut prefix_counter: HashMap<Vec<i64>, u64> = HashMap::new();
    let mut hash_position_counter: HashMap<(usize, i64), u64> = HashMap::new();
    for hash_ids in &hash_ids_per_trace {
        for i in 1..=hash_ids.len() {
            *prefix_counter.entry(hash_ids[..i].to_vec()).or_insert(0) += 1;
        }
        for (pos, &hid) in hash_ids.iter().enumerate() {
            *hash_position_counter.entry((pos, hid)).or_insert(0) += 1;
        }
    }

    let repeated: HashSet<(usize, i64)> = hash_position_counter
        .iter()
        .filter(|(_, c)| **c > 1)
        .map(|(k, _)| *k)
        .collect();
    // `i128`, not `i64`: the oracle multiplies and subtracts unbounded Python
    // integers (`prefix_analyzer.py:147-148`), so `repeated_count * block_size`
    // can exceed `i64::MAX` for an extreme `--block-size` and the subtraction
    // can then go negative. Saturating to `i64` would report a context length
    // the oracle never produces and collapse the negative unique prompt length
    // to 0. `i128` spans the product of two non-negative `i64`s exactly; the
    // stats are rendered as `f64` either way.
    let mut context_lengths: Vec<i128> = Vec::with_capacity(records.len());
    let mut unique_prompt_lengths: Vec<i128> = Vec::with_capacity(records.len());
    for (&isl, hash_ids) in isls.iter().zip(&hash_ids_per_trace) {
        if hash_ids.is_empty() {
            context_lengths.push(0);
            unique_prompt_lengths.push(i128::from(isl));
            continue;
        }
        let all_repeated = hash_ids
            .iter()
            .enumerate()
            .all(|(pos, &hid)| repeated.contains(&(pos, hid)));
        let (context_len, unique_len) = if all_repeated {
            (i128::from(isl), 0)
        } else {
            let repeated_count = hash_ids
                .iter()
                .enumerate()
                .filter(|(pos, hid)| repeated.contains(&(*pos, **hid)))
                .count() as i128;
            let context = repeated_count * i128::from(block_size);
            (context, i128::from(isl) - context)
        };
        context_lengths.push(context_len);
        unique_prompt_lengths.push(unique_len);
    }

    // The first unseen block defines the hit fraction for an infinite cache.
    let mut seen: HashSet<i64> = HashSet::new();
    let mut hit_rates: Vec<f64> = Vec::new();
    for hash_ids in &hash_ids_per_trace {
        if hash_ids.is_empty() {
            continue;
        }
        let first_unseen = hash_ids
            .iter()
            .position(|hid| !seen.contains(hid))
            .unwrap_or(hash_ids.len());
        hit_rates.push(first_unseen as f64 / hash_ids.len() as f64);
        seen.extend(hash_ids.iter().copied());
    }

    let mut first_block_counts: HashMap<i64, u64> = HashMap::new();
    for hash_ids in &hash_ids_per_trace {
        if let Some(&first) = hash_ids.first() {
            *first_block_counts.entry(first).or_insert(0) += 1;
        }
    }
    let num_prefix_groups = first_block_counts.values().filter(|&&c| c > 1).count();

    let total_prefix: u64 = prefix_counter.values().sum();
    let reused_prefix: u64 = prefix_counter.values().filter(|&&c| c > 1).sum();
    let prefix_reuse_ratio = if total_prefix > 0 {
        reused_prefix as f64 / total_prefix as f64
    } else {
        0.0
    };

    let total = isls.len();
    let cache_hit_rate = if hit_rates.is_empty() {
        0.0
    } else {
        hit_rates.iter().sum::<f64>() / hit_rates.len() as f64
    };
    let as_f64 = |v: &[i64]| v.iter().map(|&x| x as f64).collect::<Vec<_>>();
    let as_f64_wide = |v: &[i128]| v.iter().map(|&x| x as f64).collect::<Vec<_>>();
    // Sum in `f64`, not `i64`: two near-`i64::MAX` lengths would otherwise
    // overflow (panic in debug, wrap negative in release) and emit an `avg_isl`
    // that violates the oracle's `ge=0` `AnalysisStats` contract.
    let avg = |v: &[i64]| {
        if v.is_empty() {
            0.0
        } else {
            v.iter().map(|&x| x as f64).sum::<f64>() / v.len() as f64
        }
    };

    AnalysisStats {
        total_requests: total,
        unique_prefixes: prefix_counter.len(),
        num_prefix_groups,
        cache_hit_rate,
        min_isl: isls.iter().copied().min().unwrap_or(0),
        max_isl: isls.iter().copied().max().unwrap_or(0),
        avg_isl: avg(&isls),
        min_osl: osls.iter().copied().min().unwrap_or(0),
        max_osl: osls.iter().copied().max().unwrap_or(0),
        avg_osl: avg(&osls),
        prefix_reuse_ratio,
        isl_stats: metric_stats(&as_f64(&isls)),
        osl_stats: metric_stats(&as_f64(&osls)),
        context_length_stats: metric_stats(&as_f64_wide(&context_lengths)),
        unique_prompt_length_stats: metric_stats(&as_f64_wide(&unique_prompt_lengths)),
        hit_rate_stats: metric_stats(&hit_rates),
    }
}

/// Render a record parse failure so it locates the row in the *file*.
///
/// Each JSONL record is parsed on its own, so `serde_json`'s own position is
/// relative to that one record: its line is always `1`. Presenting that next to
/// the file line reads as a contradiction (`bad trace line 3 … at line 1`), and
/// on its own it sends the reader to the first row of a trace that may have
/// thousands. The file line is what locates the row, so it is named first and
/// serde's record-relative line is dropped; its column stays, because within a
/// single-line record the column is the position the reader needs.
fn record_parse_error(file_line: usize, error: &serde_json::Error) -> String {
    let rendered = error.to_string();
    let suffix = format!(" at line {} column {}", error.line(), error.column());
    let detail = rendered.strip_suffix(&suffix).unwrap_or(&rendered);
    format!(
        "bad trace line {file_line} at column {}: {detail}",
        error.column()
    )
}

/// Read and validate a JSONL trace.
///
/// Negative lengths are refused before any analysis runs. The oracle's
/// `AnalysisStats` declares its six top-level ISL/OSL statistics `ge=0`
/// (`AnalysisStats` in the oracle's pydantic models), so a negative `input_length` or
/// `output_length` makes report construction raise inside `analyze_file` —
/// before the console report or the `--output-file` artifact is produced. The
/// native fails closed with the same exit class (exit 1, no artifact) instead of
/// emitting a report whose `min_isl`/`min_osl` are negative, which would violate
/// the artifact contract rather than merely present a different error shape.
///
/// Both refusals name the 1-based line of the *file*, so a bad row in a long
/// trace is locatable.
fn read_trace(path: &std::path::Path) -> anyhow::Result<Vec<TraceRecord>> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| anyhow::anyhow!("failed to read {}: {e}", path.display()))?;
    let mut records = Vec::new();
    for (index, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let record = serde_json::from_str::<TraceRecord>(line)
            .map_err(|error| anyhow::anyhow!("{}", record_parse_error(index + 1, &error)))?;
        if record.input_length < 0 || record.output_length < 0 {
            anyhow::bail!(
                "bad trace line {}: input_length and output_length must be non-negative \
                 (got input_length {}, output_length {})",
                index + 1,
                record.input_length,
                record.output_length
            );
        }
        records.push(record);
    }
    Ok(records)
}

fn to_pretty_json(stats: &AnalysisStats) -> anyhow::Result<String> {
    Ok(serde_json::to_string_pretty(stats)?)
}

/// Render the trace summary: the three header lines plus the full per-metric
/// stats table (mean/std/min/p25/median/p75/max), matching the oracle's
/// `_build_stats_table`. Counts and metric values are
/// comma-grouped like the other console surfaces (Python `{:,}` / `{:,.2f}`
/// via `aiperf_core::fsio::number_format`), and the metric-name column is
/// right-aligned with the numeric columns.
fn build_report_string(stats: &AnalysisStats) -> String {
    use aiperf_core::fsio::number_format::comma_fixed;
    use aiperf_core::fsio::number_format::comma_int;
    use comfy_table::{Cell, CellAlignment, ContentArrangement, Table};

    let mut out = String::new();
    out.push('\n');
    out.push_str("Trace Analysis Report\n");
    out.push_str(&format!(
        "Total requests:   {}\n",
        comma_int(stats.total_requests as i64)
    ));
    out.push_str(&format!(
        "Unique prefixes:  {}\n",
        comma_int(stats.unique_prefixes as i64)
    ));
    out.push_str(&format!(
        "Prefix groups:    {}\n",
        comma_int(stats.num_prefix_groups as i64)
    ));
    out.push('\n');

    let mut table = Table::new();
    table
        .load_preset(comfy_table::presets::UTF8_FULL_CONDENSED)
        .set_content_arrangement(ContentArrangement::Dynamic)
        .set_header(vec![
            "Metric", "Mean", "Std Dev", "Min", "P25", "Median", "P75", "Max",
        ]);

    let rows: [(&str, &Option<MetricStats>); 5] = [
        ("Input Length", &stats.isl_stats),
        ("Context Length", &stats.context_length_stats),
        ("Unique Prompt Length", &stats.unique_prompt_length_stats),
        ("Output Length", &stats.osl_stats),
        ("Theoretical Hit Rates", &stats.hit_rate_stats),
    ];
    for (name, metric) in rows {
        let mut row = vec![Cell::new(name).set_alignment(CellAlignment::Right)];
        match metric {
            Some(m) => {
                for value in [m.mean, m.std_dev, m.min, m.p25, m.median, m.p75, m.max] {
                    row.push(Cell::new(comma_fixed(value, 2)).set_alignment(CellAlignment::Right));
                }
            }
            None => {
                for _ in 0..7 {
                    row.push(Cell::new("N/A").set_alignment(CellAlignment::Right));
                }
            }
        }
        table.add_row(row);
    }
    out.push_str("Trace Statistics\n");
    out.push_str(&table.to_string());
    out.push_str("\n\n");
    out
}

fn print_report(stats: &AnalysisStats) -> anyhow::Result<()> {
    aiperf_core::terminal::output::emit(&build_report_string(stats))?;
    Ok(())
}

/// Parse a block-size value from the positional form.
///
/// The oracle (cyclopts coercion) reports a non-integer as the runtime error
/// `Invalid value for BLOCK-SIZE: unable to convert "<value>" into int.` —
/// exit 1, not a usage exit 2. That is a deliberate exception on
/// this surface: the oracle's error class is the contract.
///
/// Negative sizes are refused even though Python AIPerf accepts them; zero
/// stays valid, matching Python AIPerf.
fn parse_block_size(value: &str) -> anyhow::Result<i64> {
    let parsed: i64 = value.parse().map_err(|_| {
        anyhow::anyhow!("Invalid value for BLOCK-SIZE: unable to convert {value:?} into int.")
    })?;
    if parsed < 0 {
        anyhow::bail!(
            "Invalid value for BLOCK-SIZE: expected a non-negative integer (>= 0), got {value:?}."
        );
    }
    Ok(parsed)
}

/// The oracle's blocked-positional error class (exit 1): cyclopts binds
/// positional tokens to the positional parameters (INPUT-FILE, BLOCK-SIZE,
/// OUTPUT-FILE) in declaration order, SKIPPING keyword-specified slots; a
/// token bound to a slot with any keyword-specified predecessor is rejected
/// with this message. With several keyword'd predecessors they are listed
/// as a Python list in declaration order (witnessed).
fn blocked_positional_error(token: &str, target: &str, keywords: &[&str]) -> anyhow::Error {
    if let [keyword] = keywords {
        anyhow::anyhow!(
            "Cannot specify token {token:?} positionally for parameter {target} due to previously specified keyword {keyword}. {keyword} must either be passed positionally, or {token:?} must be passed as a keyword to --{target}."
        )
    } else {
        let list = keywords
            .iter()
            .map(|k| format!("'{k}'"))
            .collect::<Vec<_>>()
            .join(", ");
        anyhow::anyhow!(
            "Cannot specify token {token:?} positionally for parameter {target} due to previously specified keywords [{list}]. [{list}] must either be passed positionally, or {token:?} must be passed as a keyword to --{target}."
        )
    }
}

/// `--block-size` grammar: a non-negative integer. The named flag is the
/// documented option, so a bad value is a usage error, unlike the
/// positional form's oracle runtime error class.
pub(crate) fn parse_block_size_flag(value: &str) -> std::result::Result<i64, String> {
    match value.parse::<i64>() {
        Ok(size) if size >= 0 => Ok(size),
        Ok(_) => Err("expected a non-negative integer (>= 0)".to_owned()),
        Err(_) => Err("expected an integer".to_owned()),
    }
}

/// Run `aiperf analyze-trace <input_file> [--block-size N] [--output-file P]`.
pub fn run(args: &[String]) -> anyhow::Result<i32> {
    let Some(args) = crate::command_line::parse_canonical::<
        crate::canonical_options::commands::CanonicalAnalyzeTraceArgs,
    >("aiperf analyze-trace", args)?
    else {
        return Ok(0);
    };
    let input_file_flag = args.input_file;
    let mut block_size = args.block_size.unwrap_or(512);
    let block_size_from_flag = args.block_size.is_some();
    let output_file_flag = args.output_file;
    let positionals: Vec<&str> = args.positionals.iter().map(String::as_str).collect();
    // Cyclopts' positional binding (every row witnessed against the
    // pinned oracle): positional tokens bind to INPUT-FILE, BLOCK-SIZE,
    // OUTPUT-FILE in declaration order, SKIPPING keyword-specified slots —
    // this is order-independent, so `T 256 --block-size 128` and
    // `--block-size 128 T 256` are the same argv. A token bound to a slot
    // with any keyword-specified predecessor is rejected ("Cannot specify
    // token ...", naming every keyword'd predecessor in declaration order);
    // a token with no open slot is "Unused Tokens: [...]"; binding
    // violations are reported before unused tokens. The third positional
    // binds OUTPUT-FILE (valid Python AIPerf argv).
    const SLOT_NAMES: [&str; 3] = ["input-file", "block-size", "output-file"];
    const SLOT_FLAGS: [&str; 3] = ["--input-file", "--block-size", "--output-file"];
    let open = [
        input_file_flag.is_none(),
        !block_size_from_flag,
        output_file_flag.is_none(),
    ];
    let mut bound: [Option<&str>; 3] = [None; 3];
    let mut cursor = 0usize;
    let mut unused: Vec<&str> = Vec::new();
    for token in positionals {
        while cursor < 3 && !open[cursor] {
            cursor += 1;
        }
        if cursor == 3 {
            unused.push(token);
        } else {
            bound[cursor] = Some(token);
            cursor += 1;
        }
    }
    for (j, slot) in bound.iter().enumerate() {
        if let Some(token) = slot {
            let keywords: Vec<&str> = (0..j)
                .filter(|&i| !open[i])
                .map(|i| SLOT_FLAGS[i])
                .collect();
            if !keywords.is_empty() {
                return Err(blocked_positional_error(token, SLOT_NAMES[j], &keywords));
            }
        }
    }
    if !unused.is_empty() {
        let list = unused
            .iter()
            .map(|t| format!("'{t}'"))
            .collect::<Vec<_>>()
            .join(", ");
        anyhow::bail!("Unused Tokens: [{list}].");
    }
    // A bound slot implies its slot was open, so the flag is unset there.
    let input_file = input_file_flag
        .or_else(|| bound[0].map(PathBuf::from))
        .ok_or_else(|| {
            aiperf_core::terminal::output::usage_error("analyze-trace requires an input file")
        })?;
    if let Some(token) = bound[1] {
        block_size = parse_block_size(token)?;
    }
    let output_file = output_file_flag.or_else(|| bound[2].map(PathBuf::from));
    if !input_file.exists() {
        anyhow::bail!("Input file not found: {}", input_file.display());
    }

    let records = read_trace(&input_file)?;
    let stats = analyze(&records, block_size);

    print_report(&stats)?;

    if let Some(out) = &output_file {
        if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).ok();
        }
        std::fs::write(out, to_pretty_json(&stats)?)
            .map_err(|e| anyhow::anyhow!("failed to write {}: {e}", out.display()))?;
        aiperf_core::terminal::output::emit(&format!(
            "Analysis report saved to {}\n",
            out.display()
        ))?;
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The oracle reads trace lengths through pydantic's lax `int` coercion, so
    /// a trace whose lengths were serialized as JSON floats (`2.0`) analyzes
    /// fine there (`prefix_analyzer.py:97-98`, `synthesis/models.py:40-41,43-44`
    /// at oracle pin `62510dc2b`). Requiring a JSON integer refused that file.
    #[test]
    fn integral_float_lengths_are_accepted_like_the_oracle() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("trace.jsonl");
        std::fs::write(
            &path,
            "{\"input_length\":2.0,\"output_length\":3.0,\"hash_ids\":[1.0,2.0]}\n",
        )
        .expect("write trace");

        let records = read_trace(&path).expect("integral floats are integers to the oracle");
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].input_length, 2);
        assert_eq!(records[0].output_length, 3);
        assert_eq!(records[0].hash_ids, vec![1, 2]);

        // The analysis runs on the coerced values, not on a rejected line.
        let stats = analyze(&records, 512);
        assert_eq!(stats.total_requests, 1);
        assert_eq!(stats.min_isl, 2);
        assert_eq!(stats.max_osl, 3);
    }

    /// The boundary the coercion must not cross: pydantic's lax `int` raises for
    /// a float with a fractional part, so it is refused.
    /// Asserting only `is_err` is deliberate -- this is a boundary test. It
    /// fails for a coercion that truncates `1.5` to `1`, which is the way an
    /// over-relaxed coercion would go wrong.
    #[test]
    fn fractional_lengths_are_still_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("trace.jsonl");
        std::fs::write(&path, "{\"input_length\":1.5,\"output_length\":3}\n").expect("write trace");

        assert!(
            read_trace(&path).is_err(),
            "a fractional length is not an integer and must not be truncated"
        );
    }

    /// A float outside the `i64` range is refused rather than saturated, so a
    /// corrupt length cannot become `i64::MAX` and poison the statistics.
    /// Like the fractional case this is a boundary test: it fails for a fix
    /// that lets the float-to-int cast saturate.
    #[test]
    fn out_of_range_float_lengths_are_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("trace.jsonl");
        std::fs::write(&path, "{\"input_length\":1e30,\"output_length\":3}\n")
            .expect("write trace");

        assert!(
            read_trace(&path).is_err(),
            "1e30 does not fit in i64 and must not saturate"
        );
    }

    fn stats_with_large_magnitudes() -> AnalysisStats {
        let metric = |mean: f64| MetricStats {
            mean,
            std_dev: 1_234.567,
            min: 0.0,
            p25: 12_345.5,
            median: 123_456.789,
            p75: 999_999.99,
            max: 1_234_567.891,
        };
        AnalysisStats {
            total_requests: 12_345_678,
            unique_prefixes: 1_234,
            num_prefix_groups: 123,
            cache_hit_rate: 0.5,
            min_isl: 1,
            max_isl: 2,
            avg_isl: 1.5,
            min_osl: 1,
            max_osl: 2,
            avg_osl: 1.5,
            prefix_reuse_ratio: 0.5,
            isl_stats: Some(metric(1_234_567.891)),
            osl_stats: Some(metric(987.654)),
            context_length_stats: None,
            unique_prompt_length_stats: Some(metric(0.004)),
            hit_rate_stats: Some(metric(0.5)),
        }
    }

    #[test]
    fn a_malformed_record_names_the_file_line_it_came_from() {
        // `serde_json` parses one record at a time, so its own position is
        // record-relative and always says "line 1". Reporting that alone sends
        // the reader to the first row of a trace that may have thousands, and
        // reporting it beside the file line reads as a contradiction.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trace.jsonl");
        std::fs::write(
            &path,
            "{\"input_length\":10,\"output_length\":1}\n\
             {\"input_length\":20,\"output_length\":2}\n\
             {\"input_length\":\"abc\",\"output_length\":3}\n",
        )
        .unwrap();

        // `read_trace` succeeds with `Vec<TraceRecord>`, which is not `Debug`,
        // so the failure is destructured rather than taken with `expect_err`.
        let Err(error) = read_trace(&path) else {
            panic!("the third record is malformed");
        };
        let message = error.to_string();
        assert!(
            message.contains("bad trace line 3"),
            "the message must name the file line of the bad record: {message}"
        );
        assert!(
            !message.contains("at line 1"),
            "serde's record-relative line must not be presented as the file line: {message}"
        );
        assert!(
            message.contains("invalid type for an integer field: string"),
            "the parse detail must survive: {message}"
        );
    }

    #[test]
    fn report_groups_thousands_like_the_other_console_surfaces() {
        let report = build_report_string(&stats_with_large_magnitudes());

        assert!(report.contains("Total requests:   12,345,678"), "{report}");
        assert!(report.contains("Unique prefixes:  1,234"), "{report}");
        assert!(report.contains("Prefix groups:    123"), "{report}");
        // Metric cells group the integer part and keep two decimals.
        assert!(report.contains("1,234,567.89"), "{report}");
        assert!(report.contains("123,456.79"), "{report}");
        assert!(report.contains("1,234.57"), "{report}");
        assert!(report.contains("999,999.99"), "{report}");
        // Sub-thousand values render without grouping.
        assert!(report.contains("987.65"), "{report}");
        // Absent metrics still render N/A.
        assert!(report.contains("N/A"), "{report}");
    }

    #[test]
    fn report_right_aligns_the_metric_column_with_the_numbers() {
        let report = build_report_string(&stats_with_large_magnitudes());
        let isl_line = report
            .lines()
            .find(|line| line.contains("Input Length"))
            .expect("table carries the Input Length row");

        // A right-aligned name column pads the shortest name to the widest:
        // "Input Length" (12) is padded to "Theoretical Hit Rates" (21), so
        // the row begins with spaces, not the name.
        let content_start = isl_line
            .char_indices()
            .find(|(_, c)| !matches!(c, '│' | '|' | ' '))
            .map(|(i, _)| i)
            .expect("row has content");
        let name_start = isl_line.find("Input Length").expect("name present");
        assert!(
            name_start > content_start || isl_line[..name_start].contains(' '),
            "metric name is right-aligned (padded left): {isl_line:?}"
        );
        // The widest name starts immediately after the row border.
        let hit_line = report
            .lines()
            .find(|line| line.contains("Theoretical Hit Rates"))
            .expect("table carries the hit-rate row");
        let border_end = hit_line
            .find(|c: char| !matches!(c, '│' | '|' | ' '))
            .expect("row has content");
        assert_eq!(
            &hit_line[border_end..border_end + 4],
            "Theo",
            "widest name is flush against the border: {hit_line:?}"
        );

        // Right alignment is pinned exactly: names of different lengths end
        // at the SAME column, so a left-aligned (start-aligned) rendering
        // fails this check.
        let isl_end = name_start + "Input Length".len();
        let hit_end = hit_line
            .find("Theoretical Hit Rates")
            .expect("hit-rate name present")
            + "Theoretical Hit Rates".len();
        assert_eq!(
            isl_end, hit_end,
            "metric names end at one column (right-aligned):\n{isl_line:?}\n{hit_line:?}"
        );
    }
}
