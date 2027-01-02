// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Native `aiperf synthesize agentic-code`.
//!
//! `dataset.jsonl` preserves seeded draw order, Mooncake field order, compact
//! separators, and one-decimal float formatting. Run-directory timestamps are
//! intentionally outside the deterministic contract.
//!
//! One invocation also writes: `manifest.json` (Pydantic-style schema),
//! `quality.json`, `comparison.txt`, `cache_structure.json`, `report.html`
//! (Plotly CDN), `cache_explorer.html` (D3 CDN), and `simulation.html`
//! (string.Template). The contract mirrors the upstream Python
//! `aiperf.dataset.agentic_code_gen` byte-for-byte (or semantically, where
//! Plotly interactive rendering requires the upstream Plotly runtime).

use aiperf_workloads::authoring_tools::synthesize::{
    cache_explorer, cache_structure, comparison, config, plot_report, prefix, quality, report,
    simulation, synth, trace,
};

use std::io::Write;
use std::path::{Path, PathBuf};

use chrono::Utc;

use config::SessionDistributionConfig;
use synth::{SessionSynthesizer, SynthesizedSession};

/// Parsed `synthesize agentic-code` options.
struct Options {
    num_sessions: usize,
    output: PathBuf,
    config: Option<String>,
    seed: u64,
    max_isl: Option<i64>,
    max_osl: Option<i64>,
    no_report: bool,
    no_render_html: bool,
}

/// `--num-sessions` grammar: a positive integer (0 would
/// synthesize an empty run directory).
pub(crate) fn parse_num_sessions(value: &str) -> std::result::Result<usize, String> {
    match value.parse::<usize>() {
        Ok(0) => Err("expected at least one session".to_owned()),
        Ok(sessions) => Ok(sessions),
        Err(_) => Err("expected a positive integer".to_owned()),
    }
}

/// Run `aiperf synthesize <dataset> [flags]` over its parsed surface. Only
/// `agentic-code` is native.
pub fn run(args: crate::tools::canonical_options::CanonicalSynthesizeArgs) -> anyhow::Result<i32> {
    let dataset = args.dataset;
    let num_sessions = args.num_sessions.unwrap_or(1000);
    let output = args.output.unwrap_or_else(|| PathBuf::from("."));
    let config = args.config;
    let seed = args.seed.unwrap_or(42);
    let max_isl = args.max_isl;
    let max_osl = args.max_osl;
    let no_report = args.no_report;
    let no_render_html = args.no_render_html;

    match dataset.as_deref() {
        Some("agentic-code") => {}
        Some(d) => {
            return Err(aiperf_core::terminal::output::usage_error(format!(
                "unknown synthesize dataset {d:?} (expected agentic-code)"
            )));
        }
        None => {
            return Err(aiperf_core::terminal::output::usage_error(
                "synthesize requires a dataset name (agentic-code)",
            ));
        }
    }

    synthesize(Options {
        num_sessions,
        output,
        config,
        seed,
        max_isl,
        max_osl,
        no_report,
        no_render_html,
    })
}

fn synthesize(opts: Options) -> anyhow::Result<i32> {
    let (mut cfg, config_name) = match &opts.config {
        Some(path) => {
            let cfg = SessionDistributionConfig::load(path)?;
            let name = config_stem(path);
            (cfg, name)
        }
        None => (SessionDistributionConfig::default(), "default".to_string()),
    };

    if let Some(isl) = opts.max_isl {
        cfg.max_prompt_tokens = isl;
    }
    if let Some(osl) = opts.max_osl {
        cfg.generation_length.max = Some(osl as f64);
    }
    // Re-validate the final config so CLI overrides go through the same model
    // constraints as a loaded config (`_apply_cli_overrides`).
    cfg.validate()?;

    let timestamp = Utc::now().format("%Y%m%d-%H%M%S").to_string();
    let run_dir_name = format!(
        "{config_name}_{}s_seed{}_{timestamp}",
        opts.num_sessions, opts.seed
    );
    let run_dir = opts.output.join(run_dir_name);

    let mut synth = SessionSynthesizer::new(&cfg, opts.seed)?;
    aiperf_core::terminal::output::emit(&format!(
        "Generating {} sessions (seed={})...\n",
        opts.num_sessions, opts.seed
    ))?;
    let sessions = synth.synthesize_sessions(opts.num_sessions)?;
    // Refuse an unrepresentable sampled output length, or a non-finite sampled
    // inter-turn delay, before the run directory exists, so a refused run leaves
    // nothing on disk. This fails at the same *stage* as the oracle -- after
    // synthesis, not at load, because the oracle creates its directory inside
    // `write_dataset` -- but it is deliberately *stricter* in outcome: the
    // oracle leaves a partial `dataset.jsonl` behind (and, for a non-finite
    // delay, writes `null` where the port would write invalid JSON), whereas a
    // refused port run leaves nothing at all.
    synth::check_output_lengths(&sessions)?;
    synth::check_finite_delays(&sessions)?;

    std::fs::create_dir_all(&run_dir)
        .map_err(|e| anyhow::anyhow!("failed to create {}: {e}", run_dir.display()))?;

    let jsonl_path = run_dir.join("dataset.jsonl");
    write_jsonl(&sessions, &jsonl_path, cfg.block_size)?;

    let manifest_path = run_dir.join("manifest.json");
    write_manifest(
        &manifest_path,
        &cfg,
        opts.seed,
        sessions.len(),
        &config_name,
    )?;

    let validated_rows = validate_or_exit(&jsonl_path)?;

    if opts.no_report {
        let total_turns: usize = sessions.iter().map(|s| s.turns.len()).sum();
        aiperf_core::terminal::output::emit(&format!(
            "Run directory: {}\n  JSONL:           {} ({total_turns} turns)\n  Manifest:        {}\n  Validation:      Mooncake trace ({validated_rows} rows)\n",
            run_dir.display(),
            jsonl_path.display(),
            manifest_path.display()
        ))?;
        return Ok(0);
    }

    // Emit order matches the Python `write_dataset` + `write_generated_reports`
    // ordering: quality.json first, then cache_structure, then report.html,
    // then cache_explorer, then simulation, then comparison.txt.
    let quality_path = run_dir.join("quality.json");
    let quality_report = quality::compute_quality_report(&sessions, &cfg)?;
    quality::write_quality(&quality_path, &quality_report)?;

    let cache_structure_path = run_dir.join("cache_structure.json");
    let cache_payload = cache_structure::write_cache_structure(
        &jsonl_path,
        &sessions,
        &cfg,
        &cache_structure_path,
    )?;

    if !opts.no_render_html {
        let report_path = run_dir.join("report.html");
        write_report_html(&sessions, cfg.block_size, &report_path)?;
        let cache_explorer_path = run_dir.join("cache_explorer.html");
        write_cache_explorer_html(&cache_payload, &cache_explorer_path)?;
        let simulation_path = run_dir.join("simulation.html");
        write_simulation_html(&jsonl_path, &cfg, &simulation_path)?;
    }

    let comparison_path = run_dir.join("comparison.txt");
    let _comparison_input = read_quality_json(&quality_path)?;
    let session_duration = compute_session_duration_min(&sessions);
    comparison::write_comparison(&quality_path, &comparison_path, Some(&session_duration))?;

    let total_turns: usize = sessions.iter().map(|s| s.turns.len()).sum();
    let mut out = format!(
        "Run directory: {}\n  JSONL:           {} ({total_turns} turns)\n  Manifest:        {}\n  Quality:         {}\n  Validation:      Mooncake trace ({validated_rows} rows)\n",
        run_dir.display(),
        jsonl_path.display(),
        manifest_path.display(),
        quality_path.display()
    );
    if !opts.no_render_html {
        out.push_str(&format!(
            "  Dashboard:       {}\n  Cache explorer:  {}\n  Simulation:      {}\n",
            run_dir.join("report.html").display(),
            run_dir.join("cache_explorer.html").display(),
            run_dir.join("simulation.html").display()
        ));
    }
    out.push('\n');
    if let Ok(text) = std::fs::read_to_string(&comparison_path) {
        out.push_str(&text);
    }
    aiperf_core::terminal::output::emit(&out)?;

    Ok(0)
}

/// Emit `report.html` from derived metrics.
///
/// `block_size` is the run's configured KV-cache page size. It is threaded
/// through to the cache-side series so a run whose `block_size` is not the
/// 512-token default reports the same prefix/unique-token split upstream does
/// (`extract_cache_metrics(..., block_size=manifest.generation_params.block_size)`).
fn write_report_html(
    sessions: &[SynthesizedSession],
    block_size: i64,
    output_path: &Path,
) -> anyhow::Result<()> {
    let metrics = report_metrics(sessions, block_size);
    plot_report::write_plot_report(&metrics, output_path)
}

/// Emit `cache_explorer.html` from the freshly-built `CachePayload`.
fn write_cache_explorer_html(
    payload: &cache_structure::CachePayload,
    output_path: &Path,
) -> anyhow::Result<()> {
    cache_explorer::write_cache_explorer(payload, output_path)
}

/// Emit `simulation.html` from the JSONL + config.
fn write_simulation_html(
    jsonl_path: &Path,
    cfg: &SessionDistributionConfig,
    output_path: &Path,
) -> anyhow::Result<()> {
    simulation::write_simulation(
        jsonl_path,
        output_path,
        cfg.block_size,
        cfg.cache.layer1_tokens,
        cfg.cache.layer1_5_tokens,
        prefix::group_layout(&cfg.cache, cfg.block_size),
    )?;
    Ok(())
}

/// Read `quality.json` as the `serde_json::Value` the comparison producer wants.
fn read_quality_json(quality_path: &Path) -> anyhow::Result<serde_json::Value> {
    let bytes = std::fs::read(quality_path)
        .map_err(|e| anyhow::anyhow!("failed to read {}: {e}", quality_path.display()))?;
    serde_json::from_slice(&bytes).map_err(|e| anyhow::anyhow!("quality.json is not valid: {e}"))
}

/// Convert in-memory synthesized sessions into the parsed-trace shape consumed
/// by reports. Mirrors upstream `trace.synthesized_sessions_to_parsed`: reports
/// consume `new_tokens` as `input_length`, the *cumulative* per-turn `hash_ids`,
/// and full-precision `delay_ms` — not the incrementally flattened `hash_ids`
/// and rounded `delay` written to `dataset.jsonl`.
fn synthesized_sessions_to_parsed(
    sessions: &[SynthesizedSession],
) -> Vec<(String, Vec<trace::ParsedTurn>)> {
    sessions
        .iter()
        .map(|session| {
            let turns = session
                .turns
                .iter()
                .map(|t| trace::ParsedTurn {
                    session_id: session.session_id.clone(),
                    input_length: t.new_tokens,
                    output_length: t.output_length,
                    hash_ids: t.hash_ids.clone(),
                    delay: Some(t.delay_ms),
                    timestamp: None,
                    group_id: (t.turn_index == 0).then_some(session.group_id),
                    is_restart: session.is_restart_continuation && t.turn_index == 0,
                })
                .collect();
            (session.session_id.clone(), turns)
        })
        .collect()
}

/// Compute the inter-arrival derived metrics used by both the Plotly report
/// and the comparison text.
///
/// Mirrors upstream `metrics.extract_metrics` + `metrics.extract_cache_metrics`.
/// The `total_isl` and `initial_context` series are kept as `i64` because the
/// upstream code appends the integer `cumulative_context` to a
/// `list[float]` without casting, and `np.array(...)` then infers `int64` —
/// which Plotly encodes as bdata dtype `i4`. Every other metric is cast to
/// `float` upstream and becomes dtype `f8`.
fn report_metrics(sessions: &[SynthesizedSession], block_size: i64) -> plot_report::ReportMetrics {
    use report::reconstruct_cumulative_context;

    let groups = synthesized_sessions_to_parsed(sessions);

    let mut total_isl: Vec<i64> = Vec::new();
    let mut total_osl: Vec<f64> = Vec::new();
    let mut initial_context: Vec<i64> = Vec::new();
    let mut new_tokens_per_turn: Vec<f64> = Vec::new();
    let mut generation_length: Vec<f64> = Vec::new();
    let mut inter_turn_delay_s: Vec<f64> = Vec::new();
    let mut turns_per_session: Vec<f64> = Vec::new();
    let mut hash_id_block_count: Vec<f64> = Vec::new();
    let mut request_latency_s: Vec<f64> = Vec::new();
    let mut session_duration_min: Vec<f64> = Vec::new();

    for (_, turns) in &groups {
        let tps = turns.len() as f64;
        turns_per_session.push(tps);

        let prefill = 20_000.0_f64;
        let decode = 60.0_f64;
        let mut session_lat = 0.0;
        let cum = reconstruct_cumulative_context(turns);
        for (i, (turn, cumulative_context)) in turns.iter().zip(cum.iter()).enumerate() {
            total_isl.push(*cumulative_context);
            total_osl.push(turn.output_length as f64);
            generation_length.push(turn.output_length as f64);
            hash_id_block_count.push(turn.hash_ids.len() as f64);
            // Upstream: `lat = (input / prefill + output / decode) * 1000` —
            // sum-then-scale; the association is observable in bdata low bits.
            let lat_ms = ((turn.input_length as f64) / prefill
                + (turn.output_length as f64) / decode)
                * 1000.0;
            request_latency_s.push(lat_ms / 1000.0);
            session_lat += turn.delay_ms() + lat_ms;
            if i == 0 {
                initial_context.push(*cumulative_context);
            } else {
                new_tokens_per_turn.push(turn.input_length as f64);
                inter_turn_delay_s.push(turn.delay_ms() / 1000.0);
            }
        }
        session_duration_min.push(session_lat / 1000.0 / 60.0);
    }

    // cache-side metrics
    let (
        prefix_length,
        unique_prompt_length,
        prefix_ratio,
        sequential_cache_hit_rate,
        _per_session,
    ) = compute_prefix_metrics(&groups, block_size);

    plot_report::ReportMetrics {
        total_isl,
        total_osl,
        initial_context,
        new_tokens_per_turn,
        generation_length,
        inter_turn_delay_s,
        turns_per_session,
        hash_id_block_count,
        request_latency_s,
        session_duration_min,
        prefix_length,
        unique_prompt_length,
        prefix_ratio,
        sequential_cache_hit_rate,
        sessions: groups,
    }
}

/// The five cache-side metric series from upstream `extract_cache_metrics`:
/// prefix length, unique prompt length, prefix ratio, sequential cache hit
/// rate, and per-session cache hit rate.
type CacheMetricSeries = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

/// Compute the five cache-side series over the whole run.
///
/// `block_size` is the run's configured KV-cache page size, matching upstream's
/// `extract_cache_metrics(..., block_size=manifest.generation_params.block_size)`.
fn compute_prefix_metrics(
    groups: &[(String, Vec<trace::ParsedTurn>)],
    block_size: i64,
) -> CacheMetricSeries {
    let mut prefix_length: Vec<f64> = Vec::new();
    let mut unique_prompt_length: Vec<f64> = Vec::new();
    let mut prefix_ratio: Vec<f64> = Vec::new();
    let mut sequential_cache_hit_rate: Vec<f64> = Vec::new();
    let mut per_session_cache_hit_rate: Vec<f64> = Vec::new();

    let mut all_turns: Vec<&trace::ParsedTurn> = Vec::new();
    let mut session_boundaries: Vec<usize> = Vec::new();
    for (_, turns) in groups {
        session_boundaries.push(all_turns.len());
        all_turns.extend(turns.iter());
    }
    let boundary_set: std::collections::HashSet<usize> =
        session_boundaries.iter().copied().collect();

    let mut global_seen: std::collections::HashSet<i64> = std::collections::HashSet::new();
    let mut session_seen: std::collections::HashSet<i64> = std::collections::HashSet::new();

    for (idx, turn) in all_turns.iter().enumerate() {
        let prefix_blocks = leading_cached_blocks(&turn.hash_ids, &global_seen);
        // Upstream's fully-cached fast path: when every block of the turn is
        // already resident, the whole turn counts as prefix. For the
        // `div_ceil`-sized hash arrays this producer emits the `min` below
        // yields the same value, but the oracle spells the branch out and this
        // port reproduces it symbol for symbol.
        let prefix_tokens = if !turn.hash_ids.is_empty() && prefix_blocks == turn.hash_ids.len() {
            turn.input_length as f64
        } else {
            (prefix_blocks as i64)
                .saturating_mul(block_size)
                .min(turn.input_length) as f64
        };
        prefix_length.push(prefix_tokens);
        let unique = ((turn.input_length as f64) - prefix_tokens).max(0.0);
        unique_prompt_length.push(unique);
        prefix_ratio.push(if turn.input_length > 0 {
            prefix_tokens / turn.input_length as f64
        } else {
            0.0
        });
        sequential_cache_hit_rate.push(cache_hit_rate(&turn.hash_ids, &global_seen));
        global_seen.extend(turn.hash_ids.iter().copied());

        if boundary_set.contains(&idx) {
            session_seen.clear();
        }
        per_session_cache_hit_rate.push(cache_hit_rate(&turn.hash_ids, &session_seen));
        session_seen.extend(turn.hash_ids.iter().copied());
    }

    (
        prefix_length,
        unique_prompt_length,
        prefix_ratio,
        sequential_cache_hit_rate,
        per_session_cache_hit_rate,
    )
}

fn leading_cached_blocks(hash_ids: &[i64], seen: &std::collections::HashSet<i64>) -> usize {
    for (idx, hid) in hash_ids.iter().enumerate() {
        if !seen.contains(hid) {
            return idx;
        }
    }
    hash_ids.len()
}

fn cache_hit_rate(hash_ids: &[i64], seen: &std::collections::HashSet<i64>) -> f64 {
    if hash_ids.is_empty() {
        0.0
    } else {
        leading_cached_blocks(hash_ids, seen) as f64 / hash_ids.len() as f64
    }
}

fn compute_session_duration_min(sessions: &[SynthesizedSession]) -> report::PercentileStats {
    let groups = synthesized_sessions_to_parsed(sessions);
    let mut per_session: Vec<f64> = Vec::new();
    let prefill = 20_000.0_f64;
    let decode = 60.0_f64;
    for (_, turns) in &groups {
        let mut session_lat = 0.0;
        for turn in turns {
            let lat_ms = ((turn.input_length as f64) / prefill
                + (turn.output_length as f64) / decode)
                * 1000.0;
            session_lat += turn.delay_ms() + lat_ms;
        }
        per_session.push(session_lat / 1000.0 / 60.0);
    }
    report::percentile_stats(&per_session, None)
}

/// Write Mooncake JSONL with contract-defined field order and compact separators.
fn write_jsonl(
    sessions: &[SynthesizedSession],
    path: &Path,
    block_size: i64,
) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).ok();
    }
    let file = std::fs::File::create(path)
        .map_err(|e| anyhow::anyhow!("failed to create {}: {e}", path.display()))?;
    let mut w = std::io::BufWriter::new(file);
    let mut next_hash_id: i64 = 0;
    let mut buf = String::new();
    for session in sessions {
        for turn in &session.turns {
            // Mooncake rows are per-turn deltas: `input_length` carries the
            // turn's new tokens, and only turn 0 emits the allocator's layered
            // prefix. Later turns emit just their own new blocks, numbered from
            // a monotonic counter held above every id any first turn claimed.
            let n_blocks = div_ceil(turn.new_tokens, block_size);
            let hash_ids: Vec<i64> = if turn.turn_index == 0 {
                if let Some(&mx) = turn.hash_ids.iter().max() {
                    next_hash_id = next_hash_id.max(mx + 1);
                }
                turn.hash_ids.clone()
            } else {
                let ids: Vec<i64> = (next_hash_id..next_hash_id + n_blocks).collect();
                next_hash_id += n_blocks;
                ids
            };

            buf.clear();
            buf.push_str("{\"session_id\":");
            push_json_str(&mut buf, &session.session_id);
            buf.push_str(",\"input_length\":");
            buf.push_str(&turn.new_tokens.to_string());
            buf.push_str(",\"output_length\":");
            buf.push_str(&turn.output_length.to_string());
            buf.push_str(",\"hash_ids\":");
            push_int_array(&mut buf, &hash_ids);
            if turn.turn_index == 0 {
                buf.push_str(",\"timestamp\":");
                buf.push_str(&fmt_round1(turn.timestamp_ms));
                buf.push_str(",\"group_id\":");
                buf.push_str(&session.group_id.to_string());
                if session.is_restart_continuation {
                    buf.push_str(",\"is_restart\":true");
                }
            } else {
                buf.push_str(",\"delay\":");
                buf.push_str(&fmt_round1(turn.delay_ms));
            }
            buf.push('}');
            buf.push('\n');
            w.write_all(buf.as_bytes())?;
        }
    }
    w.flush()?;
    Ok(())
}

fn push_json_str(buf: &mut String, s: &str) {
    buf.push('"');
    for c in s.chars() {
        match c {
            '"' => buf.push_str("\\\""),
            '\\' => buf.push_str("\\\\"),
            _ => buf.push(c),
        }
    }
    buf.push('"');
}

fn push_int_array(buf: &mut String, ids: &[i64]) {
    buf.push('[');
    for (i, id) in ids.iter().enumerate() {
        if i > 0 {
            buf.push(',');
        }
        buf.push_str(&id.to_string());
    }
    buf.push(']');
}

/// Format one decimal using round-half-to-even.
fn fmt_round1(x: f64) -> String {
    format!("{x:.1}")
}

/// Emit `manifest.json` realigned with the upstream `DatasetManifest.model_dump()`
/// schema. Field order matches the Python Pydantic dict-iteration order so the
/// emitted JSON keys appear in the same byte positions Python produced.
fn write_manifest(
    path: &Path,
    cfg: &SessionDistributionConfig,
    seed: u64,
    num_sessions: usize,
    config_name: &str,
) -> anyhow::Result<()> {
    // Serialize the SessionDistributionConfig through its derived serde::Serialize
    // impl so the field set and order match `SessionDistributionConfig.model_dump()`
    // exactly. The Rust struct field declarations mirror the Pydantic model
    // declaration order (new_tokens_per_turn, generation_length, inter_turn_delay,
    // reset, turns, max_prompt_tokens, block_size, cache, restart_initial_probability,
    // restart_turn_range), so the emitted JSON matches byte-for-byte.
    let manifest = serde_json::json!({
        "seed": seed,
        "num_sessions": num_sessions,
        "config_name": config_name,
        "generation_params": cfg,
    });
    let bytes = serde_json::to_vec_pretty(&manifest)?;
    std::fs::write(path, bytes)
        .map_err(|e| anyhow::anyhow!("failed to write {}: {e}", path.display()))?;
    Ok(())
}

fn validate_or_exit(path: &Path) -> anyhow::Result<usize> {
    let (line_count, errors) = crate::tools::validate::validate_mooncake_public(path)?;
    if !errors.is_empty() {
        let mut out = format!("Validation failed with {} error(s):\n", errors.len());
        for err in &errors {
            out.push_str(&format!("  {err}\n"));
        }
        // Best-effort: the process exits 1 either way.
        let _ = aiperf_core::terminal::output::emit(&out);
        std::process::exit(1);
    }
    Ok(line_count)
}

fn config_stem(path: &str) -> String {
    let p = Path::new(path);
    if p.is_file() {
        p.file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.to_string())
    } else {
        path.to_string()
    }
}

fn div_ceil(a: i64, b: i64) -> i64 {
    if a <= 0 { 0 } else { (a + b - 1) / b }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::canonical_options::CanonicalSynthesizeArgs;

    /// The cache-side prefix series must be computed with the run's configured
    /// `block_size`, not a hardcoded 512. Upstream passes
    /// `extract_cache_metrics(..., block_size=manifest.generation_params.block_size)`,
    /// so a run configured with another page size must report the same
    /// prefix/unique split. Turn 1 reuses two leading blocks; at 512 tokens per
    /// block that covers the whole 1024-token turn, at 64 tokens per block only
    /// 128 tokens are cached.
    ///
    /// Turns 0 and 1 are direct-function probes with deliberately under-sized
    /// hash arrays; a real producer emits `div_ceil(input_length / block_size)`
    /// blocks. Turn 2 is fully cached and exercises upstream's fast path.
    #[test]
    fn cache_prefix_metrics_use_the_configured_block_size() {
        let sessions = vec![synth::SynthesizedSession {
            session_id: "sess-000000000000".to_string(),
            group_id: 0,
            turns: vec![
                synth::SynthesizedTurn {
                    turn_index: 0,
                    input_length: 1024,
                    output_length: 10,
                    new_tokens: 1024,
                    delay_ms: 0.0,
                    timestamp_ms: 0.0,
                    hash_ids: vec![0, 1],
                },
                synth::SynthesizedTurn {
                    turn_index: 1,
                    input_length: 1024,
                    output_length: 10,
                    new_tokens: 1024,
                    delay_ms: 1.0,
                    timestamp_ms: 1.0,
                    hash_ids: vec![0, 1, 2],
                },
                synth::SynthesizedTurn {
                    turn_index: 2,
                    input_length: 1024,
                    output_length: 10,
                    new_tokens: 1024,
                    delay_ms: 1.0,
                    timestamp_ms: 2.0,
                    hash_ids: vec![0, 1, 2],
                },
            ],
            end_reason: synth::SessionEndReason::ForcedRetire,
            is_restart_continuation: false,
        }];

        let at_512 = report_metrics(&sessions, 512);
        let at_64 = report_metrics(&sessions, 64);

        assert_eq!(at_512.prefix_length, vec![0.0, 1024.0, 1024.0]);
        assert_eq!(at_64.prefix_length, vec![0.0, 128.0, 1024.0]);
        assert_eq!(at_512.unique_prompt_length, vec![1024.0, 0.0, 0.0]);
        assert_eq!(at_64.unique_prompt_length, vec![1024.0, 896.0, 0.0]);

        // The rendered artifact must carry the difference too: the cache-side
        // series feed the report's charts, so two page sizes cannot render the
        // same bytes.
        let dir = tempfile::tempdir().expect("tempdir");
        let at_512_html = dir.path().join("at-512.html");
        let at_64_html = dir.path().join("at-64.html");
        write_report_html(&sessions, 512, &at_512_html).expect("render report at 512");
        write_report_html(&sessions, 64, &at_64_html).expect("render report at 64");
        assert_ne!(
            std::fs::read(&at_512_html).expect("read report at 512"),
            std::fs::read(&at_64_html).expect("read report at 64"),
            "report.html must reflect the configured block_size"
        );
    }

    #[test]
    fn zero_sessions_is_a_usage_error_not_an_empty_run() {
        // `--num-sessions 0` must fail loudly at parse
        // time instead of synthesizing an empty run directory.
        let error = parse_num_sessions("0").expect_err("zero sessions must be rejected");
        assert!(error.contains("expected at least one session"), "{error}");
    }

    #[test]
    fn non_integer_sessions_is_a_usage_error() {
        let error = parse_num_sessions("two").expect_err("non-integer sessions must be rejected");
        assert!(error.contains("expected a positive integer"), "{error}");
    }

    /// An out-of-range `--config` must fail the command
    /// before any dataset is written, not emit a degenerate dataset at exit 0.
    #[test]
    fn invalid_config_file_fails_the_command_before_any_output() {
        let dir = tempfile::tempdir().expect("tempdir");
        let config = dir.path().join("invalid.json");
        std::fs::write(&config, br#"{"restart_initial_probability": 5.0}"#).expect("write config");

        let error = run(CanonicalSynthesizeArgs {
            dataset: Some("agentic-code".to_owned()),
            config: Some(config.to_string_lossy().into_owned()),
            output: Some(dir.path().to_path_buf()),
            num_sessions: Some(1),
            ..CanonicalSynthesizeArgs::default()
        })
        .expect_err("an out-of-range config must fail the command");

        assert!(
            error
                .to_string()
                .contains("restart_initial_probability must be within [0, 1]"),
            "{error}"
        );
        let entries: Vec<_> = std::fs::read_dir(dir.path())
            .expect("read output dir")
            .collect();
        assert_eq!(
            entries.len(),
            1,
            "only the config file may exist; no run directory may be written"
        );
    }

    /// A JSON Schema file passed as `--config` must be
    /// refused instead of running as all defaults at exit 0.
    #[test]
    fn json_schema_config_file_fails_the_command() {
        let dir = tempfile::tempdir().expect("tempdir");
        let config = dir.path().join("spec.json");
        std::fs::write(
            &config,
            br#"{"$schema":"https://json-schema.org/draft/2020-12/schema",
                 "$id":"https://ai-dynamo.github.io/aiperf/schemas/agentic-code-gen-config.json",
                 "type":"object","properties":{"max_prompt_tokens":{"type":"integer"}}}"#,
        )
        .expect("write schema");

        let error = run(CanonicalSynthesizeArgs {
            dataset: Some("agentic-code".to_owned()),
            config: Some(config.to_string_lossy().into_owned()),
            output: Some(dir.path().to_path_buf()),
            num_sessions: Some(1),
            ..CanonicalSynthesizeArgs::default()
        })
        .expect_err("a JSON Schema document must fail the command");

        assert!(
            error.to_string().contains("JSON Schema reference document"),
            "{error}"
        );
        let entries: Vec<_> = std::fs::read_dir(dir.path())
            .expect("read output dir")
            .collect();
        assert_eq!(
            entries.len(),
            1,
            "only the schema file may exist; no run directory may be written"
        );
    }

    /// The oracle resolves a *bundled* config name before the path check
    /// (`config.py:50-56`), so `--config default` is a real route that loads the
    /// packaged `configs/default.json`. It is a different run from omitting
    /// `--config`: the packaged file authors a 167k context and 6000/6000 new
    /// tokens per turn where the model default is 200k and 3500/1800.
    #[test]
    fn bundled_default_config_name_synthesizes_the_packaged_config() {
        let dir = tempfile::tempdir().expect("tempdir");
        let code = run(CanonicalSynthesizeArgs {
            dataset: Some("agentic-code".to_owned()),
            config: Some("default".to_owned()),
            output: Some(dir.path().to_path_buf()),
            num_sessions: Some(1),
            no_report: true,
            ..CanonicalSynthesizeArgs::default()
        })
        .expect("the bundled default name must load");
        assert_eq!(code, 0);

        let run_dirs: Vec<PathBuf> = std::fs::read_dir(dir.path())
            .expect("read output dir")
            .map(|entry| entry.expect("dir entry").path())
            .collect();
        assert_eq!(run_dirs.len(), 1, "exactly one run directory");
        let run_dir = &run_dirs[0];
        let name = run_dir
            .file_name()
            .expect("run dir name")
            .to_string_lossy()
            .into_owned();
        assert!(
            name.starts_with("default_1s_seed42_"),
            "the run directory is named after the bundled config: {name}"
        );

        let manifest: serde_json::Value = serde_json::from_slice(
            &std::fs::read(run_dir.join("manifest.json")).expect("read manifest"),
        )
        .expect("manifest is JSON");
        assert_eq!(manifest["config_name"], "default");
        assert_eq!(manifest["generation_params"]["max_prompt_tokens"], 167_000);
        assert_eq!(
            manifest["generation_params"]["new_tokens_per_turn"]["mean"],
            6_000.0
        );
    }
}
