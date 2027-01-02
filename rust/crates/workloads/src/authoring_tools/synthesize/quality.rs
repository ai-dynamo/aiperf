// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! `quality.json` producer.
//!
//! Mirrors `aiperf.dataset.agentic_code_gen.reporting.metrics.{compute_quality_report,
//! config_summary, build_quality_metric}` from the upstream Python implementation,
//! operating on the already-synthesized session list.

use aiperf_core::cpython_compat::round::round_digits;
use serde::Serialize;

use super::config::SessionDistributionConfig;
use super::report::{PercentileStats, pct_error, percentile_stats};
use super::synth::{SessionEndReason, SynthesizedSession};

/// One observed-vs-target metric block in `quality.json`.
#[derive(Clone, Debug, Serialize)]
pub struct QualityMetric {
    pub target_mean: Option<f64>,
    pub target_median: Option<f64>,
    pub observed: PercentileStats,
    pub pct_error_mean: Option<f64>,
    pub pct_error_median: Option<f64>,
}

impl QualityMetric {
    fn build(arr: &[f64], target_mean: Option<f64>, target_median: Option<f64>) -> Self {
        let observed = percentile_stats(arr, Some(2));
        let pct_error_mean = target_mean.map(|t| round_digits(pct_error(t, observed.mean), 2));
        let pct_error_median =
            target_median.map(|t| round_digits(pct_error(t, observed.median), 2));
        Self {
            target_mean,
            target_median,
            observed,
            pct_error_mean,
            pct_error_median,
        }
    }
}

/// Session-end breakdown matching `SessionEndStats.model_dump()` upstream.
#[derive(Clone, Debug, Serialize)]
pub struct SessionEndStats {
    pub total_sessions: usize,
    pub forced_retires: usize,
    pub probabilistic_resets: usize,
    pub target_turn_completions: usize,
    pub restart_splits: usize,
    pub retire_fraction: f64,
    pub reset_fraction: f64,
    pub target_turn_fraction: f64,
    pub restart_split_fraction: f64,
    pub final_context_utilization: PercentileStats,
}

/// The `observed_vs_target` block of `quality.json`, in the upstream Python
/// dict's insertion order. A metric is omitted when it has no samples.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ObservedVsTarget {
    /// Initial context tokens against layer 1 + 1.5 + layer 2 targets.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub initial_context: Option<QualityMetric>,
    /// Output tokens per turn against the generation-length targets.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub generation_length: Option<QualityMetric>,
    /// New user tokens per later turn against the configured targets.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub new_tokens_per_turn: Option<QualityMetric>,
    /// Inter-turn delays, which have no target.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inter_turn_delay_ms: Option<QualityMetric>,
    /// Turns per session against the explicit turn-count targets, when set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turns_per_session: Option<QualityMetric>,
}

/// Top-level `quality.json` shape matching `QualityReport.model_dump()`.
#[derive(Clone, Debug, Serialize)]
pub struct QualityReport {
    pub config_summary: serde_json::Value,
    pub observed_vs_target: ObservedVsTarget,
    pub session_stats: PercentileStats,
    pub session_end_stats: SessionEndStats,
}

/// Serialize and write a `QualityReport` to `quality.json` with 2-space indent
/// to mirror upstream `orjson.OPT_INDENT_2`.
pub fn write_quality(path: &Path, report: &QualityReport) -> anyhow::Result<()> {
    let bytes = serde_json::to_vec_pretty(report)?;
    std::fs::write(path, bytes)
        .map_err(|e| anyhow::anyhow!("failed to write {}: {e}", path.display()))?;
    Ok(())
}

use std::path::Path;

/// Compute the structured `quality.json` payload from the synthesized sessions.
pub fn compute_quality_report(
    sessions: &[SynthesizedSession],
    config: &SessionDistributionConfig,
) -> anyhow::Result<QualityReport> {
    let mut all_initial_ctx: Vec<f64> = Vec::new();
    let mut all_new_tokens: Vec<f64> = Vec::new();
    let mut all_output_lens: Vec<f64> = Vec::new();
    let mut all_delays: Vec<f64> = Vec::new();
    let mut turns_per_session: Vec<f64> = Vec::new();
    let mut final_context_utils: Vec<f64> = Vec::new();
    let mut forced_retires = 0usize;
    let mut probabilistic_resets = 0usize;
    let mut target_turn_completions = 0usize;
    let mut restart_splits = 0usize;

    for session in sessions {
        turns_per_session.push(session.turns.len() as f64);

        match session.end_reason {
            SessionEndReason::ForcedRetire => forced_retires += 1,
            SessionEndReason::ProbabilisticReset => probabilistic_resets += 1,
            SessionEndReason::RestartSplit => restart_splits += 1,
            SessionEndReason::TargetTurnCount => target_turn_completions += 1,
        }

        let last_turn = session.turns.last().ok_or_else(|| {
            anyhow::anyhow!("synthesized session {} has no turns", session.session_id)
        })?;
        final_context_utils.push(last_turn.input_length as f64 / config.max_prompt_tokens as f64);

        for turn in &session.turns {
            if turn.turn_index == 0 {
                all_initial_ctx.push(turn.input_length as f64);
            } else {
                all_new_tokens.push(turn.new_tokens as f64);
                all_delays.push(turn.delay_ms);
            }
            all_output_lens.push(turn.output_length as f64);
        }
    }

    // observed_vs_target: a metric block is present only when it has samples.
    let observed_vs_target = ObservedVsTarget {
        initial_context: (!all_initial_ctx.is_empty()).then(|| {
            let l1 = config.cache.layer1_tokens as f64;
            let l15 = config.cache.layer1_5_tokens as f64;
            QualityMetric::build(
                &all_initial_ctx,
                Some(l1 + l15 + config.cache.layer2.mean),
                Some(l1 + l15 + config.cache.layer2.median),
            )
        }),
        generation_length: (!all_output_lens.is_empty()).then(|| {
            QualityMetric::build(
                &all_output_lens,
                Some(config.generation_length.mean),
                Some(config.generation_length.median),
            )
        }),
        new_tokens_per_turn: (!all_new_tokens.is_empty()).then(|| {
            QualityMetric::build(
                &all_new_tokens,
                Some(config.new_tokens_per_turn.params.mean),
                Some(config.new_tokens_per_turn.params.median),
            )
        }),
        inter_turn_delay_ms: (!all_delays.is_empty())
            .then(|| QualityMetric::build(&all_delays, None, None)),
        turns_per_session: (!turns_per_session.is_empty()).then(|| {
            QualityMetric::build(
                &turns_per_session,
                config.turns.as_ref().map(|t| t.mean as f64),
                config.turns.as_ref().map(|t| t.median as f64),
            )
        }),
    };

    let session_stats = percentile_stats(
        if turns_per_session.is_empty() {
            &[0.0_f64]
        } else {
            &turns_per_session
        },
        Some(2),
    );

    let total = sessions.len();
    let fcu = percentile_stats(
        if final_context_utils.is_empty() {
            &[0.0_f64]
        } else {
            &final_context_utils
        },
        Some(2),
    );
    let session_end_stats = SessionEndStats {
        total_sessions: total,
        forced_retires,
        probabilistic_resets,
        target_turn_completions,
        restart_splits,
        retire_fraction: round_digits(forced_retires as f64 / total.max(1) as f64, 4),
        reset_fraction: round_digits(probabilistic_resets as f64 / total.max(1) as f64, 4),
        target_turn_fraction: round_digits(target_turn_completions as f64 / total.max(1) as f64, 4),
        restart_split_fraction: round_digits(restart_splits as f64 / total.max(1) as f64, 4),
        final_context_utilization: fcu,
    };

    Ok(QualityReport {
        config_summary: config_summary(config),
        observed_vs_target,
        session_stats,
        session_end_stats,
    })
}

/// Flat readable config parameters used as `config_summary` in `quality.json`.
///
/// Mirrors `metrics.config_summary` upstream; field order must match so the
/// Python-generated JSON keys and ours align.
pub fn config_summary(config: &SessionDistributionConfig) -> serde_json::Value {
    let l1 = config.cache.layer1_tokens as f64;
    let l15 = config.cache.layer1_5_tokens as f64;
    let mut summary = serde_json::Map::new();
    summary.insert(
        "initial_context_mean".to_string(),
        serde_json::json!(l1 + l15 + config.cache.layer2.mean),
    );
    summary.insert(
        "initial_context_median".to_string(),
        serde_json::json!(l1 + l15 + config.cache.layer2.median),
    );
    summary.insert(
        "layer1_tokens".to_string(),
        serde_json::json!(config.cache.layer1_tokens),
    );
    summary.insert(
        "layer1_5_tokens".to_string(),
        serde_json::json!(config.cache.layer1_5_tokens),
    );
    summary.insert(
        "layer2_mean".to_string(),
        serde_json::json!(config.cache.layer2.mean),
    );
    summary.insert(
        "layer2_median".to_string(),
        serde_json::json!(config.cache.layer2.median),
    );
    summary.insert(
        "num_groups".to_string(),
        serde_json::json!(config.cache.layer1_5_groups.num_groups),
    );
    summary.insert(
        "zipf_alpha".to_string(),
        serde_json::json!(config.cache.layer1_5_groups.zipf_alpha),
    );
    summary.insert(
        "new_tokens_per_turn_mean".to_string(),
        serde_json::json!(config.new_tokens_per_turn.params.mean),
    );
    summary.insert(
        "new_tokens_per_turn_median".to_string(),
        serde_json::json!(config.new_tokens_per_turn.params.median),
    );
    summary.insert(
        "generation_length_mean".to_string(),
        serde_json::json!(config.generation_length.mean),
    );
    summary.insert(
        "generation_length_median".to_string(),
        serde_json::json!(config.generation_length.median),
    );
    summary.insert(
        "max_prompt_tokens".to_string(),
        serde_json::json!(config.max_prompt_tokens),
    );
    summary.insert(
        "block_size".to_string(),
        serde_json::json!(config.block_size),
    );
    summary.insert(
        "inter_turn_delay_agentic_fraction".to_string(),
        serde_json::json!(config.inter_turn_delay.agentic_fraction),
    );
    summary.insert(
        "inter_turn_delay_agentic_mean_ms".to_string(),
        serde_json::json!(config.inter_turn_delay.agentic_delay.mean),
    );
    summary.insert(
        "inter_turn_delay_human_mean_ms".to_string(),
        serde_json::json!(config.inter_turn_delay.human_delay.mean),
    );
    summary.insert(
        "turn_mode_enabled".to_string(),
        serde_json::json!(config.turns.is_some() as i32),
    );

    if let Some(reset) = &config.reset {
        summary.insert(
            "reset_base_probability".to_string(),
            serde_json::json!(reset.base_probability),
        );
        summary.insert(
            "reset_context_scaling".to_string(),
            serde_json::json!(reset.context_scaling),
        );
    }
    if let Some(turns) = &config.turns {
        summary.insert("turns_mean".to_string(), serde_json::json!(turns.mean));
        summary.insert("turns_median".to_string(), serde_json::json!(turns.median));
        summary.insert("turns_min".to_string(), serde_json::json!(turns.min));
        summary.insert("turns_max".to_string(), serde_json::json!(turns.max));
        summary.insert(
            "turns_allow_truncation".to_string(),
            serde_json::json!(turns.allow_truncation as i32),
        );
        if let Some(trials) = turns.max_session_attempts {
            summary.insert(
                "turns_max_session_attempts".to_string(),
                serde_json::json!(trials),
            );
        }
    }
    serde_json::Value::Object(summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_session_without_turns_is_an_error() {
        let session = SynthesizedSession {
            session_id: "sess-empty".to_string(),
            group_id: 0,
            turns: Vec::new(),
            end_reason: SessionEndReason::TargetTurnCount,
            is_restart_continuation: false,
        };
        let error = compute_quality_report(&[session], &SessionDistributionConfig::default())
            .expect_err("an empty session cannot report a final context utilization");
        assert!(
            error.to_string().contains("sess-empty"),
            "error names the session: {error}"
        );
    }

    #[test]
    fn observed_vs_target_omits_metrics_without_samples() {
        let report = compute_quality_report(&[], &SessionDistributionConfig::default())
            .expect("no sessions is a valid empty report");
        let value = serde_json::to_value(&report).expect("quality report serializes");
        assert_eq!(value["observed_vs_target"], serde_json::json!({}));
    }
}
