// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic pure renderers over the already validated public report DTO.

use crate::model::report::{
    plan::MAX_PUBLIC_JSON_BYTES,
    row::{EvidenceHealth, ResultMode},
    v1::{BoundedWriter, EvalRunReportV1, ReportError, encode_json_bounded},
    vocabulary::{Authority, PassPredicate},
};

fn mode_name(mode: ResultMode) -> &'static str {
    match mode {
        ResultMode::LiveAgentEvaluation => "live_agent_evaluation",
        ResultMode::DeterministicReplay => "deterministic_replay",
        ResultMode::NonAccuracyDiagnostic => "non_accuracy_diagnostic",
    }
}

fn authority_name(authority: Authority) -> &'static str {
    match authority {
        Authority::AiperfVerified => "aiperf_verified",
        Authority::HarborReported => "harbor_reported",
        Authority::Unverified => "unverified",
    }
}

fn health_name(health: EvidenceHealth) -> &'static str {
    match health {
        EvidenceHealth::Healthy => "healthy",
        EvidenceHealth::Missing => "missing",
        EvidenceHealth::Unreadable => "unreadable",
        EvidenceHealth::WrongType => "wrong_type",
        EvidenceHealth::Oversize => "oversize",
        EvidenceHealth::DigestMismatch => "digest_mismatch",
        EvidenceHealth::DecodeFailed => "decode_failed",
        EvidenceHealth::Incomplete => "incomplete",
        EvidenceHealth::NotApplicable => "not_applicable",
    }
}

fn predicate_name(predicate: PassPredicate) -> String {
    match predicate {
        PassPredicate::Equals { .. } => "equals(1)".to_owned(),
        PassPredicate::AtLeast { threshold } => format!("at_least({})", threshold.get()),
        PassPredicate::None => "none".to_owned(),
    }
}

/// Render the canonical public JSON view with stable struct and vector ordering.
pub fn render_json(report: &EvalRunReportV1) -> Result<String, ReportError> {
    let mut bytes = encode_json_bounded(report, Vec::new())?;
    bytes.push(b'\n');
    String::from_utf8(bytes).map_err(|_| ReportError::Render)
}

/// Render stable LF-delimited CSV: requested repetition rows and explicit aggregate rows.
pub fn render_csv(report: &EvalRunReportV1) -> Result<String, ReportError> {
    encode_json_bounded(report, std::io::sink())?;
    let mut writer =
        csv::Writer::from_writer(BoundedWriter::new(Vec::new(), MAX_PUBLIC_JSON_BYTES));
    writer
        .write_record([
            "row_class",
            "eval_run_id",
            "task_id",
            "repetition_ordinal",
            "result_mode",
            "authority",
            "agent_identity",
            "selected_trial",
            "trials",
            "scored",
            "valid_unscored",
            "excluded_trials",
            "missing",
            "passes",
            "eligible",
            "pass_rate",
            "mean_reward",
            "score_n",
            "score_ci_low",
            "score_ci_high",
            "pass_ci_low",
            "pass_ci_high",
            "score_metric",
            "pass_predicate",
            "denominator_policy",
            "excluded_causes",
            "evidence_health",
        ])
        .map_err(|_| ReportError::Render)?;
    let agent_labels = report
        .segments
        .iter()
        .map(|segment| segment.agent_identity.label())
        .collect::<Vec<_>>();
    let predicate_labels = report
        .segments
        .iter()
        .map(|segment| predicate_name(segment.pass_predicate))
        .collect::<Vec<_>>();
    for row in &report.rows {
        let segment_index = report
            .segments
            .iter()
            .position(|segment| {
                segment.result_mode == row.result_mode && segment.authority == row.authority
            })
            .ok_or(ReportError::InvalidRows)?;
        let segment = &report.segments[segment_index];
        let agent_label = &agent_labels[segment_index];
        let selected = row
            .selected_trial_ordinal
            .map(|value| value.to_string())
            .unwrap_or_default();
        let trials = row.trials.len().to_string();
        let mode = mode_name(row.result_mode);
        let authority = authority_name(row.authority);
        writer
            .write_record([
                "repetition",
                report.eval_run_id.as_str(),
                row.task_id.as_str(),
                &row.repetition_ordinal.to_string(),
                mode,
                authority,
                agent_label.as_str(),
                &selected,
                &trials,
                &row.trials
                    .iter()
                    .filter(|trial| trial.selected && trial.selected_score.is_some())
                    .count()
                    .to_string(),
                &row.trials
                    .iter()
                    .filter(|trial| {
                        trial.selected
                            && trial.quality_kind
                                == crate::model::report::vocabulary::QualityKind::ValidUnscored
                    })
                    .count()
                    .to_string(),
                &row.trials
                    .iter()
                    .filter(|trial| !trial.selected)
                    .count()
                    .to_string(),
                if selected.is_empty() { "1" } else { "0" },
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                segment.score_metric.as_str(),
                predicate_labels[segment_index].as_str(),
                "model_attributable_v1",
                "",
                "",
            ])
            .map_err(|_| ReportError::Render)?;
    }
    for (index, segment) in report.segments.iter().enumerate() {
        let agent_label = &agent_labels[index];
        let predicate_label = &predicate_labels[index];
        let mode = mode_name(segment.result_mode);
        let authority = authority_name(segment.authority);
        let causes = segment
            .excluded_causes
            .iter()
            .map(|item| {
                let name = serde_json::to_value(item.cause).map_err(|_| ReportError::Render)?;
                Ok(format!(
                    "{}:{}",
                    name.as_str().ok_or(ReportError::Render)?,
                    item.count
                ))
            })
            .collect::<Result<Vec<_>, ReportError>>()?
            .join(";");
        let health = segment
            .evidence_health
            .iter()
            .map(|item| format!("{}:{}", health_name(item.health), item.count))
            .collect::<Vec<_>>()
            .join(";");
        writer
            .write_record([
                "aggregate",
                report.eval_run_id.as_str(),
                "",
                "",
                mode,
                authority,
                agent_label.as_str(),
                "",
                &(segment.coverage.terminal + segment.coverage.retries).to_string(),
                &segment.coverage.scored.to_string(),
                &segment.coverage.valid_unscored.to_string(),
                &segment.coverage.excluded_trials.to_string(),
                &segment.coverage.missing.to_string(),
                &segment
                    .pass
                    .as_ref()
                    .map(|pass| pass.passes.to_string())
                    .unwrap_or_default(),
                &segment
                    .pass
                    .as_ref()
                    .map(|pass| pass.eligible.to_string())
                    .unwrap_or_default(),
                &segment
                    .pass
                    .as_ref()
                    .map(|pass| pass.rate.get().to_string())
                    .unwrap_or_default(),
                &segment
                    .score
                    .as_ref()
                    .map(|score| score.mean.get().to_string())
                    .unwrap_or_default(),
                &segment
                    .score
                    .as_ref()
                    .map(|score| score.n.to_string())
                    .unwrap_or_default(),
                &segment
                    .score
                    .as_ref()
                    .and_then(|score| score.confidence_interval.as_ref())
                    .map(|ci| ci.low.get().to_string())
                    .unwrap_or_default(),
                &segment
                    .score
                    .as_ref()
                    .and_then(|score| score.confidence_interval.as_ref())
                    .map(|ci| ci.high.get().to_string())
                    .unwrap_or_default(),
                &segment
                    .pass
                    .as_ref()
                    .and_then(|pass| pass.confidence_interval.as_ref())
                    .map(|ci| ci.low.get().to_string())
                    .unwrap_or_default(),
                &segment
                    .pass
                    .as_ref()
                    .and_then(|pass| pass.confidence_interval.as_ref())
                    .map(|ci| ci.high.get().to_string())
                    .unwrap_or_default(),
                segment.score_metric.as_str(),
                predicate_label.as_str(),
                "model_attributable_v1",
                &causes,
                &health,
            ])
            .map_err(|_| ReportError::Render)?;
    }
    String::from_utf8(
        writer
            .into_inner()
            .map_err(|_| ReportError::Render)?
            .into_inner(),
    )
    .map_err(|_| ReportError::Render)
}

/// Render a deterministic human summary that prominently distinguishes agent identity.
pub fn render_md(report: &EvalRunReportV1) -> Result<String, ReportError> {
    encode_json_bounded(report, std::io::sink())?;
    let agent = report
        .segments
        .first()
        .ok_or(ReportError::InvalidRows)?
        .agent_identity
        .label();
    let mut text = format!(
        "# Eval run report: {} — {agent}\n\nPublic plan: `{}`\n\n",
        report.eval_run_id, report.public_plan_digest
    );
    for (index, segment) in report.segments.iter().enumerate() {
        let mode = mode_name(segment.result_mode);
        let authority = authority_name(segment.authority);
        text.push_str(&format!(
            "## {mode} × {authority} — {}\n\n",
            segment.agent_identity.label()
        ));
        text.push_str(&format!(
            "Metric: `{}` · pass predicate: `{}` · denominator: `model_attributable_v1`\n\n",
            segment.score_metric,
            predicate_name(segment.pass_predicate)
        ));
        let c = &segment.coverage;
        text.push_str(&format!("Coverage: {} requested, {} started, {} scored, {} valid-unscored, {} valid-not-applicable, {} excluded trials, {} retries, {} missing.\n\n", c.requested, c.started, c.scored, c.valid_unscored, c.valid_not_applicable, c.excluded_trials, c.retries, c.missing));
        if let Some(pass) = &segment.pass {
            text.push_str(&format!(
                "Pass rate: {} passed / {} eligible = {} ({} scored, {} valid-unscored).\n\n",
                pass.passes,
                pass.eligible,
                pass.rate.get(),
                c.scored,
                c.valid_unscored
            ));
            if let Some(ci) = &pass.confidence_interval {
                text.push_str(&format!(
                    "Pass-rate 95% Wilson-score CI: [{}, {}].\n\n",
                    ci.low.get(),
                    ci.high.get()
                ));
            }
        }
        if let Some(score) = &segment.score {
            text.push_str(&format!(
                "Mean reward: {} (n={}, min={}, max={}).\n\n",
                score.mean.get(),
                score.n,
                score.min.get(),
                score.max.get()
            ));
            if let (Some(ci), Some(sd), Some(se)) = (
                &score.confidence_interval,
                score.sample_sd,
                score.standard_error,
            ) {
                text.push_str(&format!(
                    "Reward 95% Student-t CI: [{}, {}]; sample SD={}, SE={}.\n\n",
                    ci.low.get(),
                    ci.high.get(),
                    sd.get(),
                    se.get()
                ));
            }
        }
        if !segment.excluded_causes.is_empty() {
            text.push_str("Excluded causes:\n");
            for cause in &segment.excluded_causes {
                let code = serde_json::to_value(cause.cause).map_err(|_| ReportError::Render)?;
                text.push_str(&format!(
                    "- `{}`: {}\n",
                    code.as_str().ok_or(ReportError::Render)?,
                    cause.count
                ));
            }
            if !segment.evidence_health.is_empty() {
                text.push('\n');
            }
        }
        if !segment.evidence_health.is_empty() {
            text.push_str("Evidence health (redacted claim counts):\n");
            for item in &segment.evidence_health {
                text.push_str(&format!(
                    "- `{}`: {}\n",
                    health_name(item.health),
                    item.count
                ));
            }
        }
        if index + 1 < report.segments.len() {
            text.push('\n');
        }
    }
    if text.len() > MAX_PUBLIC_JSON_BYTES {
        return Err(ReportError::Render);
    }
    Ok(text)
}
