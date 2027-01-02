// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure deterministic aggregation of validated public trial projections.

use std::{
    collections::{BTreeMap, BTreeSet},
    io::{self, Write},
};

use aiperf_core::model::report::accuracy_output::wilson_interval;
use aiperf_core::model::report::statistics::student_t_critical;
use serde::{Deserialize, Deserializer, Serialize, Serializer, de, ser::SerializeStruct};

use crate::model::report::{
    generation::is_sha256,
    plan::{
        AgentIdentityV1, MAX_PUBLIC_JSON_BYTES, MAX_REPORT_ROWS, MAX_REPORT_TRIALS,
        PublicEvalRunPlanV1, bounded_vec,
    },
    row::{
        ClassifiedTrialRowV1, EvidenceHealth, RedactedEvidenceClaimV1, ResultMode, TerminalAxes,
        deserialize_evidence_claims, validate_evidence_claims, validate_terminal_axes,
    },
    vocabulary::{
        Authority, CauseCode, DenominatorPolicy, FiniteScore, IntegrityClass, PassPredicate,
        QualityKind, is_shareable_token,
    },
};

/// Rejected report input or unrepresentable finite aggregate; messages contain no input data.
#[derive(Debug, thiserror::Error)]
pub enum ReportError {
    /// Input did not match the resolved plan or retry selection policy.
    #[error("invalid report membership or retry lineage")]
    InvalidRows,
    /// Checked numeric aggregation would produce a non-finite public number.
    #[error("report statistic is not finite")]
    NonFinite,
    /// A deterministic renderer failed to encode a public report.
    #[error("report rendering failed")]
    Render,
}

fn finite(value: f64) -> Result<FiniteScore, ReportError> {
    FiniteScore::try_from(value).map_err(|_| ReportError::NonFinite)
}

pub(crate) struct BoundedWriter<W> {
    inner: W,
    bytes: usize,
    limit: usize,
}

impl<W> BoundedWriter<W> {
    pub(crate) fn new(inner: W, limit: usize) -> Self {
        Self {
            inner,
            bytes: 0,
            limit,
        }
    }

    pub(crate) fn into_inner(self) -> W {
        self.inner
    }
}

impl<W: Write> Write for BoundedWriter<W> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let next = self
            .bytes
            .checked_add(data.len())
            .ok_or_else(|| io::Error::other("public output exceeds bound"))?;
        if next > self.limit {
            return Err(io::Error::other("public output exceeds bound"));
        }
        self.inner.write_all(data)?;
        self.bytes = next;
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

fn encode_json_with_limit<W: Write>(
    report: &EvalRunReportV1,
    inner: W,
    limit: usize,
) -> Result<W, ReportError> {
    let mut writer = BoundedWriter::new(inner, limit);
    serde_json::to_writer_pretty(&mut writer, report).map_err(|_| ReportError::Render)?;
    Ok(writer.into_inner())
}

pub(crate) fn encode_json_bounded<W: Write>(
    report: &EvalRunReportV1,
    inner: W,
) -> Result<W, ReportError> {
    encode_json_with_limit(report, inner, MAX_PUBLIC_JSON_BYTES - 1)
}

const MAX_TRIALS_PER_ROW: usize = 101;
const MAX_REPORT_EVIDENCE_CLAIMS: usize = 400_000;
const MAX_CAUSES: usize = 32;

fn deserialize_trials<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<TrialSummaryV1>, D::Error> {
    bounded_vec::<_, TrialSummaryV1, MAX_TRIALS_PER_ROW>(deserializer)
}

fn deserialize_contributors<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<String>, D::Error> {
    bounded_vec::<_, String, MAX_REPORT_ROWS>(deserializer)
}

fn deserialize_causes<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<CauseCountV1>, D::Error> {
    bounded_vec::<_, CauseCountV1, MAX_CAUSES>(deserializer)
}

fn deserialize_evidence_health<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<EvidenceHealthCountV1>, D::Error> {
    bounded_vec::<_, EvidenceHealthCountV1, 9>(deserializer)
}

fn deserialize_rows<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<RepetitionReportRowV1>, D::Error> {
    bounded_vec::<_, RepetitionReportRowV1, MAX_REPORT_ROWS>(deserializer)
}

fn deserialize_segments<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<ReportSegmentV1>, D::Error> {
    bounded_vec::<_, ReportSegmentV1, 9>(deserializer)
}

/// Closed confidence-interval method vocabulary.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ConfidenceMethodV1 {
    /// Two-sided Student-t mean interval.
    StudentT,
    /// Two-sided Wilson-score binomial interval.
    WilsonScore,
}

/// One-sided bounds of a two-sided 95% interval.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ConfidenceIntervalV1 {
    /// Declared statistical method.
    pub method: ConfidenceMethodV1,
    /// Two-sided confidence level.
    pub level: FiniteScore,
    /// Lower bound (unclipped Student-t for continuous reward).
    pub low: FiniteScore,
    /// Upper bound (unclipped Student-t for continuous reward).
    pub high: FiniteScore,
}

/// Selected finite reward observations, not retries or unscored rows.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ScoreSummaryV1 {
    /// Number of selected scored repetitions.
    pub n: u64,
    /// Arithmetic mean.
    pub mean: FiniteScore,
    /// Minimum observed reward.
    pub min: FiniteScore,
    /// Maximum observed reward.
    pub max: FiniteScore,
    /// Sample standard deviation (`ddof=1`) when n>=2.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_sd: Option<FiniteScore>,
    /// Standard error when n>=2.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub standard_error: Option<FiniteScore>,
    /// Two-sided Student-t CI when n>=2.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confidence_interval: Option<ConfidenceIntervalV1>,
    /// Ordered selected trial identifiers that contributed actual scores.
    #[serde(deserialize_with = "deserialize_contributors")]
    pub contributing_trials: Vec<String>,
}

/// Binary accuracy, absent entirely for a continuous-only predicate or empty eligible set.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PassSummaryV1 {
    /// Selected passing scores.
    pub passes: u64,
    /// Selected scored plus selected valid-unscored repetitions.
    pub eligible: u64,
    /// Exact binary pass fraction.
    pub rate: FiniteScore,
    /// Two-sided Wilson-score interval, absent for n<2.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confidence_interval: Option<ConfidenceIntervalV1>,
}

/// Public reason and number of trials excluded under it.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CauseCountV1 {
    /// Closed sanitized cause token.
    pub cause: CauseCode,
    /// Number of excluded trial terminals with the cause.
    pub count: u64,
}

/// Number of redacted evidence claims in one declared health state.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct EvidenceHealthCountV1 {
    /// Closed health vocabulary, ordered by its declared variants.
    pub health: EvidenceHealth,
    /// Number of claims across all trials in this segment.
    pub count: u64,
}

/// Coverage for one declared mode × authority segment.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CoverageV1 {
    /// Requested independent task repetitions.
    pub requested: u64,
    /// Repetitions with at least one terminal projection; this projection
    /// always sets it equal to [`CoverageV1::terminal`].
    pub started: u64,
    /// Repetitions with at least one terminal projection.
    pub terminal: u64,
    /// Selected valid scored repetitions.
    pub scored: u64,
    /// Selected valid but unscored repetitions.
    pub valid_unscored: u64,
    /// Selected valid non-accuracy repetitions.
    pub valid_not_applicable: u64,
    /// Trials excluded due to invalid integrity or cancellation.
    pub excluded_trials: u64,
    /// Extra trials with explicit retry lineage, never samples.
    pub retries: u64,
    /// Requested repetitions without an eligible selected terminal.
    pub missing: u64,
}

/// One public terminal, including unsuccessful trials retained before a retry.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TrialSummaryV1 {
    /// One-based trial ordinal.
    pub trial_ordinal: u32,
    /// Previous trial ordinal when retrying.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retry_of_trial_ordinal: Option<u32>,
    /// Execution terminal state.
    pub execution: crate::model::report::vocabulary::ExecutionState,
    /// Evidence integrity.
    pub integrity: IntegrityClass,
    /// Quality class.
    pub quality_kind: QualityKind,
    /// Selected finite score when scored.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selected_score: Option<FiniteScore>,
    /// Stable redacted cause if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cause: Option<CauseCode>,
    /// Bounded, path-free evidence claims and their declared health.
    #[serde(deserialize_with = "deserialize_evidence_claims")]
    pub evidence_claims: Vec<RedactedEvidenceClaimV1>,
    /// The only selected repetition terminal, if one exists.
    pub selected: bool,
}

/// Exactly one ordered row per requested task/repetition.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct RepetitionReportRowV1 {
    /// Public task identifier.
    pub task_id: String,
    /// One-based ordinal from the resolved eval run plan.
    pub task_ordinal: u32,
    /// One-based repetition ordinal.
    pub repetition_ordinal: u32,
    /// Declared result mode.
    pub result_mode: ResultMode,
    /// Declared authority.
    pub authority: Authority,
    /// Chosen valid trial, absent if none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selected_trial_ordinal: Option<u32>,
    /// All validated terminal projections, including excluded infra retries.
    #[serde(deserialize_with = "deserialize_trials")]
    pub trials: Vec<TrialSummaryV1>,
}

/// Per-mode/per-authority homogeneous report, with its agent identity visible.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ReportSegmentV1 {
    /// Result mode.
    pub result_mode: ResultMode,
    /// Score authority.
    pub authority: Authority,
    /// Distinguishes native quality from foreign harness numbers.
    pub agent_identity: AgentIdentityV1,
    /// Exact selected verifier metric key.
    pub score_metric: crate::model::report::vocabulary::ScoreMetric,
    /// Declared pass predicate.
    pub pass_predicate: PassPredicate,
    /// Versioned eligibility rule.
    pub denominator_policy: DenominatorPolicy,
    /// Explicit coverage, including excluded trials and missing units.
    pub coverage: CoverageV1,
    /// Sanitized exclusion histogram in stable cause-token order.
    #[serde(deserialize_with = "deserialize_causes")]
    pub excluded_causes: Vec<CauseCountV1>,
    /// Claim-count health rollup across selected and excluded trials.
    #[serde(deserialize_with = "deserialize_evidence_health")]
    pub evidence_health: Vec<EvidenceHealthCountV1>,
    /// Continuous reward summary, absent if no scored observations or non-accuracy mode.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<ScoreSummaryV1>,
    /// Binary accuracy, absent for `none`, no eligible rows, or non-accuracy mode.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pass: Option<PassSummaryV1>,
}

/// Strict public, shareable eval run report built without a protected dependency.
#[derive(Clone, Debug, PartialEq)]
pub struct EvalRunReportV1 {
    /// Report schema version.
    pub schema_version: String,
    /// Public eval run identifier.
    pub eval_run_id: String,
    /// SHA-256 of the public plan that supplied this report.
    pub public_plan_digest: String,
    /// Ordered requested repetition rows.
    pub rows: Vec<RepetitionReportRowV1>,
    /// Stable, non-pooled per-authority/mode summaries.
    pub segments: Vec<ReportSegmentV1>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawEvalRunReportV1 {
    schema_version: String,
    eval_run_id: String,
    public_plan_digest: String,
    #[serde(deserialize_with = "deserialize_rows")]
    rows: Vec<RepetitionReportRowV1>,
    #[serde(deserialize_with = "deserialize_segments")]
    segments: Vec<ReportSegmentV1>,
}

impl EvalRunReportV1 {
    /// Strictly decode bounded shareable bytes; the caller still owns no-follow file admission.
    pub fn decode_json(bytes: &[u8]) -> Result<Self, ReportError> {
        if bytes.len() > MAX_PUBLIC_JSON_BYTES {
            return Err(ReportError::InvalidRows);
        }
        serde_json::from_slice(bytes).map_err(|_| ReportError::InvalidRows)
    }

    /// Refuse untrusted or mutated report rows and summaries before public output.
    pub fn validate(&self) -> Result<(), ReportError> {
        if self.schema_version != "1.0"
            || !is_shareable_token(&self.eval_run_id)
            || !is_sha256(&self.public_plan_digest)
            || self.rows.is_empty()
            || self.rows.len() > MAX_REPORT_ROWS
            || self.segments.len() > 9
        {
            return Err(ReportError::InvalidRows);
        }
        let mut units = BTreeSet::new();
        let mut row_segments = BTreeSet::new();
        let mut last_ordinal = 0_u32;
        let mut last_repetition = 0_u32;
        let mut last_task_id = "";
        let mut expected_repetitions = None;
        let mut total_trials = 0_usize;
        let mut total_claims = 0_usize;
        for row in &self.rows {
            total_trials = total_trials
                .checked_add(row.trials.len())
                .ok_or(ReportError::InvalidRows)?;
            if total_trials > MAX_REPORT_TRIALS {
                return Err(ReportError::InvalidRows);
            }
            if row.task_ordinal == last_ordinal {
                if row.task_id != last_task_id
                    || last_repetition.checked_add(1) != Some(row.repetition_ordinal)
                {
                    return Err(ReportError::InvalidRows);
                }
            } else {
                if last_ordinal.checked_add(1) != Some(row.task_ordinal)
                    || row.repetition_ordinal != 1
                    || expected_repetitions.is_some_and(|count| count != last_repetition)
                {
                    return Err(ReportError::InvalidRows);
                }
                if last_ordinal != 0 {
                    expected_repetitions = Some(last_repetition);
                }
            }
            last_ordinal = row.task_ordinal;
            last_repetition = row.repetition_ordinal;
            last_task_id = &row.task_id;
            if !is_shareable_token(&row.task_id)
                || row.repetition_ordinal == 0
                || row.trials.len() > MAX_TRIALS_PER_ROW
                || (row.result_mode == ResultMode::DeterministicReplay
                    && row.authority != Authority::Unverified)
                || (row.result_mode == ResultMode::LiveAgentEvaluation
                    && row.authority == Authority::Unverified)
                || !units.insert((row.task_id.as_str(), row.repetition_ordinal))
            {
                return Err(ReportError::InvalidRows);
            }
            row_segments.insert((row.result_mode as u8, row.authority as u8));
            let mut expected_selected = None;
            for (index, trial) in row.trials.iter().enumerate() {
                let expected = u32::try_from(index + 1).map_err(|_| ReportError::InvalidRows)?;
                let is_valid = trial.integrity == IntegrityClass::Valid
                    && trial.execution
                        != crate::model::report::vocabulary::ExecutionState::Cancelled;
                if trial.trial_ordinal != expected
                    || trial.retry_of_trial_ordinal != (index > 0).then_some(expected - 1)
                    || trial.selected != (is_valid && index + 1 == row.trials.len())
                    || (index + 1 < row.trials.len() && is_valid)
                {
                    return Err(ReportError::InvalidRows);
                }
                total_claims = total_claims
                    .checked_add(trial.evidence_claims.len())
                    .ok_or(ReportError::InvalidRows)?;
                if total_claims > MAX_REPORT_EVIDENCE_CLAIMS {
                    return Err(ReportError::InvalidRows);
                }
                validate_evidence_claims(
                    trial.integrity,
                    trial.quality_kind,
                    &trial.evidence_claims,
                )
                .map_err(|_| ReportError::InvalidRows)?;
                validate_terminal_axes(TerminalAxes {
                    result_mode: row.result_mode,
                    authority: row.authority,
                    execution: trial.execution,
                    integrity: trial.integrity,
                    quality_kind: trial.quality_kind,
                    selected_score: trial.selected_score,
                    cause: trial.cause,
                })
                .map_err(|_| ReportError::InvalidRows)?;
                if trial.selected {
                    expected_selected = Some(trial.trial_ordinal);
                }
            }
            if row.selected_trial_ordinal != expected_selected {
                return Err(ReportError::InvalidRows);
            }
        }
        if expected_repetitions.is_some_and(|count| count != last_repetition) {
            return Err(ReportError::InvalidRows);
        }
        let mut segments = BTreeSet::new();
        let mut previous_segment = None;
        let first = self.segments.first().ok_or(ReportError::InvalidRows)?;
        for segment in &self.segments {
            let key = (segment.result_mode as u8, segment.authority as u8);
            if previous_segment.is_some_and(|previous| key <= previous)
                || !segments.insert(key)
                || segment.agent_identity.validate().is_err()
                || segment.agent_identity != first.agent_identity
                || segment.score_metric != first.score_metric
                || segment.pass_predicate != first.pass_predicate
                || segment.denominator_policy != first.denominator_policy
                || (segment.authority == Authority::HarborReported
                    && !matches!(segment.agent_identity, AgentIdentityV1::Harbor { .. }))
                || (segment.authority == Authority::AiperfVerified
                    && !matches!(segment.agent_identity, AgentIdentityV1::Native { .. }))
            {
                return Err(ReportError::InvalidRows);
            }
            previous_segment = Some(key);
            let expected = aggregate_segment(
                segment,
                self.rows.iter().filter(|row| {
                    row.result_mode == segment.result_mode && row.authority == segment.authority
                }),
            )?;
            if &expected != segment {
                return Err(ReportError::InvalidRows);
            }
        }
        if row_segments != segments {
            return Err(ReportError::InvalidRows);
        }
        Ok(())
    }
}

impl Serialize for EvalRunReportV1 {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.validate().map_err(serde::ser::Error::custom)?;
        let mut output = serializer.serialize_struct("EvalRunReportV1", 5)?;
        output.serialize_field("schema_version", &self.schema_version)?;
        output.serialize_field("eval_run_id", &self.eval_run_id)?;
        output.serialize_field("public_plan_digest", &self.public_plan_digest)?;
        output.serialize_field("rows", &self.rows)?;
        output.serialize_field("segments", &self.segments)?;
        output.end()
    }
}

impl<'de> Deserialize<'de> for EvalRunReportV1 {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = RawEvalRunReportV1::deserialize(deserializer)?;
        let report = Self {
            schema_version: raw.schema_version,
            eval_run_id: raw.eval_run_id,
            public_plan_digest: raw.public_plan_digest,
            rows: raw.rows,
            segments: raw.segments,
        };
        report.validate().map_err(de::Error::custom)?;
        Ok(report)
    }
}

fn trial_id(row: &RepetitionReportRowV1, trial: u32) -> String {
    format!(
        "{}:rep-{:04}:trial-{:04}",
        row.task_id, row.repetition_ordinal, trial
    )
}

fn score_summary(
    values: Vec<(FiniteScore, String)>,
) -> Result<Option<ScoreSummaryV1>, ReportError> {
    if values.is_empty() {
        return Ok(None);
    }
    let mut mean = 0.0_f64;
    let mut squared = 0.0_f64;
    let mut min = values[0].0.get();
    let mut max = min;
    for (index, (value, _)) in values.iter().enumerate() {
        let value = value.get();
        let delta = value - mean;
        mean += delta / (index + 1) as f64;
        squared += delta * (value - mean);
        min = min.min(value);
        max = max.max(value);
        if !mean.is_finite() || !squared.is_finite() {
            return Err(ReportError::NonFinite);
        }
    }
    let (sample_sd, standard_error, confidence_interval) = if values.len() >= 2 {
        let sd = finite((squared / (values.len() - 1) as f64).max(0.0).sqrt())?;
        let se = finite(sd.get() / (values.len() as f64).sqrt())?;
        let t = student_t_critical(0.95, values.len() - 1).map_err(|_| ReportError::NonFinite)?;
        let half = t * se.get();
        (
            Some(sd),
            Some(se),
            Some(ConfidenceIntervalV1 {
                method: ConfidenceMethodV1::StudentT,
                level: finite(0.95)?,
                low: finite(mean - half)?,
                high: finite(mean + half)?,
            }),
        )
    } else {
        (None, None, None)
    };
    Ok(Some(ScoreSummaryV1 {
        n: values.len() as u64,
        mean: finite(mean)?,
        min: finite(min)?,
        max: finite(max)?,
        sample_sd,
        standard_error,
        confidence_interval,
        contributing_trials: values.into_iter().map(|(_, id)| id).collect(),
    }))
}

fn pass_summary(passes: u64, eligible: u64) -> Result<Option<PassSummaryV1>, ReportError> {
    if eligible == 0 {
        return Ok(None);
    }
    let n = eligible as f64;
    let p = passes as f64 / n;
    let confidence_interval = if eligible >= 2 {
        let interval = wilson_interval(passes, eligible);
        Some(ConfidenceIntervalV1 {
            method: ConfidenceMethodV1::WilsonScore,
            level: finite(0.95)?,
            low: finite(interval.low)?,
            high: finite(interval.high)?,
        })
    } else {
        None
    };
    Ok(Some(PassSummaryV1 {
        passes,
        eligible,
        rate: finite(p)?,
        confidence_interval,
    }))
}

fn aggregate_segment<'a>(
    header: &ReportSegmentV1,
    rows: impl Iterator<Item = &'a RepetitionReportRowV1>,
) -> Result<ReportSegmentV1, ReportError> {
    let mode = header.result_mode;
    let mut coverage = CoverageV1::default();
    let mut excluded = BTreeMap::<String, (CauseCode, u64)>::new();
    let mut evidence_health = BTreeMap::<EvidenceHealth, u64>::new();
    let mut values = Vec::new();
    let mut passes = 0_u64;
    let mut eligible = 0_u64;
    for row in rows {
        coverage.requested += 1;
        if !row.trials.is_empty() {
            coverage.started += 1;
            coverage.terminal += 1;
        }
        coverage.retries += row
            .trials
            .iter()
            .filter(|trial| trial.retry_of_trial_ordinal.is_some())
            .count() as u64;
        for trial in &row.trials {
            for claim in &trial.evidence_claims {
                *evidence_health.entry(claim.health()).or_default() += 1;
            }
            if !trial.selected {
                coverage.excluded_trials += 1;
                if let Some(cause) = trial.cause {
                    let key = cause.as_str().to_owned();
                    excluded.entry(key).or_insert((cause, 0)).1 += 1;
                } else {
                    return Err(ReportError::InvalidRows);
                }
            }
        }
        let Some(selected) = row.trials.iter().find(|trial| trial.selected) else {
            coverage.missing += 1;
            continue;
        };
        match selected.quality_kind {
            QualityKind::VerifiedScore | QualityKind::ForeignReported => {
                coverage.scored += 1;
                if mode == ResultMode::LiveAgentEvaluation {
                    let score = selected.selected_score.ok_or(ReportError::InvalidRows)?;
                    values.push((score, trial_id(row, selected.trial_ordinal)));
                    if let Some(passed) = header.pass_predicate.passes(score) {
                        eligible += 1;
                        passes += u64::from(passed);
                    }
                }
            }
            QualityKind::ValidUnscored => {
                coverage.valid_unscored += 1;
                if mode == ResultMode::LiveAgentEvaluation
                    && header.pass_predicate != PassPredicate::None
                {
                    eligible += 1;
                }
            }
            QualityKind::NotApplicable => coverage.valid_not_applicable += 1,
        }
    }
    Ok(ReportSegmentV1 {
        result_mode: mode,
        authority: header.authority,
        agent_identity: header.agent_identity.clone(),
        score_metric: header.score_metric.clone(),
        pass_predicate: header.pass_predicate,
        denominator_policy: header.denominator_policy,
        coverage,
        excluded_causes: excluded
            .into_values()
            .map(|(cause, count)| CauseCountV1 { cause, count })
            .collect(),
        evidence_health: evidence_health
            .into_iter()
            .map(|(health, count)| EvidenceHealthCountV1 { health, count })
            .collect(),
        score: if mode == ResultMode::LiveAgentEvaluation {
            score_summary(values)?
        } else {
            None
        },
        pass: if mode == ResultMode::LiveAgentEvaluation
            && header.pass_predicate != PassPredicate::None
        {
            pass_summary(passes, eligible)?
        } else {
            None
        },
    })
}

/// Build one report from the public plan and all classified terminal projections.
///
/// Rejects duplicate/gapped retries, trials after a selected valid outcome,
/// mismatched task identity or mode/authority, and unbounded trial input.
/// No journal, protected terminal or eval type is available to this function.
pub fn build_eval_run_report(
    plan: &PublicEvalRunPlanV1,
    trials: &[ClassifiedTrialRowV1],
) -> Result<EvalRunReportV1, ReportError> {
    if trials.len() > MAX_REPORT_TRIALS
        || trials.len()
            > plan
                .tasks()
                .len()
                .saturating_mul(plan.repetitions() as usize)
                .saturating_mul(plan.max_infra_retries() as usize + 1)
    {
        return Err(ReportError::InvalidRows);
    }
    trials.iter().try_fold(0_usize, |total, trial| {
        total
            .checked_add(trial.evidence_claims().len())
            .filter(|count| *count <= MAX_REPORT_EVIDENCE_CLAIMS)
            .ok_or(ReportError::InvalidRows)
    })?;
    let mut by_unit = BTreeMap::<(&str, u32), Vec<&ClassifiedTrialRowV1>>::new();
    let tasks: BTreeMap<_, _> = plan
        .tasks()
        .iter()
        .map(|task| (task.task_id.as_str(), task))
        .collect();
    let mut identities = BTreeSet::new();
    for trial in trials {
        let task = tasks.get(trial.task_id()).ok_or(ReportError::InvalidRows)?;
        if task.task_digest != trial.task_digest()
            || task.result_mode != trial.result_mode()
            || task.authority != trial.authority()
            || trial.repetition_index() > plan.repetitions()
            || trial.trial_index() > plan.max_infra_retries() + 1
            || !identities.insert((
                trial.task_id(),
                trial.repetition_index(),
                trial.trial_index(),
            ))
        {
            return Err(ReportError::InvalidRows);
        }
        by_unit
            .entry((trial.task_id(), trial.repetition_index()))
            .or_default()
            .push(trial);
    }
    let mut rows = Vec::new();
    for task in plan.tasks() {
        for repetition_index in 1..=plan.repetitions() {
            let mut candidates = by_unit
                .remove(&(task.task_id.as_str(), repetition_index))
                .unwrap_or_default();
            candidates.sort_by_key(|row| row.trial_index());
            let mut is_previous_valid = false;
            let mut summaries = Vec::new();
            for (index, candidate) in candidates.iter().enumerate() {
                let expected = u32::try_from(index + 1).map_err(|_| ReportError::InvalidRows)?;
                if candidate.trial_index() != expected
                    || (index == 0 && candidate.retry_of().is_some())
                    || (index > 0 && candidate.retry_of() != Some(expected - 1))
                    || is_previous_valid
                {
                    return Err(ReportError::InvalidRows);
                }
                let is_valid = candidate.integrity() == IntegrityClass::Valid
                    && candidate.execution()
                        != crate::model::report::vocabulary::ExecutionState::Cancelled;
                if index + 1 < candidates.len() && is_valid {
                    return Err(ReportError::InvalidRows);
                }
                is_previous_valid = is_valid;
                summaries.push(TrialSummaryV1 {
                    trial_ordinal: candidate.trial_index(),
                    retry_of_trial_ordinal: candidate.retry_of(),
                    execution: candidate.execution(),
                    integrity: candidate.integrity(),
                    quality_kind: candidate.quality_kind(),
                    selected_score: candidate.selected_score(),
                    cause: candidate.cause(),
                    evidence_claims: candidate.evidence_claims().to_vec(),
                    selected: is_valid,
                });
            }
            let selected_trial_ordinal = summaries
                .iter()
                .find(|trial| trial.selected)
                .map(|trial| trial.trial_ordinal);
            rows.push(RepetitionReportRowV1 {
                task_id: task.task_id.clone(),
                task_ordinal: task.ordinal,
                repetition_ordinal: repetition_index,
                result_mode: task.result_mode,
                authority: task.authority,
                selected_trial_ordinal,
                trials: summaries,
            });
        }
    }
    let mut segments = Vec::new();
    for mode in [
        ResultMode::LiveAgentEvaluation,
        ResultMode::DeterministicReplay,
        ResultMode::NonAccuracyDiagnostic,
    ] {
        for authority in [
            Authority::AiperfVerified,
            Authority::HarborReported,
            Authority::Unverified,
        ] {
            if rows
                .iter()
                .any(|row| row.result_mode == mode && row.authority == authority)
            {
                let header = ReportSegmentV1 {
                    result_mode: mode,
                    authority,
                    agent_identity: plan.agent_identity().clone(),
                    score_metric: plan.score_metric().clone(),
                    pass_predicate: plan.pass_predicate(),
                    denominator_policy: plan.denominator_policy(),
                    coverage: CoverageV1::default(),
                    excluded_causes: Vec::new(),
                    evidence_health: Vec::new(),
                    score: None,
                    pass: None,
                };
                segments.push(aggregate_segment(
                    &header,
                    rows.iter()
                        .filter(|row| row.result_mode == mode && row.authority == authority),
                )?);
            }
        }
    }
    let report = EvalRunReportV1 {
        schema_version: "1.0".to_owned(),
        eval_run_id: plan.eval_run_id().to_owned(),
        public_plan_digest: plan.public_plan_digest().to_owned(),
        rows,
        segments,
    };
    encode_json_bounded(&report, io::sink())?;
    Ok(report)
}
