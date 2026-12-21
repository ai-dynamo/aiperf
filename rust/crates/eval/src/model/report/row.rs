// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Strict public trial projections without protected paths or score lineage.

use serde::{Deserialize, Deserializer, Serialize, de};

use crate::model::report::{
    generation::is_sha256,
    plan::bounded_vec,
    vocabulary::{
        Authority, CauseCode, ExecutionState, FiniteScore, HarborExceptionClass, IntegrityClass,
        QualityKind, is_shareable_token, present_field,
    },
};

pub(crate) const MAX_EVIDENCE_CLAIMS_PER_TRIAL: usize = 16;

pub(crate) fn deserialize_evidence_claims<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<RedactedEvidenceClaimV1>, D::Error> {
    bounded_vec::<_, RedactedEvidenceClaimV1, MAX_EVIDENCE_CLAIMS_PER_TRIAL>(deserializer)
}

/// Declared result mode used to separate accuracy from replay and diagnostics.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ResultMode {
    /// An agent acted live and its quality can enter an accuracy segment.
    LiveAgentEvaluation,
    /// A recorded trajectory controlled the run; its quality is not live-agent accuracy.
    DeterministicReplay,
    /// Explicitly non-comparable diagnostic effort.
    NonAccuracyDiagnostic,
}

/// Allowed redacted evidence categories; no locator or raw-byte category exists.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceKind {
    /// Selected verifier-result claim.
    VerifierResult,
    /// Frozen model artifact claim.
    FrozenArtifact,
    /// Execution audit claim.
    Audit,
    /// Redacted terminal claim.
    Terminal,
}

/// Health of a redacted evidence claim, not an unverified file-existence check.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceHealth {
    /// Claimed evidence passed the owning validation.
    Healthy,
    /// Required evidence was absent.
    Missing,
    /// Evidence could not be read.
    Unreadable,
    /// Evidence was not the expected regular type.
    WrongType,
    /// Evidence exceeded its declared bound.
    Oversize,
    /// Evidence digest differed.
    DigestMismatch,
    /// Evidence failed strict decode.
    DecodeFailed,
    /// The producer did not finish publishing it.
    Incomplete,
    /// Evidence is not applicable to this trial.
    NotApplicable,
}

/// A bounded digest-only claim; never a pointer, path, URL, or raw diagnostic.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct RedactedEvidenceClaimV1 {
    kind: EvidenceKind,
    health: EvidenceHealth,
    required_for_quality: bool,
    producer: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    digest: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawEvidenceClaimV1 {
    kind: EvidenceKind,
    health: EvidenceHealth,
    required_for_quality: bool,
    producer: String,
    #[serde(default, deserialize_with = "present_field")]
    digest: Option<String>,
}

impl RedactedEvidenceClaimV1 {
    /// Build a redacted claim from an opaque SHA-256 producer identity and optional evidence digest.
    pub fn new(
        kind: EvidenceKind,
        health: EvidenceHealth,
        required_for_quality: bool,
        producer: impl Into<String>,
        digest: Option<String>,
    ) -> Result<Self, &'static str> {
        let producer = producer.into();
        if !is_sha256(&producer) {
            return Err("evidence producer must be an opaque SHA-256 identity");
        }
        if digest.as_deref().is_some_and(|value| !is_sha256(value)) {
            return Err("evidence digest must be lowercase SHA-256 hex");
        }
        if health == EvidenceHealth::Healthy && digest.is_none() {
            return Err("healthy evidence requires a digest");
        }
        Ok(Self {
            kind,
            health,
            required_for_quality,
            producer,
            digest,
        })
    }

    /// The closed category the producer validated.
    pub const fn kind(&self) -> EvidenceKind {
        self.kind
    }
    /// The producer's reported evidence health.
    pub const fn health(&self) -> EvidenceHealth {
        self.health
    }
    /// Whether this evidence is required for an accuracy claim.
    pub const fn required_for_quality(&self) -> bool {
        self.required_for_quality
    }
    /// Opaque digest of the evidence-producing identity.
    pub fn producer(&self) -> &str {
        &self.producer
    }
    /// Opaque evidence digest when available.
    pub fn digest(&self) -> Option<&str> {
        self.digest.as_deref()
    }
}

impl<'de> Deserialize<'de> for RedactedEvidenceClaimV1 {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = RawEvidenceClaimV1::deserialize(deserializer)?;
        Self::new(
            raw.kind,
            raw.health,
            raw.required_for_quality,
            raw.producer,
            raw.digest,
        )
        .map_err(de::Error::custom)
    }
}

/// Validated public inputs; the protected classifier supplies these after evidence checks.
#[derive(Clone, Debug)]
pub struct ClassifiedTrialInputV1 {
    /// Opaque public task identity, never a task path.
    pub task_id: String,
    /// SHA-256 of the bound task identity.
    pub task_digest: String,
    /// One-based independent repetition index.
    pub repetition_index: u32,
    /// One-based trial ordinal within a repetition.
    pub trial_index: u32,
    /// Earlier trial ordinal when this is a bounded infrastructure retry.
    pub retry_of: Option<u32>,
    /// Declared accuracy or non-accuracy result mode.
    pub result_mode: ResultMode,
    /// Authority of a selected score.
    pub authority: Authority,
    /// Execution terminal state.
    pub execution: ExecutionState,
    /// Evidence integrity class.
    pub integrity: IntegrityClass,
    /// Quality claim without protected lineage.
    pub quality_kind: QualityKind,
    /// Finite selected score, present exactly for scored quality kinds.
    pub selected_score: Option<FiniteScore>,
    /// Content-free cause required on invalid or interrupted trials.
    pub cause: Option<CauseCode>,
    /// Allowlisted evidence digests and status only.
    pub evidence_claims: Vec<RedactedEvidenceClaimV1>,
}

/// Public report projection of one trial; never a protected terminal or score seal.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct ClassifiedTrialRowV1 {
    task_id: String,
    task_digest: String,
    repetition_index: u32,
    trial_index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    retry_of: Option<u32>,
    result_mode: ResultMode,
    authority: Authority,
    execution: ExecutionState,
    integrity: IntegrityClass,
    quality_kind: QualityKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    selected_score: Option<FiniteScore>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cause: Option<CauseCode>,
    evidence_claims: Vec<RedactedEvidenceClaimV1>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTrialRowV1 {
    task_id: String,
    task_digest: String,
    repetition_index: u32,
    trial_index: u32,
    #[serde(default, deserialize_with = "present_field")]
    retry_of: Option<u32>,
    result_mode: ResultMode,
    authority: Authority,
    execution: ExecutionState,
    integrity: IntegrityClass,
    quality_kind: QualityKind,
    #[serde(default, deserialize_with = "present_field")]
    selected_score: Option<FiniteScore>,
    #[serde(default)]
    cause: Option<CauseCode>,
    #[serde(deserialize_with = "deserialize_evidence_claims")]
    evidence_claims: Vec<RedactedEvidenceClaimV1>,
}

pub(crate) struct TerminalAxes {
    pub result_mode: ResultMode,
    pub authority: Authority,
    pub execution: ExecutionState,
    pub integrity: IntegrityClass,
    pub quality_kind: QualityKind,
    pub selected_score: Option<FiniteScore>,
    pub cause: Option<CauseCode>,
}

/// Validate only public terminal axes; evidence provenance remains the row producer's job.
pub(crate) fn validate_terminal_axes(axes: TerminalAxes) -> Result<(), &'static str> {
    if axes.integrity != IntegrityClass::Valid
        && (axes.quality_kind != QualityKind::NotApplicable || axes.selected_score.is_some())
    {
        return Err("invalid evidence cannot carry quality or a selected score");
    }
    match axes.quality_kind {
        QualityKind::VerifiedScore if axes.authority != Authority::AiperfVerified => {
            return Err("native score requires native authority");
        }
        QualityKind::ForeignReported if axes.authority != Authority::HarborReported => {
            return Err("foreign score requires foreign authority");
        }
        QualityKind::ValidUnscored if axes.authority == Authority::Unverified => {
            return Err("unverified replay cannot be model-attributable unscored");
        }
        _ => {}
    }
    let is_scored = matches!(
        axes.quality_kind,
        QualityKind::VerifiedScore | QualityKind::ForeignReported
    );
    if axes.result_mode == ResultMode::DeterministicReplay
        && axes.authority != Authority::Unverified
    {
        return Err("deterministic replay cannot claim verifier authority");
    }
    if axes.result_mode != ResultMode::LiveAgentEvaluation
        && axes.quality_kind != QualityKind::NotApplicable
    {
        return Err("non-accuracy mode cannot carry live-agent quality");
    }
    if axes.result_mode == ResultMode::LiveAgentEvaluation
        && axes.integrity == IntegrityClass::Valid
        && axes.execution != ExecutionState::Cancelled
        && axes.quality_kind == QualityKind::NotApplicable
    {
        return Err("valid live-agent outcome requires a score or valid_unscored");
    }
    if is_scored != axes.selected_score.is_some() {
        return Err("selected score must occur exactly with a scored quality kind");
    }
    if axes.execution == ExecutionState::Cancelled
        && axes.quality_kind != QualityKind::NotApplicable
    {
        return Err("cancelled execution cannot carry model-attributable quality");
    }
    if is_scored
        && !matches!(
            axes.execution,
            ExecutionState::Completed | ExecutionState::Truncated
        )
    {
        return Err("failed or cancelled execution cannot carry a selected score");
    }
    if (axes.integrity != IntegrityClass::Valid
        || matches!(
            axes.execution,
            ExecutionState::Failed | ExecutionState::Truncated | ExecutionState::Cancelled
        ))
        && axes.cause.is_none()
    {
        return Err("invalid, failed, truncated or cancelled trials require a cause");
    }
    if let Some(cause) = axes.cause {
        let is_failed_or_invalid_terminal = axes.execution == ExecutionState::Failed
            || (matches!(
                axes.execution,
                ExecutionState::Cancelled | ExecutionState::Truncated
            ) && axes.integrity != IntegrityClass::Valid);
        let compatible = match cause {
            CauseCode::TurnLimit | CauseCode::TranscriptLimit => {
                axes.execution == ExecutionState::Truncated
                    && axes.integrity == IntegrityClass::Valid
                    && matches!(
                        axes.quality_kind,
                        QualityKind::VerifiedScore
                            | QualityKind::ForeignReported
                            | QualityKind::ValidUnscored
                    )
            }
            CauseCode::AgentDeadline => {
                axes.authority != Authority::HarborReported
                    && axes.execution == ExecutionState::Truncated
                    && axes.integrity == IntegrityClass::Valid
                    && matches!(
                        axes.quality_kind,
                        QualityKind::VerifiedScore | QualityKind::ValidUnscored
                    )
            }
            CauseCode::InvalidModelAction => {
                axes.execution == ExecutionState::Failed
                    && axes.integrity == IntegrityClass::Valid
                    && axes.quality_kind == QualityKind::ValidUnscored
            }
            CauseCode::CommandTimeout => false,
            CauseCode::ProviderFailure => {
                is_failed_or_invalid_terminal
                    && axes.integrity == IntegrityClass::InvalidMeasurement
                    && axes.quality_kind == QualityKind::NotApplicable
            }
            CauseCode::PolicyMismatch => {
                is_failed_or_invalid_terminal
                    && matches!(
                        axes.integrity,
                        IntegrityClass::InvalidSource | IntegrityClass::InvalidProtocol
                    )
                    && axes.quality_kind == QualityKind::NotApplicable
            }
            CauseCode::EnvironmentBuildFailed => {
                axes.execution == ExecutionState::Failed
                    && axes.integrity == IntegrityClass::InvalidEnvironment
                    && axes.quality_kind == QualityKind::NotApplicable
            }
            CauseCode::ContainerLost | CauseCode::FreezeFailed => {
                is_failed_or_invalid_terminal
                    && axes.integrity == IntegrityClass::InvalidEnvironment
                    && axes.quality_kind == QualityKind::NotApplicable
            }
            CauseCode::VerifierFailed => {
                is_failed_or_invalid_terminal
                    && axes.integrity == IntegrityClass::InvalidVerifier
                    && axes.quality_kind == QualityKind::NotApplicable
            }
            CauseCode::ReportingFailed => {
                (axes.integrity == IntegrityClass::Valid
                    && matches!(
                        axes.execution,
                        ExecutionState::Completed | ExecutionState::Truncated
                    ))
                    || (is_failed_or_invalid_terminal
                        && axes.integrity == IntegrityClass::InvalidMeasurement
                        && axes.quality_kind == QualityKind::NotApplicable)
            }
            CauseCode::HarborException(class) => {
                axes.authority == Authority::HarborReported
                    && match class {
                        HarborExceptionClass::AgentTimeoutError => {
                            axes.execution == ExecutionState::Truncated
                                && axes.integrity == IntegrityClass::Valid
                                && matches!(
                                    axes.quality_kind,
                                    QualityKind::ForeignReported | QualityKind::ValidUnscored
                                )
                        }
                        HarborExceptionClass::VerifierTimeoutError
                        | HarborExceptionClass::RewardFileNotFoundError => {
                            is_failed_or_invalid_terminal
                                && axes.integrity == IntegrityClass::InvalidVerifier
                                && axes.quality_kind == QualityKind::NotApplicable
                        }
                        HarborExceptionClass::InternalServerError => {
                            is_failed_or_invalid_terminal
                                && axes.integrity == IntegrityClass::InvalidMeasurement
                                && axes.quality_kind == QualityKind::NotApplicable
                        }
                    }
            }
            CauseCode::CancelledByOperator => {
                axes.execution == ExecutionState::Cancelled
                    && axes.integrity == IntegrityClass::Valid
                    && axes.quality_kind == QualityKind::NotApplicable
            }
            CauseCode::UnclassifiedFailure => {
                ((is_failed_or_invalid_terminal && axes.integrity != IntegrityClass::Valid)
                    || (axes.result_mode != ResultMode::LiveAgentEvaluation
                        && axes.integrity == IntegrityClass::Valid
                        && matches!(
                            axes.execution,
                            ExecutionState::Failed | ExecutionState::Truncated
                        )))
                    && axes.quality_kind == QualityKind::NotApplicable
            }
        };
        if !compatible {
            return Err("cause contradicts the trial terminal");
        }
    }
    Ok(())
}

pub(crate) fn validate_evidence_claims(
    integrity: IntegrityClass,
    quality_kind: QualityKind,
    claims: &[RedactedEvidenceClaimV1],
) -> Result<(), &'static str> {
    if claims.len() > MAX_EVIDENCE_CLAIMS_PER_TRIAL {
        return Err("too many redacted evidence claims");
    }
    let is_scored = matches!(
        quality_kind,
        QualityKind::VerifiedScore | QualityKind::ForeignReported
    );
    if integrity == IntegrityClass::Valid
        && claims.iter().any(|claim| {
            claim.health != EvidenceHealth::Healthy
                && (claim.required_for_quality || claim.kind == EvidenceKind::VerifierResult)
        })
    {
        return Err("valid quality cannot cite unhealthy required or verifier evidence");
    }
    if is_scored
        && !claims.iter().any(|claim| {
            claim.kind == EvidenceKind::VerifierResult
                && claim.required_for_quality
                && claim.health == EvidenceHealth::Healthy
        })
    {
        return Err("selected score requires healthy bound verifier evidence");
    }
    if quality_kind == QualityKind::ValidUnscored
        && claims
            .iter()
            .any(|claim| claim.kind == EvidenceKind::VerifierResult)
    {
        return Err("valid_unscored cannot cite a selected verifier result");
    }
    Ok(())
}

impl ClassifiedTrialRowV1 {
    /// Validate the report-facing projection; only the protected classifier can
    /// establish the provenance of a native or foreign score before calling this.
    pub fn new(input: ClassifiedTrialInputV1) -> Result<Self, &'static str> {
        if !is_shareable_token(&input.task_id) || !is_sha256(&input.task_digest) {
            return Err("task identity must be a bounded token with SHA-256 digest");
        }
        if input.repetition_index == 0 || input.trial_index == 0 {
            return Err("repetition and trial ordinals must be one-based");
        }
        if input
            .retry_of
            .is_some_and(|previous| previous == 0 || previous >= input.trial_index)
        {
            return Err("retry_of must name an earlier trial");
        }
        validate_evidence_claims(input.integrity, input.quality_kind, &input.evidence_claims)?;
        validate_terminal_axes(TerminalAxes {
            result_mode: input.result_mode,
            authority: input.authority,
            execution: input.execution,
            integrity: input.integrity,
            quality_kind: input.quality_kind,
            selected_score: input.selected_score,
            cause: input.cause,
        })?;
        Ok(Self {
            task_id: input.task_id,
            task_digest: input.task_digest,
            repetition_index: input.repetition_index,
            trial_index: input.trial_index,
            retry_of: input.retry_of,
            result_mode: input.result_mode,
            authority: input.authority,
            execution: input.execution,
            integrity: input.integrity,
            quality_kind: input.quality_kind,
            selected_score: input.selected_score,
            cause: input.cause,
            evidence_claims: input.evidence_claims,
        })
    }

    /// Public task identity within a resolved suite.
    pub fn task_id(&self) -> &str {
        &self.task_id
    }
    /// One-based repetition index.
    pub const fn repetition_index(&self) -> u32 {
        self.repetition_index
    }
    /// One-based trial ordinal.
    pub const fn trial_index(&self) -> u32 {
        self.trial_index
    }
    /// Retry lineage within this repetition.
    pub const fn retry_of(&self) -> Option<u32> {
        self.retry_of
    }
    /// Declared result mode for segment eligibility.
    pub const fn result_mode(&self) -> ResultMode {
        self.result_mode
    }
    /// SHA-256 of the selected public task identity.
    pub fn task_digest(&self) -> &str {
        &self.task_digest
    }
    /// Authority of this row.
    pub const fn authority(&self) -> Authority {
        self.authority
    }
    /// Execution terminal state.
    pub const fn execution(&self) -> ExecutionState {
        self.execution
    }
    /// Integrity classification.
    pub const fn integrity(&self) -> IntegrityClass {
        self.integrity
    }
    /// Quality kind.
    pub const fn quality_kind(&self) -> QualityKind {
        self.quality_kind
    }
    /// Selected finite score, if any.
    pub const fn selected_score(&self) -> Option<FiniteScore> {
        self.selected_score
    }
    /// Stable cause, if applicable.
    pub const fn cause(&self) -> Option<CauseCode> {
        self.cause
    }
    /// Shareable redacted evidence claims.
    pub fn evidence_claims(&self) -> &[RedactedEvidenceClaimV1] {
        &self.evidence_claims
    }
}

impl<'de> Deserialize<'de> for ClassifiedTrialRowV1 {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = RawTrialRowV1::deserialize(deserializer)?;
        Self::new(ClassifiedTrialInputV1 {
            task_id: raw.task_id,
            task_digest: raw.task_digest,
            repetition_index: raw.repetition_index,
            trial_index: raw.trial_index,
            retry_of: raw.retry_of,
            result_mode: raw.result_mode,
            authority: raw.authority,
            execution: raw.execution,
            integrity: raw.integrity,
            quality_kind: raw.quality_kind,
            selected_score: raw.selected_score,
            cause: raw.cause,
            evidence_claims: raw.evidence_claims,
        })
        .map_err(de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::report::vocabulary::{
        DenominatorPolicy, HarborExceptionClass, PassPredicate, ScoreMetric,
    };
    use serde_json::json;

    fn row() -> ClassifiedTrialRowV1 {
        ClassifiedTrialRowV1::new(ClassifiedTrialInputV1 {
            task_id: "task-1".to_owned(),
            task_digest: "a".repeat(64),
            repetition_index: 1,
            trial_index: 2,
            retry_of: Some(1),
            result_mode: ResultMode::LiveAgentEvaluation,
            authority: Authority::AiperfVerified,
            execution: ExecutionState::Truncated,
            integrity: IntegrityClass::Valid,
            quality_kind: QualityKind::VerifiedScore,
            selected_score: Some(FiniteScore::try_from(0.0).unwrap()),
            cause: Some(CauseCode::TurnLimit),
            evidence_claims: vec![
                RedactedEvidenceClaimV1::new(
                    EvidenceKind::VerifierResult,
                    EvidenceHealth::Healthy,
                    true,
                    "c".repeat(64),
                    Some("b".repeat(64)),
                )
                .unwrap(),
            ],
        })
        .unwrap()
    }

    #[test]
    fn strict_scored_truncated_retry_roundtrip() {
        let row = row();
        let encoded = serde_json::to_value(&row).unwrap();
        assert_eq!(encoded["selected_score"], 0.0);
        assert_eq!(row.task_digest(), "a".repeat(64));
        assert!(row.evidence_claims()[0].required_for_quality());
        assert_eq!(
            serde_json::from_value::<ClassifiedTrialRowV1>(encoded.clone()).unwrap(),
            row
        );
        for key in ["protected_path", "locator", "raw_diagnostic", "secret"] {
            let mut bad = encoded.clone();
            bad[key] = json!("/private/trial");
            assert!(
                serde_json::from_value::<ClassifiedTrialRowV1>(bad).is_err(),
                "{key}"
            );
        }
        let mut bad = encoded;
        bad["evidence_claims"][0]["url"] = json!("https://private.invalid/secret");
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(bad).is_err());
    }

    #[test]
    fn invalid_score_or_lineage_is_refused() {
        let mut encoded = serde_json::to_value(row()).unwrap();
        encoded["integrity"] = json!("invalid_verifier");
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(encoded).is_err());
        let mut encoded = serde_json::to_value(row()).unwrap();
        encoded["authority"] = json!("harbor_reported");
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(encoded).is_err());
        let encoded = serde_json::to_string(&row()).unwrap();
        let oversized = encoded.replace("\"selected_score\":0.0", "\"selected_score\":1e309");
        assert_ne!(oversized, encoded);
        assert!(serde_json::from_str::<ClassifiedTrialRowV1>(&oversized).is_err());
        let mut encoded = serde_json::to_value(row()).unwrap();
        encoded["retry_of"] = json!(2);
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(encoded).is_err());
        let mut dot_task = serde_json::to_value(row()).unwrap();
        dot_task["task_id"] = json!(".");
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(dot_task).is_err());
        let mut cancelled = serde_json::to_value(row()).unwrap();
        cancelled["execution"] = json!("cancelled");
        cancelled["quality_kind"] = json!("valid_unscored");
        cancelled.as_object_mut().unwrap().remove("selected_score");
        cancelled["cause"] = json!("cancelled_by_operator");
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(cancelled).is_err());

        let mut missing_score = serde_json::to_value(row()).unwrap();
        missing_score["execution"] = json!("completed");
        missing_score["quality_kind"] = json!("not_applicable");
        missing_score
            .as_object_mut()
            .unwrap()
            .remove("selected_score");
        missing_score.as_object_mut().unwrap().remove("cause");
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(missing_score.clone()).is_err());
        missing_score["result_mode"] = json!("non_accuracy_diagnostic");
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(missing_score).is_ok());

        let mut absent_evidence = serde_json::to_value(row()).unwrap();
        absent_evidence["evidence_claims"] = json!([]);
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(absent_evidence).is_err());
        let mut unhealthy = serde_json::to_value(row()).unwrap();
        unhealthy["evidence_claims"][0]["health"] = json!("digest_mismatch");
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(unhealthy).is_err());
        let mut unhealthy_unscored = serde_json::to_value(row()).unwrap();
        unhealthy_unscored["quality_kind"] = json!("valid_unscored");
        unhealthy_unscored
            .as_object_mut()
            .unwrap()
            .remove("selected_score");
        unhealthy_unscored["evidence_claims"][0]["health"] = json!("missing");
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(unhealthy_unscored).is_err());
        let mut optional = serde_json::to_value(row()).unwrap();
        optional["evidence_claims"]
            .as_array_mut()
            .unwrap()
            .push(json!({
                "kind":"audit", "health":"not_applicable", "required_for_quality":false,
                "producer":"d".repeat(64)
            }));
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(optional.clone()).is_ok());
        optional["evidence_claims"][1]["required_for_quality"] = json!(true);
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(optional).is_err());
        let mut null_retry = serde_json::to_value(row()).unwrap();
        null_retry["retry_of"] = serde_json::Value::Null;
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(null_retry).is_err());
        let mut null_score = serde_json::to_value(row()).unwrap();
        null_score["quality_kind"] = json!("valid_unscored");
        null_score["evidence_claims"] = json!([]);
        null_score["selected_score"] = serde_json::Value::Null;
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(null_score).is_err());
        let mut null_digest = serde_json::to_value(row()).unwrap();
        null_digest["evidence_claims"][0]["digest"] = serde_json::Value::Null;
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(null_digest).is_err());
        for unsafe_producer in ["internal.example.com", "sk_live_sensitiveValue"] {
            let mut unsafe_claim = serde_json::to_value(row()).unwrap();
            unsafe_claim["evidence_claims"][0]["producer"] = json!(unsafe_producer);
            assert!(serde_json::from_value::<ClassifiedTrialRowV1>(unsafe_claim).is_err());
        }
    }

    #[test]
    fn cause_must_match_the_terminal_axes() {
        let scored = serde_json::to_value(row()).unwrap();
        for cause in [
            "container_lost",
            "verifier_failed",
            "unclassified_failure",
            "provider_failure",
            "command_timeout",
            "cancelled_by_operator",
        ] {
            let mut contradictory = scored.clone();
            contradictory["execution"] = json!("completed");
            contradictory["cause"] = json!(cause);
            assert!(
                serde_json::from_value::<ClassifiedTrialRowV1>(contradictory).is_err(),
                "{cause}"
            );
        }
        let mut lost = scored.clone();
        lost["execution"] = json!("failed");
        lost["integrity"] = json!("invalid_environment");
        lost["quality_kind"] = json!("not_applicable");
        lost.as_object_mut().unwrap().remove("selected_score");
        lost["cause"] = json!("container_lost");
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(lost.clone()).is_ok());
        lost["cause"] = json!("freeze_failed");
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(lost.clone()).is_ok());
        lost["cause"] = json!("container_lost");
        lost["execution"] = json!("cancelled");
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(lost.clone()).is_ok());
        lost["integrity"] = json!("invalid_source");
        lost["cause"] = json!("policy_mismatch");
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(lost.clone()).is_ok());
        lost["cause"] = json!("unclassified_failure");
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(lost).is_ok());
        let mut reporting = scored;
        reporting["execution"] = json!("completed");
        reporting["cause"] = json!("reporting_failed");
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(reporting).is_ok());
    }

    #[test]
    fn truncated_execution_with_invalid_evidence_remains_truncated() {
        let mut truncated = serde_json::to_value(row()).unwrap();
        truncated["integrity"] = json!("invalid_environment");
        truncated["quality_kind"] = json!("not_applicable");
        truncated.as_object_mut().unwrap().remove("selected_score");
        truncated["cause"] = json!("container_lost");
        let lost: ClassifiedTrialRowV1 = serde_json::from_value(truncated.clone()).unwrap();
        assert_eq!(lost.execution(), ExecutionState::Truncated);
        assert_eq!(lost.integrity(), IntegrityClass::InvalidEnvironment);
        assert_eq!(lost.selected_score(), None);

        truncated["cause"] = json!("environment_build_failed");
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(truncated.clone()).is_err());
        truncated["execution"] = json!("failed");
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(truncated.clone()).is_ok());
        truncated["execution"] = json!("truncated");

        truncated["integrity"] = json!("invalid_verifier");
        truncated["cause"] = json!("verifier_failed");
        let failed: ClassifiedTrialRowV1 = serde_json::from_value(truncated.clone()).unwrap();
        assert_eq!(failed.execution(), ExecutionState::Truncated);
        assert_eq!(failed.cause(), Some(CauseCode::VerifierFailed));
        truncated["cause"] = json!("unclassified_failure");
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(truncated).is_ok());
    }

    #[test]
    fn foreign_exception_class_cannot_mint_a_score() {
        let mut foreign = serde_json::to_value(row()).unwrap();
        foreign["authority"] = json!("harbor_reported");
        foreign["quality_kind"] = json!("foreign_reported");
        foreign["cause"] = json!("harbor_exception:agent_timeout_error");
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(foreign.clone()).is_ok());

        foreign["cause"] = json!("harbor_exception:reward_file_not_found_error");
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(foreign.clone()).is_err());
        foreign["execution"] = json!("failed");
        foreign["integrity"] = json!("invalid_verifier");
        foreign["quality_kind"] = json!("not_applicable");
        foreign.as_object_mut().unwrap().remove("selected_score");
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(foreign.clone()).is_ok());
        foreign["integrity"] = json!("invalid_measurement");
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(foreign).is_err());
    }

    #[test]
    fn non_accuracy_terminal_retains_valid_integrity_and_cause() {
        let mut replay = serde_json::to_value(row()).unwrap();
        replay["result_mode"] = json!("deterministic_replay");
        replay["authority"] = json!("unverified");
        replay["quality_kind"] = json!("not_applicable");
        replay["evidence_claims"] = json!([]);
        replay.as_object_mut().unwrap().remove("selected_score");
        replay["cause"] = json!("unclassified_failure");
        for mode in ["deterministic_replay", "non_accuracy_diagnostic"] {
            replay["result_mode"] = json!(mode);
            for execution in ["failed", "truncated"] {
                replay["execution"] = json!(execution);
                assert!(serde_json::from_value::<ClassifiedTrialRowV1>(replay.clone()).is_ok());
            }
        }
        replay["result_mode"] = json!("live_agent_evaluation");
        assert!(serde_json::from_value::<ClassifiedTrialRowV1>(replay).is_err());
    }

    #[test]
    fn selected_metric_public_admission_preserves_safe_keys() {
        for key in ["reward", "pass rate", "verifier/reward"] {
            let metric: ScoreMetric = serde_json::from_value(json!(key)).unwrap();
            assert_eq!(metric.as_str(), key);
            assert_eq!(serde_json::to_value(metric).unwrap(), json!(key));
        }
        for unsafe_key in [
            "  ",
            "https://private.example/?token=secret",
            "/protected/reward",
            "../private/secret",
            "foo/../private",
            "~/.ssh/id_rsa",
            "metric /home/private/reward",
            "metric (file:relative-secret)",
            "metric [mailto:secret@example.com]",
            "metric !file:relative-secret",
            "metric +mailto:secret@example.com",
            "metric !/home/private/reward",
            "metric @/home/private/reward",
            "metric @file:relative-secret",
            "metric\u{a0}/home/private/reward",
            "reward sk_live_sensitive",
            "xsk_example",
            "xghp_example",
            "xgho_example",
            "xBearer secret",
            "reward_ghp_example",
            "C:/protected/reward",
            "file:/protected/reward",
            "file:protected/reward",
            "mailto:private@example.com",
            "data:text/plain,secret",
            " name\u{202e}reward",
            "reward\u{061c}",
            "reward\u{206a}",
            "reward\u{206f}",
            "name\u{0000}bad",
        ] {
            assert!(
                serde_json::from_value::<ScoreMetric>(json!(unsafe_key)).is_err(),
                "{unsafe_key:?}"
            );
        }
        assert!(ScoreMetric::new("x".repeat(257)).is_err());
    }

    #[test]
    fn vocabulary_is_closed_and_finite() {
        for value in [0.0, 1.0, -2.5] {
            let score = FiniteScore::try_from(value).unwrap();
            assert_eq!(
                serde_json::from_str::<FiniteScore>(&serde_json::to_string(&score).unwrap())
                    .unwrap(),
                score
            );
        }
        assert!(FiniteScore::try_from(f64::NAN).is_err());
        assert!(FiniteScore::try_from(f64::INFINITY).is_err());
        assert!(serde_json::from_str::<FiniteScore>("1e309").is_err());
        let cause = CauseCode::HarborException(HarborExceptionClass::AgentTimeoutError);
        assert_eq!(
            serde_json::from_str::<CauseCode>(&serde_json::to_string(&cause).unwrap()).unwrap(),
            cause
        );
        assert!(serde_json::from_str::<CauseCode>("\"harbor_exception:unknown\"").is_err());
        assert!(serde_json::from_str::<CauseCode>("\"raw_exception\"").is_err());
        assert_eq!(
            serde_json::from_value::<DenominatorPolicy>(json!("model_attributable_v1")).unwrap(),
            DenominatorPolicy::ModelAttributableV1
        );
        assert_eq!(
            PassPredicate::equals_one().passes(FiniteScore::try_from(1.0).unwrap()),
            Some(true)
        );
        assert_eq!(
            PassPredicate::None.passes(FiniteScore::try_from(0.0).unwrap()),
            None
        );
        assert!(
            serde_json::from_value::<PassPredicate>(json!({"kind":"equals","value":0.9})).is_err()
        );
        assert!(
            serde_json::from_str::<PassPredicate>("{\"kind\":\"at_least\",\"threshold\":1e309}")
                .is_err()
        );
        assert!(
            serde_json::from_value::<PassPredicate>(json!({"kind":"none","unknown":1})).is_err()
        );
        assert!(
            serde_json::from_value::<PassPredicate>(json!({"kind":"none","value":null})).is_err()
        );
        assert!(
            serde_json::from_value::<PassPredicate>(
                json!({"kind":"at_least","threshold":0.5,"value":null})
            )
            .is_err()
        );
        let predicate = PassPredicate::AtLeast {
            threshold: FiniteScore::try_from(0.75).unwrap(),
        };
        assert_eq!(
            serde_json::from_value::<PassPredicate>(serde_json::to_value(predicate).unwrap())
                .unwrap(),
            predicate
        );
    }

    #[test]
    fn infrastructure_causes_exclude_present_scores() {
        for cause in [CauseCode::ContainerLost, CauseCode::FreezeFailed] {
            let mut invalid = serde_json::to_value(row()).unwrap();
            invalid["cause"] = serde_json::to_value(cause).unwrap();
            assert!(serde_json::from_value::<ClassifiedTrialRowV1>(invalid.clone()).is_err());
            invalid["execution"] = json!("failed");
            invalid["integrity"] = json!("invalid_environment");
            invalid["quality_kind"] = json!("not_applicable");
            assert!(serde_json::from_value::<ClassifiedTrialRowV1>(invalid.clone()).is_err());
            invalid.as_object_mut().unwrap().remove("selected_score");
            let excluded: ClassifiedTrialRowV1 = serde_json::from_value(invalid).unwrap();
            assert_eq!(excluded.cause(), Some(cause));
            assert_eq!(excluded.selected_score(), None);
        }
    }

    #[test]
    fn excluded_and_foreign_rows_remain_distinct() {
        let base = serde_json::to_value(row()).unwrap();
        let mut invalid = base.clone();
        invalid["integrity"] = json!("invalid_environment");
        invalid["execution"] = json!("failed");
        invalid["quality_kind"] = json!("not_applicable");
        invalid.as_object_mut().unwrap().remove("selected_score");
        invalid["cause"] = json!("container_lost");
        let excluded: ClassifiedTrialRowV1 = serde_json::from_value(invalid.clone()).unwrap();
        assert_eq!(excluded.selected_score(), None);
        assert_eq!(excluded.cause(), Some(CauseCode::ContainerLost));
        assert_eq!(serde_json::to_value(excluded).unwrap(), invalid);

        let mut unscored = base.clone();
        unscored["quality_kind"] = json!("valid_unscored");
        unscored.as_object_mut().unwrap().remove("selected_score");
        unscored["evidence_claims"] = json!([]);
        let unscored: ClassifiedTrialRowV1 = serde_json::from_value(unscored).unwrap();
        assert_eq!(unscored.authority(), Authority::AiperfVerified);
        assert_eq!(unscored.selected_score(), None);

        let mut foreign = base;
        foreign["authority"] = json!("harbor_reported");
        foreign["quality_kind"] = json!("foreign_reported");
        foreign["selected_score"] = json!(1.0);
        let foreign: ClassifiedTrialRowV1 = serde_json::from_value(foreign).unwrap();
        assert_eq!(foreign.selected_score().unwrap().get(), 1.0);
        assert_eq!(foreign.authority(), Authority::HarborReported);
    }
}
