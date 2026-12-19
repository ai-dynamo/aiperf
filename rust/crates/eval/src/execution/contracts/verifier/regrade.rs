// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Immutable verifier results and append-only score regrades.

use std::fmt::{self, Display, Formatter};

use serde::{Deserialize, Serialize};

use crate::execution::contracts::evidence::{
    SharedVerifierExecutionReceiptError, SharedVerifierExecutionReceiptV1,
};
use crate::model::core::{ScoreError, ScoreVersion, TrialId};
use aiperf_core::digest::artifact_digest::ArtifactDigest;

use crate::model::wire::verifier::RewardDocument;

/// Immutable output of a verifier over one preserved evaluation trial.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct VerifierResult {
    /// Trial evaluated by this verifier.
    pub trial_id: TrialId,
    /// Immutable verifier implementation identity.
    pub verifier: ArtifactDigest,
    /// Evidence provided to the verifier.
    pub evidence: Vec<ArtifactDigest>,
    /// Finite named reward metrics emitted by the verifier.
    pub reward: RewardDocument,
    /// Immutable verifier rationale artifact.
    pub rationale: ArtifactDigest,
    #[serde(skip_serializing_if = "Option::is_none")]
    shared_execution_receipt: Option<SharedVerifierExecutionReceiptV1>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawVerifierResult {
    trial_id: TrialId,
    verifier: ArtifactDigest,
    evidence: Vec<ArtifactDigest>,
    reward: RewardDocument,
    rationale: ArtifactDigest,
}

impl<'de> Deserialize<'de> for VerifierResult {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = RawVerifierResult::deserialize(deserializer)?;
        Self::new(
            raw.trial_id,
            raw.verifier,
            raw.evidence,
            raw.reward,
            raw.rationale,
        )
        .map_err(serde::de::Error::custom)
    }
}

impl VerifierResult {
    /// Creates a scoreable verifier result over preserved evidence.
    pub fn new(
        trial_id: TrialId,
        verifier: ArtifactDigest,
        evidence: Vec<ArtifactDigest>,
        reward: RewardDocument,
        rationale: ArtifactDigest,
    ) -> Result<Self, RegradeError> {
        if evidence.is_empty() {
            return Err(RegradeError::EmptyEvidence);
        }
        Ok(Self {
            trial_id,
            verifier,
            evidence,
            reward,
            rationale,
            shared_execution_receipt: None,
        })
    }

    /// Creates a result whose trial, verifier and declared evidence come from a
    /// completed Shared execution receipt. The receipt is revalidated against
    /// this result, and its identity digest joins the scored evidence.
    pub fn from_shared_execution(
        receipt: SharedVerifierExecutionReceiptV1,
        reward: RewardDocument,
        rationale: ArtifactDigest,
    ) -> Result<Self, RegradeError> {
        let result = Self {
            trial_id: receipt.trial_id().clone(),
            verifier: receipt.verifier().clone(),
            evidence: receipt.declared_evidence(),
            reward,
            rationale,
            shared_execution_receipt: Some(receipt),
        };
        result.score_evidence()?;
        Ok(result)
    }

    /// Borrows factual Shared execution provenance, when produced locally.
    pub fn shared_execution_receipt(&self) -> Option<&SharedVerifierExecutionReceiptV1> {
        self.shared_execution_receipt.as_ref()
    }

    /// Validates current inputs and adds completed execution evidence without relabeling artifacts.
    pub fn score_evidence(&self) -> Result<Vec<ArtifactDigest>, RegradeError> {
        let mut evidence = self.evidence.clone();
        if let Some(receipt) = self.shared_execution_receipt() {
            receipt
                .validate_verifier_result(self)
                .map_err(RegradeError::InvalidSharedExecution)?;
            evidence.push(receipt.identity_digest().clone());
        }
        if evidence.is_empty() {
            return Err(RegradeError::EmptyEvidence);
        }
        Ok(evidence)
    }
}

/// A request to append one score revision from a pinned verifier result.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct RegradeRequest {
    /// The existing immutable score revision that this regrade follows.
    pub previous: ScoreVersion,
    /// Result from the newly selected verifier.
    pub result: VerifierResult,
    /// Exact verifier metric to preserve as the score value.
    pub metric: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRegradeRequest {
    previous: ScoreVersion,
    result: VerifierResult,
    metric: String,
}

impl<'de> Deserialize<'de> for RegradeRequest {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = RawRegradeRequest::deserialize(deserializer)?;
        Self::new(raw.previous, raw.result, raw.metric).map_err(serde::de::Error::custom)
    }
}

impl RegradeRequest {
    /// Creates a request that selects one explicit verifier metric.
    pub fn new(
        previous: ScoreVersion,
        result: VerifierResult,
        metric: impl Into<String>,
    ) -> Result<Self, RegradeError> {
        let metric = metric.into();
        if metric.trim().is_empty() {
            return Err(RegradeError::EmptyMetric);
        }
        Ok(Self {
            previous,
            result,
            metric,
        })
    }
}

/// Appends an immutable score revision without changing the prior score or evidence.
pub fn regrade(request: RegradeRequest) -> Result<ScoreVersion, RegradeError> {
    if request.previous.trial_id != request.result.trial_id {
        return Err(RegradeError::TrialIdMismatch);
    }
    let evidence = request.result.score_evidence()?;
    let value = request
        .result
        .reward
        .metrics
        .get(&request.metric)
        .copied()
        .ok_or_else(|| RegradeError::MetricNotFound(request.metric.clone()))?;
    let version = request
        .previous
        .version
        .checked_add(1)
        .ok_or(RegradeError::VersionOverflow)?;
    let predecessor = request.previous.identity_digest();
    ScoreVersion::new(
        request.previous.trial_id,
        version,
        request.result.verifier,
        evidence,
        request.metric,
        value,
        request.result.rationale,
        Some(predecessor),
    )
    .map_err(RegradeError::InvalidScore)
}

/// Invalid verifier-result lineage or score-regrade request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegradeError {
    /// Regrades cannot select a score from a different trial.
    TrialIdMismatch,
    /// Regrades must select a named metric.
    EmptyMetric,
    /// Verifier results must retain immutable evidence.
    EmptyEvidence,
    /// The selected verifier metric was absent.
    MetricNotFound(String),
    /// The prior score already uses the last possible revision number.
    VersionOverflow,
    /// The appended score violates its immutable contract.
    InvalidScore(ScoreError),
    /// Completed Shared provenance no longer matches the verifier result.
    InvalidSharedExecution(SharedVerifierExecutionReceiptError),
}

impl Display for RegradeError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::TrialIdMismatch => {
                formatter.write_str("regrade trial identity does not match prior score")
            }
            Self::EmptyMetric => formatter.write_str("regrade metric must not be empty"),
            Self::EmptyEvidence => formatter.write_str("verifier evidence must not be empty"),
            Self::MetricNotFound(metric) => {
                write!(formatter, "verifier metric is absent: {metric}")
            }
            Self::VersionOverflow => formatter.write_str("score revision cannot be appended"),
            Self::InvalidScore(error) => error.fmt(formatter),
            Self::InvalidSharedExecution(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for RegradeError {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn digest(label: &str) -> ArtifactDigest {
        ArtifactDigest::from_bytes(label.as_bytes())
    }

    fn trial_id(id: &str) -> TrialId {
        TrialId::new(id).unwrap()
    }

    fn reward(entries: &[(&str, f64)]) -> RewardDocument {
        RewardDocument::new(
            entries
                .iter()
                .map(|(name, value)| ((*name).to_owned(), *value))
                .collect::<BTreeMap<_, _>>(),
        )
        .unwrap()
    }

    fn result(trial_id: TrialId, entries: &[(&str, f64)]) -> VerifierResult {
        VerifierResult::new(
            trial_id,
            digest("verifier"),
            vec![digest("evidence-1")],
            reward(entries),
            digest("rationale"),
        )
        .unwrap()
    }

    fn score(trial_id: TrialId, version: u32, value: f64) -> ScoreVersion {
        ScoreVersion::new(
            trial_id,
            version,
            digest("evaluator"),
            vec![digest("evidence-1")],
            "reward",
            value,
            digest("rationale"),
            None,
        )
        .unwrap()
    }

    /// The request refuses an unnamed metric, and a verifier
    /// result without any evidence cannot exist (fail-closed at
    /// construction).
    #[test]
    fn construction_refuses_empty_metric_and_empty_evidence() {
        assert_eq!(
            RegradeRequest::new(
                score(trial_id("a"), 0, 1.0),
                result(trial_id("a"), &[("reward", 1.0)]),
                "   ",
            )
            .unwrap_err(),
            RegradeError::EmptyMetric
        );
        assert_eq!(
            VerifierResult::new(
                trial_id("a"),
                digest("verifier"),
                vec![],
                reward(&[("reward", 1.0)]),
                digest("rationale"),
            )
            .unwrap_err(),
            RegradeError::EmptyEvidence
        );
    }

    /// A regrade never selects a score from a different trial
    /// and never invents a metric the verifier did not emit.
    #[test]
    fn regrade_refuses_trial_id_mismatch_and_unknown_metric() {
        let previous = score(trial_id("a"), 0, 1.0);
        let foreign = result(trial_id("b"), &[("reward", 0.5)]);
        assert_eq!(
            regrade(RegradeRequest::new(previous.clone(), foreign, "reward").unwrap()),
            Err(RegradeError::TrialIdMismatch)
        );

        let own = result(trial_id("a"), &[("reward", 0.5)]);
        assert_eq!(
            regrade(RegradeRequest::new(previous, own, "accuracy").unwrap()),
            Err(RegradeError::MetricNotFound("accuracy".to_owned()))
        );
    }

    /// A successful regrade appends exactly one revision — the
    /// version increments, the predecessor chains the prior immutable
    /// identity, the value comes from the selected metric, and the prior
    /// score is untouched.
    #[test]
    fn regrade_appends_one_chained_revision() {
        let previous = score(trial_id("a"), 0, 1.0);
        let expected_predecessor = previous.identity_digest();
        let next = regrade(
            RegradeRequest::new(
                previous.clone(),
                result(trial_id("a"), &[("reward", 0.5)]),
                "reward",
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(next.version, 1);
        assert_eq!(next.value, 0.5);
        assert_eq!(next.predecessor, Some(expected_predecessor));
        assert_eq!(next.trial_id, trial_id("a"));
    }

    /// The revision counter cannot overflow — a regrade past the
    /// last possible version refuses instead of wrapping.
    #[test]
    fn regrade_refuses_version_overflow() {
        let previous = score(trial_id("a"), u32::MAX, 1.0);
        assert_eq!(
            regrade(
                RegradeRequest::new(
                    previous,
                    result(trial_id("a"), &[("reward", 0.5)]),
                    "reward"
                )
                .unwrap(),
            ),
            Err(RegradeError::VersionOverflow)
        );
    }

    /// The result's serde contract is strict — unknown fields are
    /// refused.
    #[test]
    fn serde_refuses_unknown_fields() {
        let error = serde_json::from_str::<VerifierResult>(
            r#"{"trial_id": "a", "verifier": "blake3:0000000000000000000000000000000000000000000000000000000000000000", "evidence": ["blake3:0000000000000000000000000000000000000000000000000000000000000000"], "reward": {"metrics": {"reward": 1.0}}, "rationale": "blake3:0000000000000000000000000000000000000000000000000000000000000000", "unexpected": true}"#,
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("unknown field"),
            "unexpected error: {error}"
        );
    }
}
