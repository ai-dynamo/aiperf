// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Closed outcome and report-policy vocabulary, independent of protected evidence.

use std::fmt;

use serde::{Deserialize, Deserializer, Serialize, Serializer, de};

/// Whether a trial completed, failed, exhausted a bound, or was cancelled.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionState {
    /// A declared terminal action completed.
    Completed,
    /// Execution failed before completion.
    Failed,
    /// A declared budget exhausted after execution began.
    Truncated,
    /// The execution owner cancelled the trial.
    Cancelled,
}

/// Whether evidence supports attribution to the selected model and verifier.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum IntegrityClass {
    /// Required source, environment, measurement, protocol, and verifier facts hold.
    Valid,
    /// Source or resolved-plan identity is invalid.
    InvalidSource,
    /// The environment failed before trustworthy attribution.
    InvalidEnvironment,
    /// Model/provider measurement is invalid.
    InvalidMeasurement,
    /// Action or adapter protocol evidence is invalid.
    InvalidProtocol,
    /// Selected verifier evidence is absent, malformed, or untrustworthy.
    InvalidVerifier,
}

/// Kind of quality claim; a finite score, when present, lives in the trial row.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum QualityKind {
    /// A sealed native verifier supplied the selected metric.
    VerifiedScore,
    /// Valid live-model progress has no trustworthy selected score.
    ValidUnscored,
    /// No live-agent accuracy claim applies.
    NotApplicable,
    /// A validated foreign verifier reported the selected metric.
    ForeignReported,
}

/// Segregated source of the quality claim; different authorities never pool scores.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Authority {
    /// Native AIPerf verifier evidence is sealed by the protected owner.
    AiperfVerified,
    /// A separately validated Harbor harness reported the reward.
    HarborReported,
    /// No live-agent verifier established score authority.
    Unverified,
}

impl Authority {
    /// The enum's canonical snake_case label. Serialization is defined in
    /// terms of this, so a caller that only needs the token never builds a
    /// `serde_json::Value` to read it.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AiperfVerified => "aiperf_verified",
            Self::HarborReported => "harbor_reported",
            Self::Unverified => "unverified",
        }
    }
}

impl Serialize for Authority {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(self.as_str())
    }
}

/// Closed sanitized Harbor exception-class tokens, not source exception messages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HarborExceptionClass {
    /// Harbor's agent deadline exception.
    AgentTimeoutError,
    /// Harbor's verifier deadline exception.
    VerifierTimeoutError,
    /// Harbor's missing reward-file exception.
    RewardFileNotFoundError,
    /// Harbor's provider HTTP exception.
    InternalServerError,
}

impl HarborExceptionClass {
    fn parse(value: &str) -> Option<Self> {
        Some(match value {
            "agent_timeout_error" => Self::AgentTimeoutError,
            "verifier_timeout_error" => Self::VerifierTimeoutError,
            "reward_file_not_found_error" => Self::RewardFileNotFoundError,
            "internal_server_error" => Self::InternalServerError,
            _ => return None,
        })
    }
}

/// Stable content-free reason, with a closed foreign-class sub-vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CauseCode {
    /// Declared maximum model turns was reached.
    TurnLimit,
    /// Declared transcript budget was reached.
    TranscriptLimit,
    /// A model-authored action was invalid.
    InvalidModelAction,
    /// A model provider failed before a trustworthy decision.
    ProviderFailure,
    /// Command timeout; an observed recovered command is not a trial terminal.
    CommandTimeout,
    /// Declared policy or source identity did not match.
    PolicyMismatch,
    /// Environment construction failed.
    EnvironmentBuildFailed,
    /// Task container or frozen artifacts were lost.
    ContainerLost,
    /// The freeze stage failed before completing its evidence capture (a
    /// frozen patch may still be retained); exact task custody is unproven,
    /// but no container loss is claimed.
    FreezeFailed,
    /// Verifier evidence could not be trusted.
    VerifierFailed,
    /// Report publication failed after the authoritative terminal.
    ReportingFailed,
    /// Operator cancelled the trial.
    CancelledByOperator,
    /// An interruption has no more specific evidenced cause.
    UnclassifiedFailure,
    /// An explicitly recognized sanitized foreign exception token.
    HarborException(HarborExceptionClass),
    /// Native agent-phase deadline exhausted after admitted model progress.
    AgentDeadline,
}

impl CauseCode {
    /// The enum's canonical label, including the Harbor exception
    /// sub-vocabulary. Serialization is defined in terms of this, so a caller
    /// that only needs the token never builds a `serde_json::Value`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TurnLimit => "turn_limit",
            Self::TranscriptLimit => "transcript_limit",
            Self::AgentDeadline => "agent_deadline",
            Self::InvalidModelAction => "invalid_model_action",
            Self::ProviderFailure => "provider_failure",
            Self::CommandTimeout => "command_timeout",
            Self::PolicyMismatch => "policy_mismatch",
            Self::EnvironmentBuildFailed => "environment_build_failed",
            Self::ContainerLost => "container_lost",
            Self::FreezeFailed => "freeze_failed",
            Self::VerifierFailed => "verifier_failed",
            Self::ReportingFailed => "reporting_failed",
            Self::CancelledByOperator => "cancelled_by_operator",
            Self::UnclassifiedFailure => "unclassified_failure",
            Self::HarborException(HarborExceptionClass::AgentTimeoutError) => {
                "harbor_exception:agent_timeout_error"
            }
            Self::HarborException(HarborExceptionClass::VerifierTimeoutError) => {
                "harbor_exception:verifier_timeout_error"
            }
            Self::HarborException(HarborExceptionClass::RewardFileNotFoundError) => {
                "harbor_exception:reward_file_not_found_error"
            }
            Self::HarborException(HarborExceptionClass::InternalServerError) => {
                "harbor_exception:internal_server_error"
            }
        }
    }
}

impl Serialize for CauseCode {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for CauseCode {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        let code = match value.as_str() {
            "turn_limit" => Self::TurnLimit,
            "transcript_limit" => Self::TranscriptLimit,
            "agent_deadline" => Self::AgentDeadline,
            "invalid_model_action" => Self::InvalidModelAction,
            "provider_failure" => Self::ProviderFailure,
            "command_timeout" => Self::CommandTimeout,
            "policy_mismatch" => Self::PolicyMismatch,
            "environment_build_failed" => Self::EnvironmentBuildFailed,
            "container_lost" => Self::ContainerLost,
            "freeze_failed" => Self::FreezeFailed,
            "verifier_failed" => Self::VerifierFailed,
            "reporting_failed" => Self::ReportingFailed,
            "cancelled_by_operator" => Self::CancelledByOperator,
            "unclassified_failure" => Self::UnclassifiedFailure,
            _ => {
                let Some(class) = value.strip_prefix("harbor_exception:") else {
                    return Err(de::Error::custom("unknown cause code"));
                };
                Self::HarborException(
                    HarborExceptionClass::parse(class)
                        .ok_or_else(|| de::Error::custom("unknown Harbor exception class"))?,
                )
            }
        };
        Ok(code)
    }
}

/// Finite selected reward or threshold; raw `f64` never crosses the public DTO.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FiniteScore(f64);

impl FiniteScore {
    /// Zero, the score of a trial that established none.
    pub const ZERO: Self = Self(0.0);

    /// Returns the validated finite scalar.
    pub const fn get(self) -> f64 {
        self.0
    }
}

impl TryFrom<f64> for FiniteScore {
    type Error = &'static str;

    fn try_from(value: f64) -> Result<Self, Self::Error> {
        if !value.is_finite() {
            return Err("score must be finite");
        }
        Ok(Self(value))
    }
}

impl Serialize for FiniteScore {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_f64(self.0)
    }
}

impl<'de> Deserialize<'de> for FiniteScore {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = f64::deserialize(deserializer)?;
        Self::try_from(value).map_err(de::Error::custom)
    }
}

fn is_public_metric_name(value: &str) -> bool {
    value.is_ascii()
        && !value.contains("..")
        && value.split('/').all(|segment| {
            segment
                .as_bytes()
                .first()
                .is_some_and(u8::is_ascii_alphanumeric)
                && !segment.ends_with(' ')
                && segment.bytes().all(|byte| {
                    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.' | b' ')
                })
        })
}

fn has_credential_token(value: &str) -> bool {
    ["sk_", "ghp_", "gho_", "bearer"]
        .into_iter()
        .any(|marker| value.contains(marker))
        || value.starts_with("sk-")
        || ["-sk-", "_sk-", "/sk-", ".sk-", " sk-"]
            .into_iter()
            .any(|marker| value.contains(marker))
}

/// Exact selected verifier reward-map key in a resolved suite plan.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct ScoreMetric(String);

impl ScoreMetric {
    /// Preserve exact admitted keys, including spaces and relative `/`,
    /// while refusing names outside the bounded public grammar.
    pub fn new(value: impl Into<String>) -> Result<Self, &'static str> {
        let value = value.into();
        if value.len() > 256
            || !is_public_metric_name(&value)
            || has_credential_token(&value.to_ascii_lowercase())
        {
            return Err("score metric is empty or unsafe for public metadata");
        }
        Ok(Self(value))
    }

    /// Exact case-sensitive reward-map key.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl<'de> Deserialize<'de> for ScoreMetric {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        Self::new(String::deserialize(deserializer)?).map_err(de::Error::custom)
    }
}

/// A bounded public identifier, with no path separators, URL syntax, or traversal.
pub(crate) fn is_public_token(value: &str) -> bool {
    !value.is_empty()
        && value != "."
        && value.len() <= 128
        && !value.contains("..")
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
}

/// Whether `value` is a shareable label (a public token carrying no
/// credential-shaped substring). Public for the report bridge, which
/// passes through only eligibility reasons that satisfy it.
#[must_use]
pub fn is_shareable_token(value: &str) -> bool {
    is_public_token(value) && !has_credential_token(&value.to_ascii_lowercase())
}

/// The singular or plural noun for a task count, so a report line for one
/// task reads "1 task" and never "1 tasks".
pub(crate) fn task_noun(count: usize) -> &'static str {
    if count == 1 { "task" } else { "tasks" }
}

/// The only value admitted by the `equals` predicate is exactly 1.0.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(transparent)]
pub struct OneScore(f64);

impl<'de> Deserialize<'de> for OneScore {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = FiniteScore::deserialize(deserializer)?;
        if value.get() != 1.0 {
            return Err(de::Error::custom("equals predicate requires 1.0"));
        }
        Ok(Self(1.0))
    }
}

/// Binary success predicate, or an explicit continuous-reward mode without pass rate.
#[derive(Clone, Copy, Debug, Serialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PassPredicate {
    /// Exact equality with the declared binary reward of 1.0.
    Equals {
        /// Fixed value; only 1.0 is admissible.
        value: OneScore,
    },
    /// Inclusive finite threshold.
    AtLeast {
        /// Declared, finite reward threshold.
        threshold: FiniteScore,
    },
    /// No pass numerator, denominator, or rate.
    None,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum PredicateKind {
    Equals,
    AtLeast,
    None,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPassPredicate {
    kind: PredicateKind,
    #[serde(default, deserialize_with = "present_field")]
    value: Option<OneScore>,
    #[serde(default, deserialize_with = "present_field")]
    threshold: Option<FiniteScore>,
}

pub(crate) fn present_field<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}

impl<'de> Deserialize<'de> for PassPredicate {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = RawPassPredicate::deserialize(deserializer)?;
        match (raw.kind, raw.value, raw.threshold) {
            (PredicateKind::Equals, Some(value), None) => Ok(Self::Equals { value }),
            (PredicateKind::AtLeast, None, Some(threshold)) => Ok(Self::AtLeast { threshold }),
            (PredicateKind::None, None, None) => Ok(Self::None),
            _ => Err(de::Error::custom("invalid pass predicate fields")),
        }
    }
}

impl PassPredicate {
    /// Equality to exactly 1.0, for binary verifier rewards.
    pub fn equals_one() -> Self {
        Self::Equals {
            value: OneScore(1.0),
        }
    }

    /// Apply the declared predicate; returns `None` when pass rate is absent.
    pub fn passes(self, score: FiniteScore) -> Option<bool> {
        match self {
            Self::Equals { .. } => Some(score.get() == 1.0),
            Self::AtLeast { threshold } => Some(score.get() >= threshold.get()),
            Self::None => None,
        }
    }
}

/// Versioned eligibility rule, always applied independently per authority segment.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DenominatorPolicy {
    /// Valid scored and valid-unscored trials enter a binary pass denominator.
    ModelAttributableV1,
}

impl fmt::Display for ScoreMetric {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[cfg(test)]
mod cause_tests {
    use super::CauseCode;

    #[test]
    fn native_agent_deadline_is_additive_and_not_a_command_timeout() {
        for (cause, wire) in [
            (CauseCode::AgentDeadline, "\"agent_deadline\""),
            (CauseCode::CommandTimeout, "\"command_timeout\""),
        ] {
            assert_eq!(serde_json::to_string(&cause).unwrap(), wire);
            assert_eq!(serde_json::from_str::<CauseCode>(wire).unwrap(), cause);
        }
    }
}

#[cfg(test)]
mod label_tests {
    use super::{Authority, CauseCode, HarborExceptionClass};

    /// The label accessor and the serializer are one source of truth: a
    /// caller reading `as_str` gets exactly the token the artifact carries,
    /// for every variant of both enums. Both directions are pinned, so a
    /// label edit cannot leave `as_str` and the derived `Deserialize`
    /// spelling inconsistent.
    #[test]
    fn the_label_accessors_match_the_serialized_form() {
        for authority in [
            Authority::AiperfVerified,
            Authority::HarborReported,
            Authority::Unverified,
        ] {
            let wire = format!("\"{}\"", authority.as_str());
            assert_eq!(serde_json::to_string(&authority).unwrap(), wire);
            assert_eq!(serde_json::from_str::<Authority>(&wire).unwrap(), authority);
        }
        for cause in [
            CauseCode::TurnLimit,
            CauseCode::TranscriptLimit,
            CauseCode::AgentDeadline,
            CauseCode::InvalidModelAction,
            CauseCode::ProviderFailure,
            CauseCode::CommandTimeout,
            CauseCode::PolicyMismatch,
            CauseCode::EnvironmentBuildFailed,
            CauseCode::ContainerLost,
            CauseCode::FreezeFailed,
            CauseCode::VerifierFailed,
            CauseCode::ReportingFailed,
            CauseCode::CancelledByOperator,
            CauseCode::UnclassifiedFailure,
            CauseCode::HarborException(HarborExceptionClass::AgentTimeoutError),
            CauseCode::HarborException(HarborExceptionClass::VerifierTimeoutError),
            CauseCode::HarborException(HarborExceptionClass::RewardFileNotFoundError),
            CauseCode::HarborException(HarborExceptionClass::InternalServerError),
        ] {
            let wire = format!("\"{}\"", cause.as_str());
            assert_eq!(serde_json::to_string(&cause).unwrap(), wire);
            assert_eq!(serde_json::from_str::<CauseCode>(&wire).unwrap(), cause);
        }
    }
}
