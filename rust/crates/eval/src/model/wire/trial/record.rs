// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Descriptive stage and verification outcomes, not live trial or grading capabilities.

pub mod agent;
pub mod classification;
pub mod reference_solution;

use crate::model::report::classification::AdmissionFailure;
use crate::model::wire::trial::stage::TrialStage;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::BTreeMap;

macro_rules! strict_unit_enum {
    ($ty:ty, $desc:literal, $($name:literal => $variant:path),+ $(,)?) => {
        impl<'de> serde::Deserialize<'de> for $ty {
            fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
            where
                D: serde::Deserializer<'de>,
            {
                struct VariantVisitor;

                impl serde::de::Visitor<'_> for VariantVisitor {
                    type Value = $ty;

                    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                        f.write_str(concat!("a ", $desc, " variant string"))
                    }

                    fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
                    where
                        E: serde::de::Error,
                    {
                        match value {
                            $($name => Ok($variant),)+
                            _ => Err(E::custom(concat!(
                                "unknown ",
                                $desc,
                                " variant"
                            ))),
                        }
                    }
                }

                deserializer.deserialize_any(VariantVisitor)
            }
        }
    };
}

strict_unit_enum!(PatchApply, "patch application",
    "empty" => PatchApply::Empty, "index" => PatchApply::Index,
    "three_way" => PatchApply::ThreeWay, "reject" => PatchApply::Reject,
    "fuzz" => PatchApply::Fuzz, "in_place" => PatchApply::InPlace,
    "artifacts" => PatchApply::Artifacts,
);
strict_unit_enum!(NoRewardCause, "no-reward cause",
    "verifier_timeout" => NoRewardCause::VerifierTimeout,
    "reward_absent" => NoRewardCause::RewardAbsent,
    "reward_invalid" => NoRewardCause::RewardInvalid,
);

/// One trial's stage failure: where and why, content-free.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageFailure {
    /// The stage that failed.
    pub stage: TrialStage,
    /// A bounded diagnostic (provider error text, never task content).
    pub reason: String,
    /// A proven-clean admission terminal, never inferred from the diagnostic.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub admission: Option<AdmissionFailure>,
}

/// The original producer's ordinary Agent failure class, not inferred from a
/// session stop or diagnostic text. Hard authority/custody failures are excluded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OrdinaryAgentFailureKind {
    /// An ordinarily failed Agent command or invocation.
    OrdinaryExit,
    /// An actual Agent-phase timeout, not a clean policy-budget return.
    Timeout,
    /// An actual escaped context-length failure, not a local context cap.
    ContextOverflow,
    /// An actual escaped safety-refusal failure, not a settled content filter.
    Refusal,
    /// Another producer-established ordinary Agent failure.
    Other,
}

strict_unit_enum!(OrdinaryAgentFailureKind, "ordinary Agent failure kind",
    "ordinary_exit" => OrdinaryAgentFailureKind::OrdinaryExit,
    "timeout" => OrdinaryAgentFailureKind::Timeout,
    "context_overflow" => OrdinaryAgentFailureKind::ContextOverflow,
    "refusal" => OrdinaryAgentFailureKind::Refusal,
    "other" => OrdinaryAgentFailureKind::Other,
);

/// An observed ordinary Agent exception, independent of its eventual grade.
/// Deserialization retains the original kind, Agent stage and diagnostic, but
/// grants no execution, grading or admission authority.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "OrdinaryAgentFailureDto")]
pub struct OrdinaryAgentFailure {
    /// Original producer classification, never guessed from a native stop.
    pub kind: OrdinaryAgentFailureKind,
    /// Original Agent-stage failure without admission provenance.
    pub failure: StageFailure,
}

impl OrdinaryAgentFailure {
    /// Rejects a mislabeled stage or an attempted admission-authority downgrade.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.failure.stage != TrialStage::Agent || self.failure.admission.is_some() {
            return Err("ordinary Agent failure must carry only Agent-stage diagnostics");
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OrdinaryAgentFailureDto {
    kind: OrdinaryAgentFailureKind,
    failure: StageFailure,
}

impl TryFrom<OrdinaryAgentFailureDto> for OrdinaryAgentFailure {
    type Error = &'static str;

    fn try_from(value: OrdinaryAgentFailureDto) -> Result<Self, Self::Error> {
        let failure = Self {
            kind: value.kind,
            failure: value.failure,
        };
        failure.validate()?;
        Ok(failure)
    }
}

/// How the verified tree obtained the agent's change: a fresh-verify apply
/// strategy, or the agent's own tree in place.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PatchApply {
    /// The patch was empty; nothing to apply.
    Empty,
    /// `git apply --index`.
    Index,
    /// `git apply --index --3way`.
    ThreeWay,
    /// `git apply --index --reject`. Kept for SWE-bench's
    /// apply ladder; it succeeds only on a full apply, which an earlier rung
    /// already covers, so trials do not record it in practice.
    Reject,
    /// `patch --batch --fuzz=5 -p1` followed by `git add -A`.
    Fuzz,
    /// The in-place verifier runs on the agent's own tree.
    InPlace,
    /// Declared artifacts transferred into an independent Harbor verifier.
    Artifacts,
}

/// Authored verification conditions that settle a trial without a reward.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NoRewardCause {
    /// The authored verifier lifetime expired with command settlement established.
    VerifierTimeout,
    /// Neither selected reward file was present.
    RewardAbsent,
    /// The selected reward file could not establish a finite reward document.
    RewardInvalid,
}

/// The verification stage's terminal.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum VerifyRecord {
    /// The verifier ran and produced a reward.
    Verified {
        /// The finite reward metrics (`reward.json` precedence).
        #[serde(
            serialize_with = "serialize_metrics",
            deserialize_with = "deserialize_metrics"
        )]
        metrics: BTreeMap<String, f64>,
        /// The verifier's exit status.
        exit_status: i32,
        /// How the patch reached the verified tree.
        apply: PatchApply,
        /// The reward evidence digest (`reward.json` or `reward.txt`).
        reward_digest: String,
        /// Whether the reward came from `reward.json`.
        is_reward_json: bool,
    },
    /// The frozen patch exceeded a 4 MiB cap; scored 0 without running the
    /// verifier. **Read-side only**: the writer never produces it — an
    /// oversized patch is verified like any other with a disclosed anomaly
    /// label, and only an infrastructure envelope breach (the 64 MiB
    /// artifact-payload bound) fails the Freeze stage, never scoring. Records
    /// that carry this arm keep their recorded meaning.
    PatchTooLarge {
        /// The patch size the freeze measured.
        bytes: u64,
    },
    /// No apply strategy could apply the patch; the change cannot be
    /// verified, so the trial scores 0 without running the verifier (the
    /// SWE-bench harness's "patch failed to apply").
    PatchApplyFailed {},
    /// The authored verifier settled without a usable reward; never infrastructure-retried.
    NoReward {
        /// The authored no-reward condition.
        cause: NoRewardCause,
        /// Normal script exit status when observed, including before a later deadline.
        #[serde(deserialize_with = "Option::deserialize")]
        exit_status: Option<i32>,
    },
    /// Verification did not run because the agent stop is not verifiable.
    NotRun {},
    /// A lifecycle stage failed; an explicit clean admission cause excludes it
    /// rather than turning placement pressure into a model/infrastructure fault.
    Failed(StageFailure),
}

impl VerifyRecord {
    /// The scalar `reward` metric, when the trial verified one; a patch the
    /// verifier never saw (unappliable) scores 0. `PatchTooLarge` maps to the
    /// recorded semantics (scored 0) for records that carry it; the writer
    /// never produces it.
    pub fn reward(&self) -> Option<f64> {
        match self {
            VerifyRecord::Verified { metrics, .. } => metrics.get("reward").copied(),
            VerifyRecord::PatchTooLarge { .. } | VerifyRecord::PatchApplyFailed {} => Some(0.0),
            VerifyRecord::NotRun {} | VerifyRecord::NoReward { .. } | VerifyRecord::Failed(_) => {
                None
            }
        }
    }
}

/// Preserves absence and finite optional rewards without serializing invalid presence as null.
pub(crate) fn serialize_optional_reward<S: Serializer>(
    reward: &Option<f64>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    if reward.is_some_and(|value| !value.is_finite()) {
        return Err(serde::ser::Error::custom("non-finite optional reward"));
    }
    reward.serialize(serializer)
}

fn serialize_metrics<S: Serializer>(
    metrics: &BTreeMap<String, f64>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    if metrics.values().any(|value| !value.is_finite()) {
        return Err(serde::ser::Error::custom("non-finite verifier metric"));
    }
    metrics.serialize(serializer)
}

fn deserialize_metrics<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<BTreeMap<String, f64>, D::Error> {
    struct Metrics;
    impl<'de> serde::de::Visitor<'de> for Metrics {
        type Value = BTreeMap<String, f64>;
        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("unique finite verifier metrics")
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut access: A,
        ) -> Result<Self::Value, A::Error> {
            let mut metrics = BTreeMap::new();
            while let Some((name, value)) = access.next_entry::<String, f64>()? {
                if !value.is_finite() {
                    return Err(serde::de::Error::custom("non-finite verifier metric"));
                }
                if metrics.insert(name, value).is_some() {
                    return Err(serde::de::Error::custom("duplicate verifier metric"));
                }
            }
            Ok(metrics)
        }
    }
    deserializer.deserialize_map(Metrics)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verification_wire_preserves_original_fields_and_recorded_reward_semantics() {
        let verified = r#"{"kind":"verified","metrics":{"reward":0.0},"exit_status":0,"apply":"artifacts","reward_digest":"original-reward-digest","is_reward_json":true}"#;
        let record: VerifyRecord = serde_json::from_str(verified).unwrap();
        assert_eq!(record.reward(), Some(0.0));
        assert_eq!(serde_json::to_string(&record).unwrap(), verified);
        for (wire, reward) in [
            (r#"{"kind":"patch_too_large","bytes":4194305}"#, Some(0.0)),
            (r#"{"kind":"patch_apply_failed"}"#, Some(0.0)),
            (r#"{"kind":"not_run"}"#, None),
            (
                r#"{"kind":"no_reward","cause":"verifier_timeout","exit_status":null}"#,
                None,
            ),
            (
                r#"{"kind":"no_reward","cause":"reward_absent","exit_status":0}"#,
                None,
            ),
            (
                r#"{"kind":"no_reward","cause":"reward_invalid","exit_status":9}"#,
                None,
            ),
            (
                r#"{"kind":"failed","stage":"verify","reason":"original private diagnostic"}"#,
                None,
            ),
            (
                r#"{"kind":"verified","metrics":{"accuracy":1.0},"exit_status":0,"apply":"index","reward_digest":"original-digest","is_reward_json":false}"#,
                None,
            ),
        ] {
            let record: VerifyRecord = serde_json::from_str(wire).unwrap();
            assert_eq!(record.reward(), reward);
            assert_eq!(serde_json::to_string(&record).unwrap(), wire);
            assert_eq!(
                serde_json::from_slice::<VerifyRecord>(&serde_json::to_vec(&record).unwrap())
                    .unwrap(),
                record
            );
        }
    }

    #[test]
    fn verification_decode_refuses_original_duplicate_metrics_and_unknown_fields() {
        for wire in [
            r#"{"kind":"verified","metrics":{"reward":0,"reward":1},"exit_status":0,"apply":"artifacts","reward_digest":"digest","is_reward_json":true}"#,
            r#"{"kind":"verified","metrics":{"reward":0,"\u0072eward":1},"exit_status":0,"apply":"artifacts","reward_digest":"digest","is_reward_json":true}"#,
            r#"{"kind":"verified","metrics":{"reward":0},"metrics":{"reward":1},"exit_status":0,"apply":"artifacts","reward_digest":"digest","is_reward_json":true}"#,
            r#"{"kind":"no_reward","cause":"reward_absent"}"#,
            r#"{"kind":"not_run","reward":1}"#,
            r#"{"kind":"patch_apply_failed","reward":1}"#,
            r#"{"kind":"not_run","kind":"not_run"}"#,
            r#"{"kind":"patch_apply_failed","kind":"patch_apply_failed"}"#,
            r#"{"kind":"failed","stage":"verify","reason":"failure","extra":true}"#,
            r#"{"kind":"failed","stage":{"verify":null},"reason":"failure"}"#,
            r#"{"kind":"verified","metrics":{"reward":1},"exit_status":0,"apply":{"artifacts":null},"reward_digest":"digest","is_reward_json":true}"#,
            r#"{"kind":"no_reward","cause":{"reward_absent":null},"exit_status":null}"#,
            r#"{"kind":"verified","metrics":{"reward":1e400},"exit_status":0,"apply":"artifacts","reward_digest":"digest","is_reward_json":true}"#,
        ] {
            assert!(
                serde_json::from_str::<VerifyRecord>(wire).is_err(),
                "{wire}"
            );
        }
    }

    #[test]
    fn verification_serialization_refuses_nonfinite_metrics() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let record = VerifyRecord::Verified {
                metrics: BTreeMap::from([("reward".into(), value)]),
                exit_status: 0,
                apply: PatchApply::Artifacts,
                reward_digest: "digest".into(),
                is_reward_json: true,
            };
            assert!(serde_json::to_vec(&record).is_err());
        }
    }

    #[test]
    fn original_stage_labels_roundtrip_without_new_names() {
        for stage in [
            TrialStage::Provision,
            TrialStage::Agent,
            TrialStage::Oracle,
            TrialStage::Freeze,
            TrialStage::Verify,
            TrialStage::Teardown,
        ] {
            let bytes = serde_json::to_vec(&stage).unwrap();
            assert_eq!(serde_json::from_slice::<TrialStage>(&bytes).unwrap(), stage);
            assert_eq!(
                serde_json::from_slice::<String>(&bytes).unwrap(),
                stage.label()
            );
        }
    }

    #[test]
    fn ordinary_agent_failure_retains_typed_origin_without_admission_authority() {
        let wire = r#"{"kind":"timeout","failure":{"stage":"agent","reason":"original Agent phase expired"}}"#;
        let failure: OrdinaryAgentFailure = serde_json::from_str(wire).unwrap();
        assert_eq!(failure.kind, OrdinaryAgentFailureKind::Timeout);
        assert_eq!(serde_json::to_string(&failure).unwrap(), wire);
        for invalid in [
            wire.replace("\"agent\"", "\"verify\""),
            wire.replace("\"timeout\"", "{\"timeout\":null}"),
            wire.replace("\"kind\":", "\"extra\":true,\"kind\":"),
            wire.replace("\"stage\":", "\"admission\":\"refused\",\"stage\":"),
            wire.replace("\"reason\":", "\"extra\":true,\"reason\":"),
            wire.replace("\"timeout\"", "\"timeout\",\"kind\":\"other\""),
        ] {
            assert!(
                serde_json::from_str::<OrdinaryAgentFailure>(&invalid).is_err(),
                "{invalid}"
            );
        }
    }
}
