// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Durable authored multi-step identity, seal and closure records, plus the
//! publication port the shared trial composition drives.
//!
//! These are descriptive records: decoding them grants no execution,
//! recovery or grading authority, and a persisted record never recreates a
//! non-clone runtime, quiescence or seal authority. A step's seal proves its
//! original freeze; a Separate verify-only recovery may consume that seal.
//! Authored Shared LiveEnvironment grading requires original live state, which
//! no record re-establishes. Explicit Fresh instead consumes qualified Bi/Di
//! reconstruction data; that is not equivalent replay of Shared live state.

use serde::{Deserialize, Deserializer, Serialize};

use crate::model::wire::artifact_capture::ArtifactCaptureSeal;
use crate::model::wire::fresh_replay::{FreshReplaySeal, StepInputSeal};
use crate::model::wire::trial::identity::{RunRelativePath, TrialKey};
use aiperf_core::digest::artifact_digest::ArtifactDigest;

const SEAL_SCHEMA: &str = "aiperf.eval.step-seal/1";
const REPLAY_SEAL_SCHEMA: &str = "aiperf.eval.step-seal/2";
const CLOSURE_SCHEMA: &str = "aiperf.eval.step-closure/1";

/// One authored step's durable journal identity: the parent trial, the
/// immutable plan digest and the authored ordinal. The step's authored name
/// is descriptive and never part of this identity; a reordered or changed
/// plan cannot resume under it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StepKey {
    /// The parent trial the ordered program runs inside.
    pub attempt: TrialKey,
    /// The owning journal generation's immutable plan digest.
    pub plan_digest: String,
    /// The step's position in the authored order.
    pub ordinal: u32,
}

impl StepKey {
    /// The original step session observation leaf.
    pub const SESSION_RECORD_FILE: &str = "session.json";

    /// The canonical descriptive session path beneath this original step.
    pub fn session_record_path(&self) -> Result<RunRelativePath, String> {
        self.attempt
            .directory()
            .join(&format!("step-{}", self.ordinal))
            .and_then(|path| path.join(Self::SESSION_RECORD_FILE))
            .map_err(|error| error.to_string())
    }
}

/// One step's frozen input/artifact seal and selected verifier identity,
/// journaled before the step's verification runs.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct StepSealRecord {
    schema: String,
    /// The sealed step.
    pub step: StepKey,
    /// The step's authored name; descriptive only, never an identity.
    pub name: String,
    /// The original immutable input/artifact seal of this step's freeze.
    pub input_seal: ArtifactCaptureSeal,
    /// Distinct authenticated replay descriptor, absent on artifact-only seals.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fresh_replay: Option<FreshReplaySeal>,
    /// The selected independent verifier identity for this step.
    pub verifier: ArtifactDigest,
}

impl StepSealRecord {
    /// Records one step's original seal; no execution authority follows.
    pub fn new(
        step: StepKey,
        name: String,
        inputs: StepInputSeal,
        verifier: ArtifactDigest,
    ) -> Self {
        Self {
            schema: if inputs.fresh_replay.is_some() {
                REPLAY_SEAL_SCHEMA
            } else {
                SEAL_SCHEMA
            }
            .into(),
            step,
            name,
            input_seal: inputs.artifacts,
            fresh_replay: inputs.fresh_replay,
            verifier,
        }
    }

    /// Whole original publication result; the artifact half alone is insufficient.
    pub fn inputs(&self) -> StepInputSeal {
        StepInputSeal {
            artifacts: self.input_seal.clone(),
            fresh_replay: self.fresh_replay.clone(),
        }
    }
}

impl<'de> Deserialize<'de> for StepSealRecord {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Wire {
            schema: String,
            step: StepKey,
            name: String,
            input_seal: ArtifactCaptureSeal,
            #[serde(default)]
            fresh_replay: Option<FreshReplaySeal>,
            verifier: ArtifactDigest,
        }
        let wire = Wire::deserialize(deserializer)?;
        let expected = if wire.fresh_replay.is_some() {
            REPLAY_SEAL_SCHEMA
        } else {
            SEAL_SCHEMA
        };
        if wire.schema != expected {
            return Err(serde::de::Error::custom(
                "step-seal schema and replay presence differ",
            ));
        }
        Ok(Self {
            schema: wire.schema,
            step: wire.step,
            name: wire.name,
            input_seal: wire.input_seal,
            fresh_replay: wire.fresh_replay,
            verifier: wire.verifier,
        })
    }
}

/// How one step closed the sequence position it held.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StepClosure {
    /// Verification settled; the step's own reward is recorded on the record.
    Closed {},
    /// The sequence stopped at this step with its typed cause; no later step
    /// ran, and the partial program stays diagnostic, never an extra trial,
    /// score, exclusion or denominator.
    Failed {
        /// The typed infrastructure cause.
        cause: aiperf_core::model::agent::stop::InfrastructureCause,
    },
}

/// One step's durable closure: its verification record, its own reward and
/// its closure state. A legitimate finite zero reward is neither an
/// infrastructure failure nor a stop condition.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StepClosureRecord {
    #[serde(deserialize_with = "deserialize_closure_schema")]
    schema: String,
    /// The closed step.
    pub step: StepKey,
    /// The step's verification record (`…/verify-<n>/verification.json`).
    pub record: RunRelativePath,
    /// The step's own verified reward, when scored; never the parent reward.
    /// Explicit null stays unrecorded.
    #[serde(
        serialize_with = "crate::model::wire::trial::record::serialize_optional_reward",
        deserialize_with = "Option::deserialize"
    )]
    pub reward: Option<f64>,
    /// The closure state.
    pub closure: StepClosure,
}

impl StepClosureRecord {
    /// Records one step's closure after its verification; no authority over
    /// the original runtime follows.
    pub fn new(
        step: StepKey,
        record: RunRelativePath,
        reward: Option<f64>,
        closure: StepClosure,
    ) -> Self {
        Self {
            schema: CLOSURE_SCHEMA.into(),
            step,
            record,
            reward,
            closure,
        }
    }
}

/// Why a step seal or closure publication is not durable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum StepPublicationError {
    /// The owning journal did not make the record durable (the scheduling
    /// side is gone or refused it): the step is not sealed or closed, and no
    /// successor step's effects may begin.
    #[error("step publication did not become durable")]
    NotDurable,
}

/// The publication port the shared trial composition drives: a step's seal
/// after its freeze, and its closure after verification. `publish_closure`
/// returning `Ok` is the durable-close gate — a successor step's agent
/// effects may begin only after it. Implementations journal through the
/// owning versioned trial/suite journal; they never rerun an agent and
/// never reconstruct a frozen workspace from a later one.
#[async_trait::async_trait(?Send)]
pub trait StepClosureSink {
    /// Makes one step's original seal durable.
    async fn publish_seal(&mut self, seal: StepSealRecord) -> Result<(), StepPublicationError>;
    /// Makes one step's closure durable; `Ok` admits the successor step.
    async fn publish_closure(
        &mut self,
        closure: StepClosureRecord,
    ) -> Result<(), StepPublicationError>;
}

fn deserialize_closure_schema<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<String, D::Error> {
    let schema = String::deserialize(deserializer)?;
    if schema != CLOSURE_SCHEMA {
        return Err(serde::de::Error::custom("unknown step-closure schema"));
    }
    Ok(schema)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::wire::artifact_capture::ArtifactCaptureFileIdentity;
    use crate::model::wire::trial::identity::RepetitionKey;

    fn step(ordinal: u32) -> StepKey {
        StepKey {
            attempt: TrialKey {
                repetition: RepetitionKey {
                    endpoint_profile_id: "profile".to_owned(),
                    task_id: "task".to_owned(),
                    repetition_index: 0,
                },
                trial_index: 0,
            },
            plan_digest: "p".repeat(64),
            ordinal,
        }
    }

    fn seal(ordinal: u32, name: &str) -> StepSealRecord {
        let file = ArtifactCaptureFileIdentity {
            length: 0,
            sha256: [0; 32],
        };
        StepSealRecord::new(
            step(ordinal),
            name.to_owned(),
            StepInputSeal {
                artifacts: ArtifactCaptureSeal {
                    version: 1,
                    artifacts: 0,
                    members: 0,
                    descriptor: file.clone(),
                    payloads: file.clone(),
                    names: file,
                },
                fresh_replay: None,
            },
            ArtifactDigest::from_bytes(b"verifier"),
        )
    }

    fn closed_record(ordinal: u32, reward: Option<f64>) -> StepClosureRecord {
        StepClosureRecord::new(
            step(ordinal),
            RunRelativePath::new("trials/profile/task/rep-0/trial-0/verify-0/verification.json")
                .unwrap(),
            reward,
            StepClosure::Closed {},
        )
    }

    #[test]
    fn step_identity_binds_attempt_plan_and_ordinal_never_the_authored_name() {
        let first = seal(0, "setup");
        let renamed = seal(0, "renamed");
        assert_eq!(first.step, renamed.step, "the authored name is no identity");
        assert_ne!(first, renamed, "the descriptive record keeps the name");
        assert_ne!(step(0), step(1), "the ordinal is identity");
        let mut other_plan = step(0);
        other_plan.plan_digest = "q".repeat(64);
        assert_ne!(step(0), other_plan, "the plan digest is identity");
    }

    #[test]
    fn replay_seal_versions_preserve_original_none_bytes_and_refuse_mismatched_presence() {
        #[derive(Serialize)]
        struct OriginalProjection<'a> {
            schema: &'a str,
            step: &'a StepKey,
            name: &'a str,
            input_seal: &'a ArtifactCaptureSeal,
            verifier: &'a ArtifactDigest,
        }
        let original = seal(0, "setup");
        let expected = OriginalProjection {
            schema: SEAL_SCHEMA,
            step: &original.step,
            name: &original.name,
            input_seal: &original.input_seal,
            verifier: &original.verifier,
        };
        assert_eq!(
            serde_json::to_vec(&original).unwrap(),
            serde_json::to_vec(&expected).unwrap()
        );
        let mut inputs = original.inputs();
        inputs.fresh_replay = Some(FreshReplaySeal {
            descriptor: ArtifactCaptureFileIdentity {
                length: 123,
                sha256: [7; 32],
            },
        });
        let replay = StepSealRecord::new(
            original.step.clone(),
            original.name.clone(),
            inputs.clone(),
            original.verifier.clone(),
        );
        assert_eq!(replay.inputs(), inputs);
        let value = serde_json::to_value(&replay).unwrap();
        assert_eq!(value["schema"], REPLAY_SEAL_SCHEMA);
        assert_eq!(
            serde_json::from_value::<StepSealRecord>(value.clone()).unwrap(),
            replay
        );
        let mut wrong = value.clone();
        wrong["schema"] = serde_json::json!(SEAL_SCHEMA);
        assert!(serde_json::from_value::<StepSealRecord>(wrong).is_err());
        let mut missing = value.clone();
        missing.as_object_mut().unwrap().remove("fresh_replay");
        assert!(serde_json::from_value::<StepSealRecord>(missing).is_err());
        for pointer in ["/fresh_replay", "/fresh_replay/descriptor"] {
            let mut extra = value.clone();
            extra
                .pointer_mut(pointer)
                .unwrap()
                .as_object_mut()
                .unwrap()
                .insert("unexpected".into(), serde_json::json!(true));
            assert!(serde_json::from_value::<StepSealRecord>(extra).is_err());
        }
    }

    #[test]
    fn closure_serialization_refuses_nonfinite_present_rewards() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let record = closed_record(0, Some(value));
            assert!(serde_json::to_vec(&record).is_err());
            assert!(serde_json::to_value(&record).is_err());
        }
    }

    #[test]
    fn closure_serialization_preserves_absence_and_finite_reward_bits() {
        for reward in [None, Some(0.0), Some(-0.0), Some(f64::MAX), Some(-f64::MAX)] {
            let record = closed_record(0, reward);
            let bytes = serde_json::to_vec(&record).unwrap();
            let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(value["closure"], serde_json::json!({"kind": "closed"}));
            assert_eq!(value["reward"].is_null(), reward.is_none());
            let decoded: StepClosureRecord = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(decoded.reward.map(f64::to_bits), reward.map(f64::to_bits));
        }
    }

    #[test]
    fn step_records_decode_strictly() {
        let seal = seal(0, "setup");
        let closure = closed_record(0, Some(0.0));
        for (value, pointers) in [
            (
                serde_json::to_value(&seal).unwrap(),
                vec!["", "/step", "/input_seal"],
            ),
            (
                serde_json::to_value(&closure).unwrap(),
                vec!["", "/step", "/closure"],
            ),
        ] {
            let bytes = serde_json::to_vec(&value).unwrap();
            let is_seal = pointers.contains(&"/input_seal");
            if is_seal {
                assert_eq!(
                    serde_json::from_slice::<StepSealRecord>(&bytes).unwrap(),
                    seal
                );
            } else {
                assert_eq!(
                    serde_json::from_slice::<StepClosureRecord>(&bytes).unwrap(),
                    closure
                );
            }
            for pointer in pointers {
                let mut extra = value.clone();
                extra
                    .pointer_mut(pointer)
                    .unwrap()
                    .as_object_mut()
                    .unwrap()
                    .insert("unexpected".into(), serde_json::json!(true));
                let bytes = serde_json::to_vec(&extra).unwrap();
                if is_seal {
                    assert!(serde_json::from_slice::<StepSealRecord>(&bytes).is_err());
                } else {
                    assert!(serde_json::from_slice::<StepClosureRecord>(&bytes).is_err());
                }
            }
        }
        // The explicit-null reward stays unrecorded; a missing key refuses.
        let null_reward = serde_json::to_value(closed_record(0, None)).unwrap();
        assert!(null_reward["reward"].is_null());
        let mut missing = null_reward.clone();
        missing.as_object_mut().unwrap().remove("reward");
        assert!(serde_json::from_value::<StepClosureRecord>(missing).is_err());
        // Wrong schemas refuse.
        let wrong_seal = serde_json::to_string(&seal)
            .unwrap()
            .replace(SEAL_SCHEMA, "aiperf.eval.step-seal/2");
        assert!(serde_json::from_str::<StepSealRecord>(&wrong_seal).is_err());
        let wrong_closure = serde_json::to_string(&closed_record(0, None))
            .unwrap()
            .replace(CLOSURE_SCHEMA, "aiperf.eval.step-closure/2");
        assert!(serde_json::from_str::<StepClosureRecord>(&wrong_closure).is_err());
        // A duplicate schema key refuses.
        let duplicate = serde_json::to_string(&seal).unwrap().replacen(
            '{',
            "{\"schema\":\"aiperf.eval.step-seal/1\",",
            1,
        );
        assert!(serde_json::from_str::<StepSealRecord>(&duplicate).is_err());
    }
}
