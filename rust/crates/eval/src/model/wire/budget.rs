// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared execution charging, provisioning bounds and exact reference timing.

use serde::{Deserialize, Serialize};

/// Execution charging policy; old documents retain their original identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BudgetPolicy {
    /// Existing pre-open charging; never silently migrated.
    CurrentV1,
    /// Agent time starts at ready-to-run, with independent provisioning bounds.
    ReadyV2,
}

/// Fully resolved timing identity. Absent bounds mean the old policy, not infinity.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ResolvedBudgets {
    /// Effective policy, frozen before effects.
    pub policy: BudgetPolicy,
    /// Independent admission bound; none under `current_v1`.
    pub admission_wait_seconds: Option<f64>,
    /// Independent Agent startup bound; none under `current_v1`.
    pub agent_provision_seconds: Option<f64>,
    /// Independent fresh-verifier startup bound; none under `current_v1`.
    pub verifier_provision_seconds: Option<f64>,
    /// Where each effective allowance came from, in corresponding field order.
    pub sources: [BudgetSource; 3],
}

/// Provenance of an effective provisioning allowance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BudgetSource {
    /// Existing timing policy has no separate provision allowance.
    CurrentPolicy,
    /// Explicit `run.budgets` field.
    Operator,
    /// Explicit task environment startup allowance.
    TaskEnvironment,
    /// Pinned Harbor environment-start default, also used for admission pacing.
    HarborDefault,
    /// Checked sum of independent authored Compose startup stages and context allowance.
    ComposeStages,
}

impl ResolvedBudgets {
    /// Whether finite bounds and provenance match the selected charging policy.
    /// Provider/profile admission is checked independently by the caller.
    pub fn is_valid(&self) -> bool {
        let bounds = [
            self.admission_wait_seconds,
            self.agent_provision_seconds,
            self.verifier_provision_seconds,
        ];
        match self.policy {
            BudgetPolicy::CurrentV1 => {
                bounds.iter().all(Option::is_none)
                    && self.sources == [BudgetSource::CurrentPolicy; 3]
            }
            BudgetPolicy::ReadyV2 => {
                bounds.into_iter().all(|bound| {
                    bound.is_some_and(|seconds| {
                        seconds.is_finite()
                            && seconds > 0.0
                            && std::time::Duration::try_from_secs_f64(seconds)
                                .is_ok_and(|duration| !duration.is_zero())
                    })
                }) && self
                    .sources
                    .iter()
                    .all(|source| *source != BudgetSource::CurrentPolicy)
            }
        }
    }
}

/// An allowance is negative, non-finite, unrepresentable, or rounds positive input to zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("invalid nonnegative execution allowance")]
pub struct InvalidAllowance;

/// Converts a finite nonnegative allowance without accepting negative zero or lost positive time.
pub fn nonnegative_duration(seconds: f64) -> Result<std::time::Duration, InvalidAllowance> {
    if !seconds.is_finite() || seconds.is_sign_negative() {
        return Err(InvalidAllowance);
    }
    let duration = std::time::Duration::try_from_secs_f64(seconds).map_err(|_| InvalidAllowance)?;
    if seconds > 0.0 && duration.is_zero() {
        return Err(InvalidAllowance);
    }
    Ok(duration)
}

/// An exact normalized execution allowance, with zero distinct from an absent bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "ExactDurationWire", into = "ExactDurationWire")]
pub struct ExactDuration(std::time::Duration);

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExactDurationWire {
    seconds: u64,
    nanoseconds: u32,
}

/// A duration's nanoseconds are outside the normalized subsecond range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("invalid normalized seconds/nanoseconds execution allowance")]
pub struct InvalidExactDuration;

impl TryFrom<ExactDurationWire> for ExactDuration {
    type Error = InvalidExactDuration;

    fn try_from(value: ExactDurationWire) -> Result<Self, Self::Error> {
        if value.nanoseconds >= 1_000_000_000 {
            return Err(InvalidExactDuration);
        }
        Ok(Self(std::time::Duration::new(
            value.seconds,
            value.nanoseconds,
        )))
    }
}

impl From<ExactDuration> for ExactDurationWire {
    fn from(value: ExactDuration) -> Self {
        Self {
            seconds: value.0.as_secs(),
            nanoseconds: value.0.subsec_nanos(),
        }
    }
}

impl From<std::time::Duration> for ExactDuration {
    fn from(value: std::time::Duration) -> Self {
        Self(value)
    }
}

impl ExactDuration {
    /// The original normalized duration, without a floating-point round trip.
    pub const fn duration(self) -> std::time::Duration {
        self.0
    }
}

/// Effective reference execution allowances for one original selected member.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReferenceTaskTiming {
    /// Original member name; never interpreted as an execution-storage path.
    pub name: String,
    /// Immutable original member ordinal, including sparse selections.
    pub ordinal: u32,
    /// Effective Agent allowance; absence means genuinely untimed, not zero.
    pub agent_allowance: Option<ExactDuration>,
    /// Effective verifier allowance, including its execution fallback and phase override.
    pub verifier_allowance: ExactDuration,
}

/// Compact binding of original program allowances and selected provenance, independent of step count.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReferenceProgramTimingBinding {
    /// Domain-separated SHA-256 over ordered original canonical descriptions.
    pub sha256: String,
    /// Plain SHA-256 of those exact canonical bytes, including every LF.
    /// This describes the one shared input companion; it grants no file custody.
    pub encoded_sha256: String,
    /// Exact observed canonical input length, never a workload size cap.
    pub encoded_length: u64,
    /// Number of original selected members with a retained program.
    pub programs: usize,
    /// Exact IEEE-754 bits of the effective Agent multiplier, when configured.
    /// This preserves key equality without serializing a non-finite float.
    pub agent_multiplier_bits: Option<u64>,
}

impl ReferenceProgramTimingBinding {
    /// Checks descriptive shape; actual binding correspondence is checked by the task owner.
    pub fn validate(&self, selected_members: usize) -> Result<(), InvalidReferenceTaskTiming> {
        if self.programs == 0
            || self.programs > selected_members
            || self.encoded_length == 0
            || [&self.sha256, &self.encoded_sha256]
                .into_iter()
                .any(|digest| !crate::model::wire::image::is_sha256_hex(digest))
            || self.agent_multiplier_bits.is_some_and(|bits| {
                let value = f64::from_bits(bits);
                !value.is_finite() || value < 0.0
            })
        {
            return Err(InvalidReferenceTaskTiming);
        }
        Ok(())
    }
}

/// Reference timing does not exactly cover the ordered distinct selected identities.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("reference timing does not match the ordered distinct selected task identities")]
pub struct InvalidReferenceTaskTiming;

/// Checks exact original member coverage without imposing storage-name restrictions.
pub fn validate_reference_task_timing<'a>(
    timing: &'a [ReferenceTaskTiming],
    members: impl IntoIterator<Item = (u32, &'a str)>,
) -> Result<(), InvalidReferenceTaskTiming> {
    if !timing
        .iter()
        .map(|row| (row.ordinal, row.name.as_str()))
        .eq(members)
    {
        return Err(InvalidReferenceTaskTiming);
    }
    let mut ordinals = std::collections::BTreeSet::new();
    if timing.iter().any(|row| !ordinals.insert(row.ordinal)) {
        return Err(InvalidReferenceTaskTiming);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nonnegative_allowances_preserve_zero_and_rounding_boundaries() {
        assert_eq!(
            nonnegative_duration(0.0).unwrap(),
            std::time::Duration::ZERO
        );
        assert_eq!(
            nonnegative_duration(0.6e-9).unwrap(),
            std::time::Duration::from_nanos(1)
        );
        assert_eq!(
            nonnegative_duration(1.0).unwrap(),
            std::time::Duration::from_secs(1)
        );
        for bad in [-0.0, -1.0, f64::NAN, f64::INFINITY, f64::MAX, 1e-15] {
            assert!(nonnegative_duration(bad).is_err());
        }
    }

    #[test]
    fn resolved_budget_shape_preserves_separate_backend_admission() {
        let current = ResolvedBudgets {
            policy: BudgetPolicy::CurrentV1,
            admission_wait_seconds: None,
            agent_provision_seconds: None,
            verifier_provision_seconds: None,
            sources: [BudgetSource::CurrentPolicy; 3],
        };
        assert!(current.is_valid());
        let mut disclosure = crate::model::wire::task::runtime::RuntimeDisclosure {
            backend: crate::model::wire::task::runtime::TaskBackendClass::Docker,
            helper_protocol_version: crate::model::wire::task::protocol::VERSION,
            budgets: current.clone(),
            startup: None,
        };
        assert!(disclosure.is_valid());
        disclosure.backend = crate::model::wire::task::runtime::TaskBackendClass::Kubernetes;
        disclosure.startup =
            Some(crate::model::wire::task::runtime::TaskStartupDisclosure::kubernetes());
        assert!(!disclosure.is_valid());
        let mut ready = ResolvedBudgets {
            policy: BudgetPolicy::ReadyV2,
            admission_wait_seconds: Some(1.0),
            agent_provision_seconds: Some(2.0),
            verifier_provision_seconds: Some(3.0),
            sources: [BudgetSource::Operator; 3],
        };
        assert!(ready.is_valid());
        for bad in [
            None,
            Some(0.0),
            Some(-1.0),
            Some(f64::NAN),
            Some(f64::INFINITY),
            Some(f64::MAX),
            Some(1e-15),
        ] {
            let mut invalid = ready.clone();
            invalid.agent_provision_seconds = bad;
            assert!(!invalid.is_valid());
        }
        ready.sources[0] = BudgetSource::CurrentPolicy;
        assert!(!ready.is_valid());
        let mut invalid = current;
        invalid.admission_wait_seconds = Some(1.0);
        assert!(!invalid.is_valid());
        invalid.admission_wait_seconds = None;
        invalid.sources[0] = BudgetSource::Operator;
        assert!(!invalid.is_valid());
    }

    #[test]
    fn exact_reference_duration_round_trips_without_float_or_normalization() {
        for duration in [
            std::time::Duration::ZERO,
            std::time::Duration::new(2, 7),
            std::time::Duration::new(u64::MAX, 999_999_999),
        ] {
            let exact = ExactDuration::from(duration);
            let bytes = serde_json::to_vec(&exact).unwrap();
            let decoded: ExactDuration = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(decoded.duration(), duration);
            assert_eq!(
                serde_json::to_value(exact).unwrap(),
                serde_json::json!({
                    "seconds": duration.as_secs(), "nanoseconds": duration.subsec_nanos(),
                })
            );
        }
        for malformed in [
            r#"{"seconds":1,"nanoseconds":1000000000}"#,
            r#"{"seconds":1,"nanoseconds":-1}"#,
            r#"{"seconds":1,"nanoseconds":0,"extra":0}"#,
            r#"{"seconds":1,"seconds":2,"nanoseconds":0}"#,
        ] {
            assert!(serde_json::from_str::<ExactDuration>(malformed).is_err());
        }
    }

    #[test]
    fn program_descriptor_requires_both_digests_and_exact_nonempty_encoded_length() {
        let valid = serde_json::json!({
            "sha256":"a".repeat(64), "encoded_sha256":"b".repeat(64),
            "encoded_length":1, "programs":1, "agent_multiplier_bits":null,
        });
        serde_json::from_value::<ReferenceProgramTimingBinding>(valid.clone())
            .unwrap()
            .validate(1)
            .unwrap();
        for field in ["encoded_sha256", "encoded_length"] {
            let mut missing = valid.clone();
            missing.as_object_mut().unwrap().remove(field);
            assert!(serde_json::from_value::<ReferenceProgramTimingBinding>(missing).is_err());
        }
        for (field, value) in [
            ("encoded_length", serde_json::json!(0)),
            ("sha256", serde_json::json!("A".repeat(64))),
            ("encoded_sha256", serde_json::json!("B".repeat(64))),
            ("programs", serde_json::json!(0)),
            ("programs", serde_json::json!(2)),
        ] {
            let mut invalid = valid.clone();
            invalid[field] = value;
            assert!(
                serde_json::from_value::<ReferenceProgramTimingBinding>(invalid)
                    .unwrap()
                    .validate(1)
                    .is_err()
            );
        }
        let mut unknown = valid;
        unknown["authority"] = serde_json::json!(true);
        assert!(serde_json::from_value::<ReferenceProgramTimingBinding>(unknown).is_err());
    }

    #[test]
    fn reference_timing_preserves_untimed_zero_and_original_member_identity() {
        let mut row = ReferenceTaskTiming {
            name: "../group/\u{03bb}".into(),
            ordinal: 7,
            agent_allowance: None,
            verifier_allowance: std::time::Duration::from_secs(600).into(),
        };
        validate_reference_task_timing(&[row.clone()], [(7, row.name.as_str())]).unwrap();
        assert!(serde_json::to_value(&row).unwrap()["agent_allowance"].is_null());
        row.agent_allowance = Some(std::time::Duration::ZERO.into());
        assert!(!serde_json::to_value(&row).unwrap()["agent_allowance"].is_null());
        assert_eq!(
            row.agent_allowance.unwrap().duration(),
            std::time::Duration::ZERO
        );
        assert!(validate_reference_task_timing(&[row.clone()], [(8, row.name.as_str())]).is_err());
        assert!(
            validate_reference_task_timing(
                &[row.clone(), row.clone()],
                [(7, row.name.as_str()), (7, row.name.as_str())]
            )
            .is_err()
        );
    }
}
