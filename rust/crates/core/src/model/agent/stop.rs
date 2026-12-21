// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Stop reasons and failure classification for one agent session.

use serde::{Deserialize, Serialize};

use crate::model::agent::cancel::CancelSource;
use crate::model::agent::limits::AgentLimitKind;

/// Why an agent session stopped.
///
/// `HarnessFault` is the only harness-fault encoding; the runner's `run`
/// returns it inside the outcome rather than failing the session task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentStopReason {
    /// The agent completed according to its program policy: native submit,
    /// an opted-in ordinary final answer, or an external-agent completion.
    Submitted,
    /// A declared limit stopped the session.
    Limit {
        /// Which limit fired.
        limit: AgentLimitKind,
    },
    /// The provider rejected a call for context length, or the pre-issue
    /// projection stopped it. Verified and scored: the trial stays in the
    /// denominator.
    ContextOverflow,
    /// Consecutive model-output format errors reached the configured bound.
    FormatErrors {
        /// The consecutive count at stop time.
        consecutive: u8,
    },
    /// The model provider failed with the given class.
    ProviderFailed {
        /// The typed failure class, derived from typed inputs only (never an
        /// error-kind string).
        class: ProviderFailureClass,
    },
    /// The tool sandbox or installed agent runtime became unusable; never graded.
    SandboxLost,
    /// A cancellation latch fired; the source names which scope.
    Cancelled {
        /// The cancellation source observed by the runner.
        source: CancelSource,
    },
    /// A harness invariant broke; never reachable from a normal session end.
    HarnessFault {
        /// Which invariant broke.
        code: HarnessFaultCode,
    },
}

impl AgentStopReason {
    /// Whether this stop requires the trial to be verified: submission, any
    /// limit, context overflow, format-error stops, and the model-attributable
    /// refusal class.
    pub const fn needs_verification(&self) -> bool {
        matches!(
            self,
            Self::Submitted
                | Self::Limit { .. }
                | Self::ContextOverflow
                | Self::FormatErrors { .. }
                | Self::ProviderFailed {
                    class: ProviderFailureClass::Refused,
                }
        )
    }

    /// The delegated-subtree fault this stop carries, when it is one: exactly
    /// the stops that are never model-attributable and never already
    /// propagated as the parent's own stop. A child's lost sandbox stops the
    /// parent `SandboxLost` once the batch settles, and a child's cancellation
    /// rides the cancellation tree, so neither is a `ChildFault`; a child's
    /// own limits, context overflow, format errors, and model-attributable
    /// refusal are ordinary finishes the parent answers and reacts to.
    ///
    /// The match is deliberately exhaustive — no wildcard arm — so adding an
    /// `AgentStopReason` or `ProviderFailureClass` variant is a compile error
    /// here, forcing a conscious child-axis decision for the new variant
    /// instead of silently treating it as never-a-fault.
    pub const fn as_child_fault(&self) -> Option<ChildFault> {
        match self {
            Self::HarnessFault { code } => Some(ChildFault::HarnessFault { code: *code }),
            Self::ProviderFailed { class } => match class {
                ProviderFailureClass::Unavailable
                | ProviderFailureClass::RateLimitExhausted
                | ProviderFailureClass::Malformed
                | ProviderFailureClass::Auth
                | ProviderFailureClass::ModelNotFound
                | ProviderFailureClass::RequestRejected => {
                    Some(ChildFault::ProviderFailed { class: *class })
                }
                ProviderFailureClass::Refused => None,
            },
            Self::Submitted
            | Self::Limit { .. }
            | Self::ContextOverflow
            | Self::FormatErrors { .. }
            | Self::SandboxLost
            | Self::Cancelled { .. } => None,
        }
    }
}

impl<'de> Deserialize<'de> for AgentStopReason {
    /// Externally tagged and strict: unit variants in their canonical string
    /// form, data variants as a single-key object whose payload denies unknown
    /// fields. The derived unit route would also accept `{"submitted": null}`,
    /// which the schema forbids.
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct LimitPayload {
            limit: AgentLimitKind,
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct FormatErrorsPayload {
            consecutive: u8,
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct ProviderFailedPayload {
            class: ProviderFailureClass,
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct CancelledPayload {
            source: CancelSource,
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct HarnessFaultPayload {
            code: HarnessFaultCode,
        }

        struct StopReasonVisitor;

        impl<'de> serde::de::Visitor<'de> for StopReasonVisitor {
            type Value = AgentStopReason;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter
                    .write_str("an agent stop reason: a unit variant string or one variant object")
            }

            fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                match value {
                    "submitted" => Ok(AgentStopReason::Submitted),
                    "context_overflow" => Ok(AgentStopReason::ContextOverflow),
                    "sandbox_lost" => Ok(AgentStopReason::SandboxLost),
                    _ => Err(E::custom("unknown agent stop reason")),
                }
            }

            fn visit_string<E>(self, value: String) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                self.visit_str(&value)
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let key = map
                    .next_key::<String>()?
                    .ok_or_else(|| serde::de::Error::custom("empty stop reason object"))?;
                let value = match key.as_str() {
                    "limit" => {
                        let payload: LimitPayload = map.next_value()?;
                        AgentStopReason::Limit {
                            limit: payload.limit,
                        }
                    }
                    "format_errors" => {
                        let payload: FormatErrorsPayload = map.next_value()?;
                        AgentStopReason::FormatErrors {
                            consecutive: payload.consecutive,
                        }
                    }
                    "provider_failed" => {
                        let payload: ProviderFailedPayload = map.next_value()?;
                        AgentStopReason::ProviderFailed {
                            class: payload.class,
                        }
                    }
                    "cancelled" => {
                        let payload: CancelledPayload = map.next_value()?;
                        AgentStopReason::Cancelled {
                            source: payload.source,
                        }
                    }
                    "harness_fault" => {
                        let payload: HarnessFaultPayload = map.next_value()?;
                        AgentStopReason::HarnessFault { code: payload.code }
                    }
                    _ => return Err(serde::de::Error::custom("unknown agent stop reason")),
                };
                if map.next_key::<serde::de::IgnoredAny>()?.is_some() {
                    return Err(serde::de::Error::custom(
                        "a stop reason object holds exactly one variant",
                    ));
                }
                Ok(value)
            }
        }

        deserializer.deserialize_any(StopReasonVisitor)
    }
}

/// A delegated subtree's infrastructure death, propagated to the trial's
/// classification.
///
/// A child that dies of these causes answers its `delegate` call `Exited{1}`
/// and its parent continues — the delegation contract's point is that the
/// parent model sees a failed subtask as a tool result and can recover. But
/// the trial must never score on broken infrastructure, so the runner
/// carries the first such fault in the session's subtree on the outcome, and
/// the trial classifier lets it dominate the verification axis exactly as
/// the root's own non-attributable stop would.
///
/// The model-attributable child terminals (submission, limits, context
/// overflow, format errors, the refusal class) are ordinary finishes, never
/// faults; a child's lost sandbox already stops the parent `SandboxLost`; a
/// child's cancellation rides the cancellation tree. Deserialization fails
/// closed on the model-attributable refusal class: a `ChildFault` carrying
/// `refused` is contradictory evidence no honest writer produces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ChildFault {
    /// A child's harness invariant broke.
    HarnessFault {
        /// Which invariant broke.
        code: HarnessFaultCode,
    },
    /// A child's provider failed with a non-model-attributable class.
    ProviderFailed {
        /// The typed failure class.
        class: ProviderFailureClass,
    },
}

impl<'de> Deserialize<'de> for ChildFault {
    /// Externally tagged and strict, like [`AgentStopReason`]: one variant
    /// object whose payload denies unknown fields, and the model-attributable
    /// `refused` class refused as contradictory.
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct HarnessFaultPayload {
            code: HarnessFaultCode,
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct ProviderFailedPayload {
            class: ProviderFailureClass,
        }

        struct ChildFaultVisitor;

        impl<'de> serde::de::Visitor<'de> for ChildFaultVisitor {
            type Value = ChildFault;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a child fault: one variant object")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let key = map
                    .next_key::<String>()?
                    .ok_or_else(|| serde::de::Error::custom("empty child fault object"))?;
                let value = match key.as_str() {
                    "harness_fault" => {
                        let payload: HarnessFaultPayload = map.next_value()?;
                        ChildFault::HarnessFault { code: payload.code }
                    }
                    "provider_failed" => {
                        let payload: ProviderFailedPayload = map.next_value()?;
                        if payload.class.is_scored() {
                            return Err(serde::de::Error::custom(
                                "the model-attributable refusal class is never a child fault",
                            ));
                        }
                        ChildFault::ProviderFailed {
                            class: payload.class,
                        }
                    }
                    _ => return Err(serde::de::Error::custom("unknown child fault")),
                };
                if map.next_key::<serde::de::IgnoredAny>()?.is_some() {
                    return Err(serde::de::Error::custom(
                        "a child fault object holds exactly one variant",
                    ));
                }
                Ok(value)
            }
        }

        deserializer.deserialize_map(ChildFaultVisitor)
    }
}

/// The typed provider-failure classes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderFailureClass {
    /// The provider was unavailable (5xx, connect, timeout, other transport).
    Unavailable,
    /// The provider's rate limit was exhausted after the profile's retries.
    RateLimitExhausted,
    /// The provider's stream was malformed (including a raw capture-cap trip).
    Malformed,
    /// The provider refused on model-attributable grounds (a content-filter
    /// finish).
    Refused,
    /// Authentication or authorization failed.
    Auth,
    /// The named model does not exist.
    ModelNotFound,
    /// A non-auth 4xx: deterministic, never retried, never scored.
    RequestRejected,
}

crate::model::agent::serde_util::strict_unit_enum!(
    ProviderFailureClass,
    "provider failure class",
    "unavailable" => ProviderFailureClass::Unavailable,
    "rate_limit_exhausted" => ProviderFailureClass::RateLimitExhausted,
    "malformed" => ProviderFailureClass::Malformed,
    "refused" => ProviderFailureClass::Refused,
    "auth" => ProviderFailureClass::Auth,
    "model_not_found" => ProviderFailureClass::ModelNotFound,
    "request_rejected" => ProviderFailureClass::RequestRejected,
);

impl ProviderFailureClass {
    /// Infrastructure classes that may be retried.
    pub const fn is_retryable(&self) -> bool {
        matches!(
            self,
            Self::Unavailable | Self::RateLimitExhausted | Self::Malformed
        )
    }

    /// The model-attributable class that stays in the denominator.
    pub const fn is_scored(&self) -> bool {
        matches!(self, Self::Refused)
    }

    /// Configuration classes that are fatal to a whole profile run.
    pub const fn is_profile_fatal(&self) -> bool {
        matches!(self, Self::Auth | Self::ModelNotFound)
    }
}

/// The harness-fault codes: genuine invariant breaks, each named once.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum HarnessFaultCode {
    /// A turn's completion sender is dropped with the scheduler's abort epoch
    /// unchanged (a genuine shutdown fault, not grace escalation).
    SettlementLost,
    /// Session retirement accounting underflowed.
    RetireAccounting,
    /// A refusal the mode cannot produce arrived (for example a stop-condition
    /// refusal under eval, which has no stop limits), or mandatory phase-end
    /// evidence could not be established after admission. The latter is a
    /// non-retryable evidence refusal, not proof of a workload change.
    UnexpectedRefusal,
    /// The trajectory writer latched an I/O error.
    TrajectoryWrite,
    /// The dispatcher does not support a tool the spec's catalog names
    /// (checked at session open).
    UnsupportedTool,
}

crate::model::agent::serde_util::strict_unit_enum!(
    HarnessFaultCode,
    "harness fault code",
    "settlement_lost" => HarnessFaultCode::SettlementLost,
    "retire_accounting" => HarnessFaultCode::RetireAccounting,
    "unexpected_refusal" => HarnessFaultCode::UnexpectedRefusal,
    "trajectory_write" => HarnessFaultCode::TrajectoryWrite,
    "unsupported_tool" => HarnessFaultCode::UnsupportedTool,
);

/// Infrastructure causes shared with the eval classification vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum InfrastructureCause {
    /// The environment factory failed to open the trial's environment.
    EnvironmentOpen,
    /// The exact task container was lost mid-trial (an unproven termination
    /// removes it).
    ContainerLost,
    /// Trajectory storage failed (a writer I/O error such as ENOSPC).
    TrajectoryStorage,
    /// The freeze stage failed before completing its evidence capture; a
    /// frozen patch may still have been retained by an earlier step in the
    /// stage. Exact task custody is unproven, but no container loss is
    /// claimed or implied.
    FreezeFailed,
}

crate::model::agent::serde_util::strict_unit_enum!(
    InfrastructureCause,
    "infrastructure cause",
    "environment_open" => InfrastructureCause::EnvironmentOpen,
    "container_lost" => InfrastructureCause::ContainerLost,
    "trajectory_storage" => InfrastructureCause::TrajectoryStorage,
    "freeze_failed" => InfrastructureCause::FreezeFailed,
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infrastructure_causes_are_strict_strings() {
        for (cause, token) in [
            (InfrastructureCause::EnvironmentOpen, "environment_open"),
            (InfrastructureCause::ContainerLost, "container_lost"),
            (InfrastructureCause::TrajectoryStorage, "trajectory_storage"),
            (InfrastructureCause::FreezeFailed, "freeze_failed"),
        ] {
            let value = serde_json::json!(token);
            assert_eq!(serde_json::to_value(cause).unwrap(), value);
            assert_eq!(
                serde_json::from_value::<InfrastructureCause>(value).unwrap(),
                cause
            );
            assert!(
                serde_json::from_value::<InfrastructureCause>(serde_json::json!({token: null}))
                    .is_err()
            );
        }
    }

    /// `as_child_fault` admits exactly the non-attributable, non-propagated
    /// stops: harness faults and the infrastructure provider classes.
    #[test]
    fn as_child_fault_admits_exactly_the_infrastructure_deaths() {
        for code in [
            HarnessFaultCode::SettlementLost,
            HarnessFaultCode::RetireAccounting,
            HarnessFaultCode::UnexpectedRefusal,
            HarnessFaultCode::TrajectoryWrite,
            HarnessFaultCode::UnsupportedTool,
        ] {
            let stop = AgentStopReason::HarnessFault { code };
            assert_eq!(
                stop.as_child_fault(),
                Some(ChildFault::HarnessFault { code })
            );
        }
        for class in [
            ProviderFailureClass::Unavailable,
            ProviderFailureClass::RateLimitExhausted,
            ProviderFailureClass::Malformed,
            ProviderFailureClass::Auth,
            ProviderFailureClass::ModelNotFound,
            ProviderFailureClass::RequestRejected,
        ] {
            let stop = AgentStopReason::ProviderFailed { class };
            assert_eq!(
                stop.as_child_fault(),
                Some(ChildFault::ProviderFailed { class })
            );
        }
        for stop in [
            AgentStopReason::Submitted,
            AgentStopReason::Limit {
                limit: crate::model::agent::limits::AgentLimitKind::WallTime,
            },
            AgentStopReason::ContextOverflow,
            AgentStopReason::FormatErrors { consecutive: 2 },
            AgentStopReason::ProviderFailed {
                class: ProviderFailureClass::Refused,
            },
            AgentStopReason::SandboxLost,
            AgentStopReason::Cancelled {
                source: crate::model::agent::cancel::CancelSource::Operator,
            },
        ] {
            assert_eq!(
                stop.as_child_fault(),
                None,
                "{stop:?} is never a child fault"
            );
        }
    }

    /// The child-fault wire shapes are canonical (externally tagged,
    /// snake_case, strict payloads) and fail closed: unknown variants,
    /// unknown members, multi-variant objects, and the model-attributable
    /// `refused` class are all rejected.
    #[test]
    fn child_fault_wire_shapes_are_canonical_and_strict() {
        let cases = [
            (
                ChildFault::HarnessFault {
                    code: HarnessFaultCode::SettlementLost,
                },
                r#"{"harness_fault":{"code":"settlement_lost"}}"#,
            ),
            (
                ChildFault::ProviderFailed {
                    class: ProviderFailureClass::Unavailable,
                },
                r#"{"provider_failed":{"class":"unavailable"}}"#,
            ),
        ];
        for (fault, wire) in cases {
            assert_eq!(serde_json::to_string(&fault).unwrap(), wire);
            assert_eq!(serde_json::from_str::<ChildFault>(wire).unwrap(), fault);
        }
        for forged in [
            r#"{"harness_fault":{"code":"settlement_lost","extra":1}}"#,
            r#"{"provider_failed":{"class":"unavailable","extra":1}}"#,
            r#"{"provider_failed":{"class":"refused"}}"#,
            r#"{"exploded":{"code":"settlement_lost"}}"#,
            r#"{"harness_fault":{"code":"settlement_lost"},"provider_failed":{"class":"auth"}}"#,
            r#"{}"#,
            r#""harness_fault""#,
        ] {
            assert!(
                serde_json::from_str::<ChildFault>(forged).is_err(),
                "{forged} must be rejected"
            );
        }
    }

    #[test]
    fn strict_enums_decode_owned_strings() {
        // The owned-string route (`from_value`, replay import) drives
        // `visit_string`: it must reach the same canonical matching as the
        // borrowed route rather than failing on an unhandled visitor method.
        let reason: HarnessFaultCode =
            serde_json::from_value(serde_json::Value::String("settlement_lost".into())).unwrap();
        assert_eq!(reason, HarnessFaultCode::SettlementLost);
        assert!(
            serde_json::from_value::<HarnessFaultCode>(serde_json::Value::String("bogus".into()))
                .is_err()
        );
        assert!(
            serde_json::from_value::<HarnessFaultCode>(
                serde_json::json!({"settlement_lost": null})
            )
            .is_err()
        );
    }
}
