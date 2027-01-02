// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Closed, shareable eval run identity; no protected plan or artifact locator enters this DTO.

use serde::{
    Deserialize, Deserializer, Serialize,
    de::{self, SeqAccess, Visitor},
};
use std::{fmt, marker::PhantomData};

/// The report's row bound: the largest `tasks × repetitions` product (and the
/// largest row collection) a public plan or report may carry. Shared with the
/// Harbor export, which refuses a planned trial set outside it.
pub const MAX_REPORT_ROWS: usize = 100_000;
pub(crate) const MAX_REPORT_TRIALS: usize = 200_000;
pub(crate) const MAX_PUBLIC_JSON_BYTES: usize = 64 * 1024 * 1024;

pub(crate) fn bounded_vec<'de, D, T, const MAX: usize>(deserializer: D) -> Result<Vec<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    struct Bounded<T, const MAX: usize>(PhantomData<T>);
    impl<'de, T: Deserialize<'de>, const MAX: usize> Visitor<'de> for Bounded<T, MAX> {
        type Value = Vec<T>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(formatter, "an array of at most {MAX} entries")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let mut values = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(MAX));
            while values.len() < MAX {
                let Some(value) = seq.next_element()? else {
                    return Ok(values);
                };
                values.push(value);
            }
            if seq.next_element::<de::IgnoredAny>()?.is_some() {
                return Err(de::Error::custom("public array exceeds bound"));
            }
            Ok(values)
        }
    }
    deserializer.deserialize_seq(Bounded::<T, MAX>(PhantomData))
}

use crate::model::report::{
    generation::is_sha256,
    row::ResultMode,
    vocabulary::{Authority, DenominatorPolicy, PassPredicate, ScoreMetric, is_shareable_token},
};

/// Bounded public agent identity, deliberately excluding the model binding.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum AgentIdentityV1 {
    /// Native dialect, effective policy digest and exact AIPerf version.
    Native {
        /// Public dialect identifier.
        dialect: String,
        /// SHA-256 of the effective live policy.
        live_policy_digest: String,
        /// Bounded AIPerf release identifier.
        aiperf_version: String,
    },
    /// Pinned foreign harness agent identity; never native verifier authority.
    Harbor {
        /// Public Harbor agent identifier.
        harbor_agent_name: String,
        /// Immutable harness/agent pin.
        pin: String,
    },
}

impl AgentIdentityV1 {
    pub(crate) fn validate(&self) -> Result<(), &'static str> {
        match self {
            Self::Native {
                dialect,
                live_policy_digest,
                aiperf_version,
            } => {
                if !is_shareable_token(dialect)
                    || !is_sha256(live_policy_digest)
                    || !is_shareable_token(aiperf_version)
                {
                    return Err("unsafe native agent identity");
                }
            }
            Self::Harbor {
                harbor_agent_name,
                pin,
            } => {
                if !is_shareable_token(harbor_agent_name) || !is_shareable_token(pin) {
                    return Err("unsafe harness agent identity");
                }
            }
        }
        Ok(())
    }

    /// Stable, human-readable header that distinguishes native from harness accuracy.
    pub fn label(&self) -> String {
        match self {
            Self::Native {
                dialect,
                live_policy_digest,
                aiperf_version,
            } => {
                format!("native/{dialect} policy={live_policy_digest} aiperf={aiperf_version}")
            }
            Self::Harbor {
                harbor_agent_name,
                pin,
            } => {
                format!("harbor/{harbor_agent_name} pin={pin}")
            }
        }
    }
}

/// One task's declared mode and authority, including repetitions that never start.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PublicTaskV1 {
    /// Bounded public task token.
    pub task_id: String,
    /// Digest bound to the selected task identity.
    pub task_digest: String,
    /// One-based deterministic suite ordinal.
    pub ordinal: u32,
    /// Planned result mode.
    pub result_mode: ResultMode,
    /// Planned authority (native, foreign or unverified).
    pub authority: Authority,
}

/// Constructed allowlisted public-plan fields, never the protected plan itself.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct PublicEvalRunPlanV1 {
    schema_version: String,
    eval_run_id: String,
    protected_plan_digest: String,
    public_plan_digest: String,
    suite_digest: String,
    tasks: Vec<PublicTaskV1>,
    repetitions: u32,
    max_infra_retries: u32,
    agent_identity: AgentIdentityV1,
    score_metric: ScoreMetric,
    pass_predicate: PassPredicate,
    denominator_policy: DenominatorPolicy,
}

/// Explicit typed fields supplied by the trusted public-plan projector.
#[derive(Clone, Debug)]
pub struct PublicEvalRunPlanInputV1 {
    /// Stable run token.
    pub eval_run_id: String,
    /// Protected plan's SHA-256, never its contents.
    pub protected_plan_digest: String,
    /// Independently canonicalized public plan's SHA-256.
    pub public_plan_digest: String,
    /// Retained suite digest.
    pub suite_digest: String,
    /// Tasks in ordinal order.
    pub tasks: Vec<PublicTaskV1>,
    /// Independent requested repetitions per task.
    pub repetitions: u32,
    /// Number of additional infra trials permitted per repetition.
    pub max_infra_retries: u32,
    /// Bounded agent identity.
    pub agent_identity: AgentIdentityV1,
    /// Selected exact verifier metric key.
    pub score_metric: ScoreMetric,
    /// Declared pass decision or continuous-only mode.
    pub pass_predicate: PassPredicate,
    /// Versioned eligibility rule.
    pub denominator_policy: DenominatorPolicy,
}

fn deserialize_tasks<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<PublicTaskV1>, D::Error> {
    bounded_vec::<_, PublicTaskV1, MAX_REPORT_ROWS>(deserializer)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPublicEvalRunPlanV1 {
    schema_version: String,
    eval_run_id: String,
    protected_plan_digest: String,
    public_plan_digest: String,
    suite_digest: String,
    #[serde(deserialize_with = "deserialize_tasks")]
    tasks: Vec<PublicTaskV1>,
    repetitions: u32,
    max_infra_retries: u32,
    agent_identity: AgentIdentityV1,
    score_metric: ScoreMetric,
    pass_predicate: PassPredicate,
    denominator_policy: DenominatorPolicy,
}

impl PublicEvalRunPlanV1 {
    /// Decode a bounded shareable plan; the caller still owns no-follow file admission.
    pub fn decode_json(bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() > MAX_PUBLIC_JSON_BYTES {
            return Err("public plan exceeds byte limit");
        }
        serde_json::from_slice(bytes).map_err(|_| "invalid public eval run plan")
    }

    /// Validate only public structural identity; the protected projector authenticates digests.
    pub fn new(input: PublicEvalRunPlanInputV1) -> Result<Self, &'static str> {
        if !is_shareable_token(&input.eval_run_id)
            || !is_sha256(&input.protected_plan_digest)
            || !is_sha256(&input.public_plan_digest)
            || !is_sha256(&input.suite_digest)
            || input.repetitions == 0
            || input.repetitions > 10_000
            || input.max_infra_retries > 100
            || input.tasks.is_empty()
            || input.tasks.len() > MAX_REPORT_ROWS
            || input.tasks.len().saturating_mul(input.repetitions as usize) > MAX_REPORT_ROWS
            || input
                .tasks
                .len()
                .saturating_mul(input.repetitions as usize)
                .saturating_mul(input.max_infra_retries as usize + 1)
                > MAX_REPORT_TRIALS
        {
            return Err("invalid public eval run plan identity or bounds");
        }
        input.agent_identity.validate()?;
        let mut seen = std::collections::BTreeSet::new();
        for (index, task) in input.tasks.iter().enumerate() {
            if !is_shareable_token(&task.task_id)
                || !is_sha256(&task.task_digest)
                || usize::try_from(task.ordinal).ok() != Some(index + 1)
                || !seen.insert(&task.task_id)
                || (task.result_mode == ResultMode::DeterministicReplay
                    && task.authority != Authority::Unverified)
                || (task.result_mode == ResultMode::LiveAgentEvaluation
                    && task.authority == Authority::Unverified)
                || (task.authority == Authority::HarborReported
                    && !matches!(input.agent_identity, AgentIdentityV1::Harbor { .. }))
                || (task.authority == Authority::AiperfVerified
                    && !matches!(input.agent_identity, AgentIdentityV1::Native { .. }))
            {
                return Err("invalid public task identity, order, mode or authority");
            }
        }
        Ok(Self {
            schema_version: "1.0".to_owned(),
            eval_run_id: input.eval_run_id,
            protected_plan_digest: input.protected_plan_digest,
            public_plan_digest: input.public_plan_digest,
            suite_digest: input.suite_digest,
            tasks: input.tasks,
            repetitions: input.repetitions,
            max_infra_retries: input.max_infra_retries,
            agent_identity: input.agent_identity,
            score_metric: input.score_metric,
            pass_predicate: input.pass_predicate,
            denominator_policy: input.denominator_policy,
        })
    }

    /// Public run identity.
    pub fn eval_run_id(&self) -> &str {
        &self.eval_run_id
    }
    /// Digest of the allowlisted public plan.
    pub fn public_plan_digest(&self) -> &str {
        &self.public_plan_digest
    }
    /// Declared task membership.
    pub fn tasks(&self) -> &[PublicTaskV1] {
        &self.tasks
    }
    /// Requested repetitions per task.
    pub const fn repetitions(&self) -> u32 {
        self.repetitions
    }
    /// Maximum infra retries per repetition.
    pub const fn max_infra_retries(&self) -> u32 {
        self.max_infra_retries
    }
    /// Agent identity shared by all segments.
    pub fn agent_identity(&self) -> &AgentIdentityV1 {
        &self.agent_identity
    }
    /// Selected verifier metric.
    pub fn score_metric(&self) -> &ScoreMetric {
        &self.score_metric
    }
    /// Declared pass predicate.
    pub const fn pass_predicate(&self) -> PassPredicate {
        self.pass_predicate
    }
    /// Versioned denominator policy.
    pub const fn denominator_policy(&self) -> DenominatorPolicy {
        self.denominator_policy
    }
}

impl<'de> Deserialize<'de> for PublicEvalRunPlanV1 {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = RawPublicEvalRunPlanV1::deserialize(deserializer)?;
        if raw.schema_version != "1.0" {
            return Err(de::Error::custom("unsupported public plan version"));
        }
        Self::new(PublicEvalRunPlanInputV1 {
            eval_run_id: raw.eval_run_id,
            protected_plan_digest: raw.protected_plan_digest,
            public_plan_digest: raw.public_plan_digest,
            suite_digest: raw.suite_digest,
            tasks: raw.tasks,
            repetitions: raw.repetitions,
            max_infra_retries: raw.max_infra_retries,
            agent_identity: raw.agent_identity,
            score_metric: raw.score_metric,
            pass_predicate: raw.pass_predicate,
            denominator_policy: raw.denominator_policy,
        })
        .map_err(de::Error::custom)
    }
}
