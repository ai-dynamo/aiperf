// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Passive original step witnesses and distinct program reward evidence.
//! Decoding these records grants no runtime, seal, journal or grading authority.

use crate::model::wire::step::identity::StepKey;
use crate::model::wire::trial::identity::{RunRelativePath, TrialKey};
use crate::model::wire::trial::record::agent::AgentOutcomeDocument;
use crate::model::wire::trial::record::{StageFailure, VerifyRecord};

#[cfg(test)]
mod tests;

/// A held quiesced observation bound into the original verification witness.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StepCaptureReference {
    /// Canonical run-relative observation entry under the original step.
    pub record: RunRelativePath,
    /// Exact observation bytes, not a raw instruction or native-history hash.
    pub sha256: String,
}

/// One step's durable verification witness beneath its verify generation:
/// the step's identity and generation, the retained agent stop (never a
/// completion claim), the verification terminal, the sealed report
/// reference and the teardown facts. Descriptive evidence only — the
/// journaled closure is the lineage authority, and the witness never
/// recreates runtime, quiescence or seal authority.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StepVerificationWitness {
    /// Versioned descriptive schema, never execution authority.
    pub schema: String,
    /// Original trial, source-plan identity and ordinal.
    pub step: StepKey,
    /// This step's verification generation.
    pub generation: u32,
    /// Original native terminal, when present.
    pub stop: Option<aiperf_core::model::agent::stop::AgentStopReason>,
    /// Complete retained native observations, never synthesized from a stop.
    pub agent: Option<AgentOutcomeDocument>,
    /// Observed ordinary exception independently of verification.
    pub agent_failure: Option<crate::model::wire::trial::record::OrdinaryAgentFailure>,
    /// Actual reference-work observation, never inferred from native or verifier output.
    /// Witnesses recorded without this observation retain absence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_solution:
        Option<crate::model::wire::trial::record::reference_solution::ReferenceSolutionRecord>,
    /// Original verifier terminal, including absent and empty results.
    pub verification: VerifyRecord,
    /// Original verifier report sealed beneath this generation.
    pub report: Option<aiperf_core::model::agent::trajectory::BlobRef>,
    /// Actual secondary stage failures, not physical-cleanup uncertainty.
    /// Witnesses recorded without this observation retain absence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secondary_stage_failures: Option<Vec<StageFailure>>,
    /// Original held quiesced-capture entry, when publication was available.
    /// This descriptive reference never authenticates grading or call ownership.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture: Option<StepCaptureReference>,
    /// Cleanup observations at the time of the witness.
    pub teardown_errors: Vec<String>,
}

/// A byte-authenticated constituent of the distinct parent strategy result.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProgramStepWitness {
    /// Original step identity.
    pub step: StepKey,
    /// Actual canonical witness path returned by publication.
    pub record: RunRelativePath,
    /// SHA-256 of the exact persisted witness bytes.
    pub sha256: String,
}

/// The actual distinct parent evidence published by a direct composition.
/// This is a byte-authenticated reference, never journal or grading authority.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProgramAggregateReference {
    /// Actual parent report document beneath its original verification generation.
    pub record: RunRelativePath,
    /// SHA-256 of the exact persisted parent document bytes.
    pub sha256: String,
}

impl ProgramAggregateReference {
    /// Checks the descriptive digest shape; the reader separately authenticates
    /// the original bytes, parent identity and owning journal lineage.
    pub fn validate(&self) -> Result<(), &'static str> {
        if !crate::model::wire::image::is_sha256_hex(&self.sha256) {
            return Err("invalid program aggregate reference digest");
        }
        Ok(())
    }
}

/// A settled program's raw strategy selection, separate from its final verifier.
/// Decoding these descriptions never recreates runtime, seal or grading authority.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProgramAggregate {
    /// Always `aiperf.eval.program-aggregate/1`.
    pub schema: String,
    /// The parent trial that owns this aggregate.
    pub trial: TrialKey,
    /// Journal-bound immutable source plan identity.
    pub plan_digest: String,
    /// Authored strategy (`final` or `mean`).
    pub strategy: String,
    /// Authored step count; retained witnesses may be a stopped prefix.
    pub required_steps: u32,
    /// Whether the original program is ready for reward selection. This is not
    /// physical settlement, quiescence, retirement or durable closure authority;
    /// a verifier exception may settle custody while leaving reward unready.
    pub settled: bool,
    /// Actual constituent witnesses, in authored order.
    pub steps: Vec<ProgramStepWitness>,
    /// Raw settled result presence, independent of scalar score eligibility.
    pub reward: Option<crate::model::wire::verifier::RewardDocument>,
    /// Unscored mean over original closed verified witnesses after a failed Mean
    /// program. An omitted value stays unrecorded, never zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostic_reward: Option<crate::model::wire::verifier::RewardDocument>,
}

impl ProgramAggregate {
    /// Validates descriptive shape without granting any runtime authority.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.schema != "aiperf.eval.program-aggregate/1"
            || self.required_steps == 0
            || self.steps.len() > self.required_steps as usize
            || !matches!(self.strategy.as_str(), "final" | "mean")
            || (!self.settled && self.reward.is_some())
            || (self.diagnostic_reward.is_some() && (self.settled || self.strategy != "mean"))
        {
            return Err("invalid program aggregate shape");
        }
        for (ordinal, witness) in self.steps.iter().enumerate() {
            if witness.step.attempt != self.trial
                || witness.step.plan_digest != self.plan_digest
                || witness.step.ordinal as usize != ordinal
                || !crate::model::wire::image::is_sha256_hex(&witness.sha256)
            {
                return Err("program witness differs from the original step lineage");
            }
        }
        Ok(())
    }

    /// Applies the owning reward kernel to original retained step results.
    pub fn select(
        &self,
        rewards: &[Option<crate::model::wire::verifier::RewardDocument>],
    ) -> Result<Option<crate::model::wire::verifier::RewardDocument>, String> {
        self.validate().map_err(str::to_owned)?;
        if !self.settled {
            return Ok(None);
        }
        self.select_retained(rewards)
    }

    /// Recomputes a failed Mean program's diagnostic without granting a score.
    /// Callers supply only the original closed witnesses' results, in order.
    pub fn select_diagnostic(
        &self,
        rewards: &[Option<crate::model::wire::verifier::RewardDocument>],
    ) -> Result<Option<crate::model::wire::verifier::RewardDocument>, String> {
        self.validate().map_err(str::to_owned)?;
        if self.settled || self.strategy != "mean" {
            return Ok(None);
        }
        self.select_retained(rewards)
    }

    fn select_retained(
        &self,
        rewards: &[Option<crate::model::wire::verifier::RewardDocument>],
    ) -> Result<Option<crate::model::wire::verifier::RewardDocument>, String> {
        if rewards.len() != self.steps.len() {
            return Err("program rewards differ from the original witness coverage".to_owned());
        }
        let strategy = match self.strategy.as_str() {
            "final" => crate::model::wire::plan::MultiStepRewardStrategy::Final,
            "mean" => crate::model::wire::plan::MultiStepRewardStrategy::Mean,
            _ => return Err("invalid program reward strategy".to_owned()),
        };
        strategy
            .select(&rewards.iter().map(Option::as_ref).collect::<Vec<_>>())
            .map_err(|error| error.to_string())
    }
}
