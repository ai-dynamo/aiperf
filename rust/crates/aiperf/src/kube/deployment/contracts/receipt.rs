// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded immutable result/release receipts, separate from progress and Pod lifecycle.

use aiperf_eval::model::report::generation::{
    JournalPrefix, POINTER_SCHEMA, ReportPointer, is_sha256,
};
use serde::{Deserialize, Serialize};

use crate::kube::deployment::contracts::{ContractError, is_uid};

/// Confirmed conservative whole-engine pause interval version.
pub const PAUSE_RECEIPT_SCHEMA: &str = "aiperf.eval.pause-receipt/1";
/// Native result receipt version.
pub const RESULT_RECEIPT_SCHEMA: &str = "aiperf.eval.result-receipt/1";
/// Native resource release receipt version.
pub const RELEASE_RECEIPT_SCHEMA: &str = "aiperf.eval.release-receipt/1";
/// Operator's restricted no-execution admission receipt version.
pub const NO_EXECUTION_SCHEMA: &str = "aiperf.eval.no-execution-receipt/1";
/// Trusted writer identity, independent of the names of retained task Pods.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct WriterIdentity {
    /// Operator-owned native writer epoch.
    pub epoch: u64,
    /// Exact native-role Pod UID.
    pub pod_uid: String,
}

impl WriterIdentity {
    /// Checks shape, not live fencing or Lease ownership.
    pub fn validate(&self) -> Result<(), ContractError> {
        if self.epoch == 0 || !is_uid(&self.pod_uid) {
            return Err(ContractError::Receipt);
        }
        Ok(())
    }
}

/// Content-free coverage; pending/unknown work never becomes a fabricated scored zero.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct EvalCoverage {
    /// Fixed selected trial count.
    pub requested: u64,
    /// Active executions; a subset of no_terminal.
    pub inflight: u64,
    /// Accepted task terminals, scored or unscored.
    pub terminal: u64,
    /// Accepted numeric scores; a subset of terminal.
    pub scored: u64,
    /// Explicitly excluded trials, disjoint from task terminals.
    pub excluded: u64,
    /// Trials without an accepted terminal, including queued or quarantined work.
    pub no_terminal: u64,
}

impl EvalCoverage {
    /// Checks the exact coverage partition without inferring missing outcomes.
    pub fn validate(&self) -> Result<(), ContractError> {
        let partition = self
            .terminal
            .checked_add(self.excluded)
            .and_then(|count| count.checked_add(self.no_terminal));
        if partition != Some(self.requested)
            || self.scored > self.terminal
            || self.inflight > self.no_terminal
        {
            return Err(ContractError::Receipt);
        }
        Ok(())
    }
}

/// Identity every native receipt binds before its schema-specific evidence is consumed.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ReceiptBinding {
    /// Exact AIPerfEval CR UID.
    pub eval_uid: String,
    /// Accepted semantic spec identity.
    pub spec_sha256: String,
    /// Exact allocation descriptor identity.
    pub slot_sha256: String,
    /// Writer that sealed the referenced protected evidence.
    pub sealing_writer: WriterIdentity,
    /// Current admitted publisher; must equal the sealed writer in the initial MVP.
    pub publishing_writer: WriterIdentity,
}

impl ReceiptBinding {
    /// Checks bounded shape and exact same-writer publication for the initial controller.
    pub fn validate(&self) -> Result<(), ContractError> {
        self.sealing_writer.validate()?;
        self.publishing_writer.validate()?;
        if !is_uid(&self.eval_uid)
            || !is_sha256(&self.spec_sha256)
            || !is_sha256(&self.slot_sha256)
            || self.publishing_writer != self.sealing_writer
        {
            return Err(ContractError::Receipt);
        }
        Ok(())
    }
}

/// Immutable observation prepared before an exact stopped engine may continue.
/// Presence proves only persistence, not that the allowance offset was applied.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PauseReceipt {
    /// Must equal [`PAUSE_RECEIPT_SCHEMA`].
    pub schema: String,
    /// Exact current writer; another writer cannot substitute its own identity.
    pub binding: ReceiptBinding,
    /// Full-width sequence unique within this writer incarnation.
    pub sequence: u64,
    /// Observational UTC converted from the supervisor's stable clock anchor.
    pub stopped_at_utc_ns: i64,
    /// Conservative confirmed stopped duration; extra persistence wait is not credited.
    pub excluded_ns: i64,
}

impl PauseReceipt {
    /// Checks bounded shape, not actual offset application or writer fencing.
    pub fn validate(&self) -> Result<(), ContractError> {
        self.binding.validate()?;
        if self.schema != PAUSE_RECEIPT_SCHEMA || self.sequence == 0 || self.excluded_ns < 0 {
            return Err(ContractError::Receipt);
        }
        Ok(())
    }

    /// Stable create-only API name bound to the exact writer and sequence.
    pub fn object_name(&self) -> Result<String, ContractError> {
        self.validate()?;
        let identity = crate::kube::deployment::contracts::contract_digest(&(
            &self.binding.eval_uid,
            &self.binding.sealing_writer,
        ))?;
        Ok(format!(
            "ae-{}-pause-{:020}",
            &identity[..32],
            self.sequence
        ))
    }
}

/// Result terminal classification; it is not inferred from Pod phase or process exit code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ResultDisposition {
    /// Declared scheduling/retry policy finished.
    Completed,
    /// Run-level failure, not an invented verifier score.
    Failed,
    /// Explicit user cancellation was sealed.
    Cancelled,
}

/// Immutable API evidence of an already-durable result seal.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ResultReceipt {
    /// Must equal [`RESULT_RECEIPT_SCHEMA`].
    pub schema: String,
    /// CR, allocation and writer identity.
    pub binding: ReceiptBinding,
    /// Digest of the protected durable result seal.
    pub seal_sha256: String,
    /// Exact immutable public generation bound by that seal.
    pub report: ReportPointer,
    /// Complete ordered journal prefix lineage consumed by that result projection.
    pub journal_prefixes: Vec<JournalPrefix>,
    /// Custody ledger digest at seal time; later cleanup is separate evidence.
    pub custody_sha256: String,
    /// Truthful accepted/excluded/unresolved coverage.
    pub coverage: EvalCoverage,
    /// Required terminal classification.
    pub disposition: ResultDisposition,
    /// Known unreleased task ownership entries; nonzero does not invalidate ResultsSealed.
    pub cleanup_unresolved: u64,
    /// Digest of the bounded complete unresolved-identity manifest, including the empty case.
    pub cleanup_manifest_sha256: String,
}

impl ResultReceipt {
    /// Validates receipt shape; callers must additionally bind the live CR/slot/writer.
    pub fn validate(&self) -> Result<(), ContractError> {
        self.binding.validate()?;
        self.coverage.validate()?;
        if self.schema != RESULT_RECEIPT_SCHEMA
            || !is_sha256(&self.seal_sha256)
            || !is_sha256(&self.custody_sha256)
            || !is_sha256(&self.cleanup_manifest_sha256)
            || self.report.schema != POINTER_SCHEMA
            || !is_sha256(&self.report.manifest_sha256)
            || self.coverage.inflight != 0
            || self.journal_prefixes.is_empty()
            || self.journal_prefixes.len() > 1024
        {
            return Err(ContractError::Receipt);
        }
        let mut previous = None;
        for prefix in &self.journal_prefixes {
            if !is_sha256(&prefix.content.sha256)
                || prefix.content.bytes == 0
                || prefix.content.bytes > 1 << 30
                || previous.is_none() && prefix.generation != 0
                || previous.is_some_and(|value| prefix.generation <= value)
            {
                return Err(ContractError::Receipt);
            }
            previous = Some(prefix.generation);
        }
        Ok(())
    }
}

/// Immutable evidence that all create intents and exact-owned resources were reconciled.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ReleaseReceipt {
    /// Must equal [`RELEASE_RECEIPT_SCHEMA`].
    pub schema: String,
    /// CR, allocation and writer identity.
    pub binding: ReceiptBinding,
    /// Final protected custody ledger digest, including qualified per-resource release proofs.
    pub custody_sha256: String,
    /// Digest of the complete durable per-resource release-proof manifest.
    pub release_manifest_sha256: String,
    /// Number of exact resources accounted for by that manifest.
    pub released_resources: u64,
    /// Must be zero; receipt presence cannot hide pending create intents.
    pub pending_creates: u64,
    /// Must be zero; result sealing alone never releases a slot.
    pub unresolved_resources: u64,
}

impl ReleaseReceipt {
    /// Checks complete release; live receipt origin and protected evidence need separate validation.
    pub fn validate(&self) -> Result<(), ContractError> {
        self.binding.validate()?;
        if self.schema != RELEASE_RECEIPT_SCHEMA
            || !is_sha256(&self.custody_sha256)
            || !is_sha256(&self.release_manifest_sha256)
            || self.pending_creates != 0
            || self.unresolved_resources != 0
        {
            return Err(ContractError::Receipt);
        }
        Ok(())
    }
}

/// Typed admission cause for a run that never started a native execution owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AdmissionCause {
    /// User cancelled before native execution started.
    Cancelled,
    /// CR deletion requested before native execution started.
    Deleted,
    /// Immutable inputs or deployment prerequisites were definitively refused.
    Refused,
}

/// Restricted operator seal for a proven no-execution admission path; never task results.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct NoExecutionReceipt {
    /// Must equal [`NO_EXECUTION_SCHEMA`].
    pub schema: String,
    /// Exact AIPerfEval UID.
    pub eval_uid: String,
    /// Accepted semantic spec identity; absent when no semantic admission occurred.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec_sha256: Option<String>,
    /// Submitted strict spec identity when semantic admission was not established.
    /// Exactly one of this and spec_sha256 is required.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub submitted_spec_sha256: Option<String>,
    /// Exact immutable input manifest identity.
    pub input_manifest_sha256: String,
    /// Last intended writer epoch; zero when no role was ever intended.
    pub writer_epoch: u64,
    /// Closed admission cause, without authored diagnostic text.
    pub cause: AdmissionCause,
    /// Digest of complete intent reconciliation and qualified never-started/release observations.
    pub cleanup_manifest_sha256: String,
    /// Must be true and independently established from exact recorded role identities.
    pub no_execution: bool,
    /// Must be zero before the admission finalizer/claim may release.
    pub unresolved_resources: u64,
}

impl NoExecutionReceipt {
    /// Validates restricted receipt shape, not the operator's live proof obligations.
    pub fn validate(&self) -> Result<(), ContractError> {
        let has_valid_spec_identity = match (&self.spec_sha256, &self.submitted_spec_sha256) {
            (Some(digest), None) | (None, Some(digest)) => is_sha256(digest),
            _ => false,
        };
        if self.schema != NO_EXECUTION_SCHEMA
            || !is_uid(&self.eval_uid)
            || !has_valid_spec_identity
            || !is_sha256(&self.input_manifest_sha256)
            || !is_sha256(&self.cleanup_manifest_sha256)
            || !self.no_execution
            || self.unresolved_resources != 0
        {
            return Err(ContractError::Receipt);
        }
        Ok(())
    }
}
