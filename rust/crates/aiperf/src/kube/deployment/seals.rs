// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Protected result cuts and independent later release evidence.
//!
//! The native role must revoke admissions and join its trusted workers before
//! taking a result cut. These storage APIs neither establish live Lease authority
//! nor fence a prior writer. Receipt retries retain the original result cut
//! without reprojecting it or substituting a later pause frontier.

use std::io::Read;
use std::path::Path;

use crate::kube::deployment::contracts::{
    contract_digest,
    deployment::EvalBootstrap,
    receipt::{
        EvalCoverage, RELEASE_RECEIPT_SCHEMA, RESULT_RECEIPT_SCHEMA, ReceiptBinding,
        ReleaseReceipt, ResultDisposition, ResultReceipt, WriterIdentity,
    },
};
use aiperf_core::fsio::artifact_file::open_no_follow;
use aiperf_eval::kubernetes::evidence::KubernetesCustodySnapshot;
use aiperf_eval::model::report::generation::{JournalPrefix, PublicBlob, ReportPointer, is_sha256};
use aiperf_eval::runs::reporting::generation::{publish_report_under_lock, read_generation};
use aiperf_eval::runs::scheduler::{RunDirLock, progress::read_report_snapshot};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::kube::deployment::pause::{PauseFrontier, PauseReader};
use crate::kube::deployment::seal_store;

const RESULT_SCHEMA: &str = "aiperf.eval.result-seal/1";
const RELEASE_SCHEMA: &str = "aiperf.eval.release-seal/1";
pub(crate) const RESULT_FILE: &str = "result-seal.json";
const RELEASE_FILE: &str = "release-seal.json";

/// Content-free failures; protected bytes and authored paths never enter diagnostics.
#[derive(Clone, Copy, Debug, thiserror::Error)]
pub enum SealError {
    /// The supplied deployment or custody identity does not match the retained cut.
    #[error("detached eval seal identity mismatch")]
    Binding,
    /// Protected evidence is malformed, incomplete or inconsistent.
    #[error("invalid detached eval seal evidence")]
    Integrity,
    /// A different immutable cut already occupies this identity.
    #[error("conflicting immutable detached eval seal")]
    Conflict,
    /// Durable storage could not be established or verified.
    #[error("detached eval seal storage unavailable")]
    Persistence,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ResultSeal {
    schema: String,
    bootstrap: EvalBootstrap,
    bootstrap_sha256: String,
    writer: WriterIdentity,
    report: ReportPointer,
    journal_prefixes: Vec<JournalPrefix>,
    coverage: EvalCoverage,
    disposition: ResultDisposition,
    custody: KubernetesCustodySnapshot,
    pause: Option<PauseFrontier>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ReleaseSeal {
    schema: String,
    bootstrap: EvalBootstrap,
    bootstrap_sha256: String,
    writer: WriterIdentity,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    result_sha256: Option<String>,
    custody: KubernetesCustodySnapshot,
}

/// An exact durable result cut, not an observation of current progress.
#[derive(Debug)]
pub struct DurableResult {
    seal: ResultSeal,
    sha256: String,
}

/// A separately durable fully qualified resource release cut.
#[derive(Debug)]
pub struct DurableRelease {
    seal: ReleaseSeal,
    sha256: String,
}

/// Inputs retained after trusted execution has quiesced under current authority.
/// Custody must come from the concrete provider, not a quarantine/count estimate.
pub struct ResultCut<'a> {
    /// Exact admitted original bootstrap.
    pub bootstrap: &'a EvalBootstrap,
    /// Downward-API-bound controller identity.
    pub writer: &'a WriterIdentity,
    /// Complete same-lock provider journal projection.
    pub custody: KubernetesCustodySnapshot,
    /// Child's inherited actual applied pause ledger, not persisted proposals.
    pub pauses: &'a PauseReader,
    /// Runtime-established terminal cause, never inferred from task Pod absence.
    pub disposition: ResultDisposition,
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn encode(value: &impl Serialize) -> Result<Vec<u8>, SealError> {
    let bytes = serde_json::to_vec(value).map_err(|_| SealError::Integrity)?;
    if bytes.len() as u64 > seal_store::MAX_SEAL_BYTES {
        return Err(SealError::Integrity);
    }
    Ok(bytes)
}

fn binding(
    bootstrap: &EvalBootstrap,
    sealing_writer: &WriterIdentity,
    publishing_writer: &WriterIdentity,
) -> Result<ReceiptBinding, SealError> {
    let binding = ReceiptBinding {
        eval_uid: bootstrap.eval.uid.clone(),
        spec_sha256: bootstrap.spec_sha256.clone(),
        slot_sha256: bootstrap.spec.runtime.slot.sha256.clone(),
        sealing_writer: sealing_writer.clone(),
        publishing_writer: publishing_writer.clone(),
    };
    binding.validate().map_err(|_| SealError::Binding)?;
    Ok(binding)
}

fn validate_writer(bootstrap: &EvalBootstrap, writer: &WriterIdentity) -> Result<(), SealError> {
    bootstrap.validate().map_err(|_| SealError::Binding)?;
    writer.validate().map_err(|_| SealError::Binding)?;
    if writer.epoch != bootstrap.writer_epoch {
        return Err(SealError::Binding);
    }
    Ok(())
}

fn validate_bootstrap(
    stored: &EvalBootstrap,
    stored_digest: &str,
    current: &EvalBootstrap,
) -> Result<(), SealError> {
    stored.validate().map_err(|_| SealError::Binding)?;
    current.validate().map_err(|_| SealError::Binding)?;
    if contract_digest(stored).map_err(|_| SealError::Integrity)? != stored_digest
        || stored.eval != current.eval
        || stored.submission_namespace != current.submission_namespace
        || stored.spec_sha256 != current.spec_sha256
        || stored.slot != current.slot
        || current.writer_epoch < stored.writer_epoch
    {
        return Err(SealError::Binding);
    }
    Ok(())
}

fn validate_custody(
    bootstrap: &EvalBootstrap,
    custody: &KubernetesCustodySnapshot,
) -> Result<(), SealError> {
    custody.validate().map_err(|_| SealError::Integrity)?;
    if custody.namespace != bootstrap.slot.workload_namespace.name
        || custody.namespace_uid != bootstrap.slot.workload_namespace.uid
    {
        return Err(SealError::Binding);
    }
    Ok(())
}

fn verify_prefix(path: &Path, expected: &PublicBlob, bound: u64) -> Result<(), SealError> {
    if expected.bytes == 0 || expected.bytes > bound || !is_sha256(&expected.sha256) {
        return Err(SealError::Integrity);
    }
    let file = open_no_follow(path).map_err(|_| SealError::Integrity)?;
    let mut reader = file.take(expected.bytes);
    let mut hasher = Sha256::new();
    let mut count = 0_u64;
    let mut buffer = [0_u8; 64 * 1024];
    let mut last = None;
    loop {
        let length = reader.read(&mut buffer).map_err(|_| SealError::Integrity)?;
        if length == 0 {
            break;
        }
        count += length as u64;
        last = Some(buffer[length - 1]);
        hasher.update(&buffer[..length]);
    }
    if count != expected.bytes
        || last != Some(b'\n')
        || format!("{:x}", hasher.finalize()) != expected.sha256
    {
        return Err(SealError::Integrity);
    }
    Ok(())
}

fn verify_custody_prefix(
    root: &Path,
    custody: &KubernetesCustodySnapshot,
) -> Result<(), SealError> {
    verify_prefix(
        &root.join("task-custody.jsonl"),
        &PublicBlob {
            bytes: custody.journal.bytes,
            sha256: custody.journal.sha256.clone(),
        },
        custody.journal.bytes,
    )
}

impl DurableResult {
    /// Original controller-child observed frontier retained by this result cut.
    pub fn pause_frontier(&self) -> Option<PauseFrontier> {
        self.seal.pause
    }

    /// Reconstructs a missing API receipt from the original seal, never current counters.
    /// The caller separately establishes the publisher's live authority/fencing.
    pub fn receipt(&self, publisher: &WriterIdentity) -> Result<ResultReceipt, SealError> {
        let seal = &self.seal;
        let unresolved = seal
            .custody
            .unresolved_resources()
            .map_err(|_| SealError::Integrity)?;
        let receipt = ResultReceipt {
            schema: RESULT_RECEIPT_SCHEMA.to_owned(),
            binding: binding(&seal.bootstrap, &seal.writer, publisher)?,
            seal_sha256: self.sha256.clone(),
            report: seal.report.clone(),
            journal_prefixes: seal.journal_prefixes.clone(),
            custody_sha256: seal.custody.journal.sha256.clone(),
            coverage: seal.coverage.clone(),
            disposition: seal.disposition,
            cleanup_unresolved: unresolved as u64,
            // The full snapshot is a complete manifest, including all unresolved identities.
            cleanup_manifest_sha256: contract_digest(&seal.custody)
                .map_err(|_| SealError::Integrity)?,
        };
        receipt.validate().map_err(|_| SealError::Integrity)?;
        Ok(receipt)
    }
}

fn validate_result_provenance(seal: &ResultSeal) -> Result<(), SealError> {
    match seal.pause {
        Some(frontier)
            if frontier.excluded_ns >= 0
                && (frontier.sequence != 0 || frontier.excluded_ns == 0) =>
        {
            Ok(())
        }
        _ => Err(SealError::Integrity),
    }
}

/// Recovers an existing seal without projecting outcomes, changing current or reading a pause ledger.
pub fn read_result(
    lock: &RunDirLock,
    bootstrap: &EvalBootstrap,
) -> Result<Option<DurableResult>, SealError> {
    let Some(bytes) = seal_store::read(lock, RESULT_FILE)? else {
        return Ok(None);
    };
    let seal: ResultSeal = serde_json::from_slice(&bytes).map_err(|_| SealError::Integrity)?;
    validate_bootstrap(&seal.bootstrap, &seal.bootstrap_sha256, bootstrap)?;
    validate_writer(&seal.bootstrap, &seal.writer)?;
    validate_custody(&seal.bootstrap, &seal.custody)?;
    if seal.schema != RESULT_SCHEMA {
        return Err(SealError::Integrity);
    }
    validate_result_provenance(&seal)?;
    let report = read_generation(lock.root(), &seal.report).map_err(|_| SealError::Integrity)?;
    if report.manifest.projection.journal_prefixes != seal.journal_prefixes {
        return Err(SealError::Integrity);
    }
    let plan = open_no_follow(&lock.root().join("plan.json")).map_err(|_| SealError::Integrity)?;
    let mut plan_bytes = Vec::new();
    plan.take((16 << 20) + 1)
        .read_to_end(&mut plan_bytes)
        .map_err(|_| SealError::Integrity)?;
    if plan_bytes.len() > 16 << 20 || digest(&plan_bytes) != report.manifest.projection.plan_sha256
    {
        return Err(SealError::Integrity);
    }
    for prefix in &seal.journal_prefixes {
        let name = if prefix.generation == 0 {
            "journal.jsonl".to_owned()
        } else {
            format!("journal.{}.jsonl", prefix.generation)
        };
        verify_prefix(&lock.root().join(name), &prefix.content, 1 << 30)?;
    }
    verify_custody_prefix(lock.root(), &seal.custody)?;
    let result = DurableResult {
        seal,
        sha256: digest(&bytes),
    };
    result.receipt(&result.seal.writer)?;
    // Re-establish durability after a prior link/sync failure before any receipt publication.
    seal_store::persist(lock, RESULT_FILE, &bytes)?;
    Ok(Some(result))
}

fn project_result(
    lock: &RunDirLock,
) -> Result<(ReportPointer, Vec<JournalPrefix>, EvalCoverage), SealError> {
    let snapshot = read_report_snapshot(lock.root()).map_err(|_| SealError::Integrity)?;
    let terminal = snapshot
        .progress
        .finished_repetitions
        .checked_sub(snapshot.progress.counts.excluded)
        .ok_or(SealError::Integrity)?;
    let coverage = EvalCoverage {
        requested: snapshot.progress.counts.repetitions as u64,
        inflight: 0,
        terminal: terminal as u64,
        scored: snapshot.progress.counts.scored as u64,
        excluded: snapshot.progress.counts.excluded as u64,
        no_terminal: snapshot
            .progress
            .counts
            .repetitions
            .checked_sub(snapshot.progress.finished_repetitions)
            .ok_or(SealError::Integrity)? as u64,
    };
    coverage.validate().map_err(|_| SealError::Integrity)?;
    let report = publish_report_under_lock(lock).map_err(|_| SealError::Integrity)?;
    if report.manifest.projection.journal_prefixes != snapshot.prefixes {
        return Err(SealError::Integrity);
    }
    Ok((report.pointer, snapshot.prefixes, coverage))
}

/// Captures a result once under retained suite writer custody. Runtime quiescence
/// is a caller obligation; journaled active starts remain no_terminal, not scores.
pub fn seal_result(lock: &RunDirLock, cut: ResultCut<'_>) -> Result<DurableResult, SealError> {
    validate_writer(cut.bootstrap, cut.writer)?;
    if let Some(result) = read_result(lock, cut.bootstrap)? {
        if result.seal.writer != *cut.writer
            || result.seal.bootstrap_sha256
                != contract_digest(cut.bootstrap).map_err(|_| SealError::Binding)?
        {
            return Err(SealError::Conflict);
        }
        return Ok(result);
    }
    validate_custody(cut.bootstrap, &cut.custody)?;
    verify_custody_prefix(lock.root(), &cut.custody)?;
    let (report, journal_prefixes, coverage) = project_result(lock)?;
    let seal = ResultSeal {
        schema: RESULT_SCHEMA.to_owned(),
        bootstrap: cut.bootstrap.clone(),
        bootstrap_sha256: contract_digest(cut.bootstrap).map_err(|_| SealError::Integrity)?,
        writer: cut.writer.clone(),
        report,
        journal_prefixes,
        coverage,
        disposition: cut.disposition,
        custody: cut.custody,
        pause: Some(cut.pauses.frontier().map_err(|_| SealError::Integrity)?),
    };
    let bytes = encode(&seal)?;
    let result = DurableResult {
        seal,
        sha256: digest(&bytes),
    };
    result.receipt(cut.writer)?;
    seal_store::persist(lock, RESULT_FILE, &bytes)?;
    Ok(result)
}

fn validate_independent_release(
    bootstrap: &EvalBootstrap,
    custody: &KubernetesCustodySnapshot,
) -> Result<(), SealError> {
    validate_custody(bootstrap, custody)?;
    if !custody
        .is_fully_released()
        .map_err(|_| SealError::Integrity)?
    {
        return Err(SealError::Integrity);
    }
    Ok(())
}

fn validate_release(
    result: &ResultSeal,
    custody: &KubernetesCustodySnapshot,
) -> Result<(), SealError> {
    validate_independent_release(&result.bootstrap, custody)?;
    if custody.run_id != result.custody.run_id
        || custody.endpoint_fingerprint != result.custody.endpoint_fingerprint
        || custody.provider_writer_epoch != result.custody.provider_writer_epoch
        || custody.resources.len() != result.custody.resources.len()
        || custody.journal.bytes < result.custody.journal.bytes
        || custody.journal.records < result.custody.journal.records
        || (custody.journal.bytes == result.custody.journal.bytes)
            != (custody.journal.records == result.custody.journal.records)
        || custody.journal == result.custody.journal && custody != &result.custody
    {
        return Err(SealError::Integrity);
    }
    for (old, new) in result.custody.resources.iter().zip(&custody.resources) {
        if old.intent_name != new.intent_name
            || old.execution != new.execution
            || old.intent_sha256 != new.intent_sha256
            || old.intent_writer_epoch != new.intent_writer_epoch
            || old.resource_name != new.resource_name
            || old
                .uid
                .as_ref()
                .is_some_and(|uid| new.uid.as_ref() != Some(uid))
            || old
                .node
                .as_ref()
                .is_some_and(|node| new.node.as_ref() != Some(node))
            || old
                .container_id
                .as_ref()
                .is_some_and(|id| new.container_id.as_ref() != Some(id))
        {
            return Err(SealError::Integrity);
        }
    }
    Ok(())
}

impl DurableRelease {
    /// Reconstructs release API evidence without replacing its original sealing writer.
    pub fn receipt(&self, publisher: &WriterIdentity) -> Result<ReleaseReceipt, SealError> {
        let receipt = ReleaseReceipt {
            schema: RELEASE_RECEIPT_SCHEMA.to_owned(),
            binding: binding(&self.seal.bootstrap, &self.seal.writer, publisher)?,
            custody_sha256: self.seal.custody.journal.sha256.clone(),
            release_manifest_sha256: self.sha256.clone(),
            released_resources: self.seal.custody.resources.len() as u64,
            pending_creates: 0,
            unresolved_resources: 0,
        };
        receipt.validate().map_err(|_| SealError::Integrity)?;
        Ok(receipt)
    }
}

/// Reopens a durable qualified release cut, independently of result availability.
/// A stored result binding, when present, must still match its exact original cut.
pub fn read_release(
    lock: &RunDirLock,
    bootstrap: &EvalBootstrap,
) -> Result<Option<DurableRelease>, SealError> {
    let Some(bytes) = seal_store::read(lock, RELEASE_FILE)? else {
        return Ok(None);
    };
    let seal: ReleaseSeal = serde_json::from_slice(&bytes).map_err(|_| SealError::Integrity)?;
    validate_bootstrap(&seal.bootstrap, &seal.bootstrap_sha256, bootstrap)?;
    validate_writer(&seal.bootstrap, &seal.writer)?;
    if seal.schema != RELEASE_SCHEMA {
        return Err(SealError::Integrity);
    }
    if let Some(expected) = &seal.result_sha256 {
        let result = read_result(lock, bootstrap)?.ok_or(SealError::Integrity)?;
        if expected != &result.sha256 {
            return Err(SealError::Integrity);
        }
        binding(&result.seal.bootstrap, &result.seal.writer, &seal.writer)?;
        validate_release(&result.seal, &seal.custody)?;
    } else {
        validate_independent_release(&seal.bootstrap, &seal.custody)?;
    }
    verify_custody_prefix(lock.root(), &seal.custody)?;
    seal_store::persist(lock, RELEASE_FILE, &bytes)?;
    Ok(Some(DurableRelease {
        seal,
        sha256: digest(&bytes),
    }))
}

/// Seals fully qualified cleanup independently of whether a result exists.
/// When a result exists, its complete same-intent lineage remains mandatory.
/// Neither an absent outcome journal nor result availability proves resource release.
pub fn seal_release(
    lock: &RunDirLock,
    bootstrap: &EvalBootstrap,
    writer: &WriterIdentity,
    custody: KubernetesCustodySnapshot,
) -> Result<DurableRelease, SealError> {
    validate_writer(bootstrap, writer)?;
    if let Some(release) = read_release(lock, bootstrap)? {
        return Ok(release);
    }
    let result = read_result(lock, bootstrap)?;
    if let Some(result) = &result {
        binding(&result.seal.bootstrap, &result.seal.writer, writer)?;
        validate_release(&result.seal, &custody)?;
    } else {
        validate_independent_release(bootstrap, &custody)?;
    }
    verify_custody_prefix(lock.root(), &custody)?;
    let seal = ReleaseSeal {
        schema: RELEASE_SCHEMA.to_owned(),
        bootstrap: bootstrap.clone(),
        bootstrap_sha256: contract_digest(bootstrap).map_err(|_| SealError::Integrity)?,
        writer: writer.clone(),
        result_sha256: result.map(|result| result.sha256),
        custody,
    };
    let bytes = encode(&seal)?;
    let release = DurableRelease {
        seal,
        sha256: digest(&bytes),
    };
    release.receipt(writer)?;
    seal_store::persist(lock, RELEASE_FILE, &bytes)?;
    Ok(release)
}

#[cfg(test)]
#[path = "seals_tests.rs"]
mod tests;
