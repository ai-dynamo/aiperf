// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native client count/identity/usage reconciliation, off the scoring path.
//! Counts include cancelled calls; matched counts do not mean complete content.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, Read};
use std::path::Path;

use aiperf_core::model::agent::trajectory::AgentOutcome;
use aiperf_core::model::agent::trajectory::TrajectoryEvent;
use aiperf_core::model::agent::trajectory::TrajectoryRecord;
use aiperf_core::model::agent::trajectory::Usage;
use aiperf_core::model::metrics::captured::CapturedRecord;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use uuid::Uuid;

use super::RawArtifactLabel;

/// Count/identity reconciliation for the client plane, never a score verdict.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClientReconciliation {
    /// Whether all available counts, identities and completed-call usage agree.
    pub status: ReconciliationStatus,
    /// Issued calls, including cancelled calls and delegated subtree calls.
    pub model_calls: u64,
    /// Finalized standard records.
    pub records: u64,
    /// Published raw rows (request-only rows included).
    pub raw_rows: u64,
    /// Finalized records explicitly skipped for a missing payload.
    pub rows_skipped: u64,
    /// Raw rows retaining the request but no absorbed transport exchange.
    /// Their shared metadata still describes metric settlement.
    pub request_only_rows: u64,
    /// Completed trajectory calls checked by UUID and server-reported usage.
    pub completed_calls: u64,
    /// Closed reasons for a mismatch, sorted and unique.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasons: Vec<ReconciliationReason>,
}

/// Reconciliation is independent of content completeness and classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReconciliationStatus {
    /// Counts, identities and usage agree; raw coverage can still be partial.
    Matched,
    /// Counts/identities/usage disagree or required evidence is unavailable.
    Mismatched,
}

/// Closed, content-free reconciliation diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReconciliationReason {
    /// Issued-call counter differs from finalized record count.
    ModelCallCount,
    /// Standard record UUIDs are not unique.
    RecordIdentity,
    /// Published raw rows plus explicit skips do not equal finalized records.
    RawCount,
    /// A completed call does not join exactly once to a writable raw row.
    RawIdentity,
    /// A completed trajectory UUID is duplicate or absent from standard records.
    CompletedIdentity,
    /// Completed trajectory token usage differs from server-reported usage.
    Usage,
    /// A completed call lacks required server-reported token counts.
    UsageUnavailable,
    /// The sealed trajectory is absent, unreadable, malformed or digest-invalid.
    TrajectoryUnavailable,
    /// No raw artifact was published.
    ArtifactUnavailable,
}

impl ClientReconciliation {
    pub(super) fn for_trial(
        raw: &RawArtifactLabel,
        records: &[CapturedRecord],
        outcome: Option<&AgentOutcome>,
        trial_dir: &Path,
    ) -> Self {
        let mut reasons = BTreeSet::new();
        let mut by_uuid = BTreeMap::new();
        let mut writable = BTreeSet::new();
        let mut request_only_rows = 0;
        for record in records {
            if by_uuid.insert(record.uuid, record).is_some() {
                reasons.insert(ReconciliationReason::RecordIdentity);
            }
            if let Some(exchange) = &record.raw
                && (!exchange.request_payload.is_empty()
                    || exchange.record.raw_omitted_due_to_resource_limit)
            {
                writable.insert(record.uuid);
                if raw.digest.is_some() && exchange.record.end_ns.is_none() {
                    request_only_rows += 1;
                }
            }
        }
        let model_calls = outcome.map_or(0, |outcome| u64::from(outcome.counters.model_calls));
        if model_calls != records.len() as u64 {
            reasons.insert(ReconciliationReason::ModelCallCount);
        }
        if raw.rows.checked_add(raw.rows_skipped) != Some(records.len() as u64)
            || (raw.digest.is_some() && raw.rows != writable.len() as u64)
        {
            reasons.insert(ReconciliationReason::RawCount);
        }
        if raw.digest.is_none() {
            reasons.insert(ReconciliationReason::ArtifactUnavailable);
        }
        let mut completed_calls = 0;
        match completed_calls_from_trajectory(trial_dir, outcome) {
            Ok(calls) => {
                let mut completed = BTreeSet::new();
                for (uuid, usage) in calls {
                    completed_calls += 1;
                    if !completed.insert(uuid) || !by_uuid.contains_key(&uuid) {
                        reasons.insert(ReconciliationReason::CompletedIdentity);
                    }
                    if !writable.contains(&uuid) || raw.digest.is_none() {
                        reasons.insert(ReconciliationReason::RawIdentity);
                    }
                    if let Some(record) = by_uuid.get(&uuid) {
                        let server = record.ingest.usage;
                        // Never turn missing required counts into zero or hide
                        // the agent's u32 clamp behind a matching projection.
                        let (Some(prompt), Some(completion)) =
                            (server.prompt_tokens, server.completion_tokens)
                        else {
                            reasons.insert(ReconciliationReason::UsageUnavailable);
                            continue;
                        };
                        if u64::from(usage.prompt_tokens) != prompt
                            || u64::from(usage.completion_tokens) != completion
                        {
                            reasons.insert(ReconciliationReason::Usage);
                        }
                        match server.prompt_cache_read_tokens {
                            Some(cached) if u64::from(usage.cached_prompt_tokens) != cached => {
                                reasons.insert(ReconciliationReason::Usage);
                            }
                            // Cache detail is optional; the agent ledger defaults
                            // its absence to zero, not a server-reported metric.
                            None if usage.cached_prompt_tokens != 0 => {
                                reasons.insert(ReconciliationReason::UsageUnavailable);
                            }
                            _ => {}
                        }
                    }
                }
            }
            Err(()) => {
                reasons.insert(ReconciliationReason::TrajectoryUnavailable);
            }
        }
        Self {
            status: if reasons.is_empty() {
                ReconciliationStatus::Matched
            } else {
                ReconciliationStatus::Mismatched
            },
            model_calls,
            records: records.len() as u64,
            raw_rows: raw.rows,
            rows_skipped: raw.rows_skipped,
            request_only_rows,
            completed_calls,
            reasons: reasons.into_iter().collect(),
        }
    }
}

/// Stream the sealed log with its existing per-record write envelope, not a
/// tighter total-file cap. Never read blobs or raw.jsonl. Errors expose no body.
fn completed_calls_from_trajectory(
    trial_dir: &Path,
    outcome: Option<&AgentOutcome>,
) -> Result<Vec<(Uuid, Usage)>, ()> {
    let Some(reference) = outcome.and_then(|outcome| outcome.trajectory.as_ref()) else {
        return if outcome.is_none_or(|outcome| outcome.counters.model_calls == 0) {
            Ok(Vec::new())
        } else {
            Err(())
        };
    };
    let file =
        aiperf_core::fsio::artifact_file::open_no_follow(&trial_dir.join("trajectory.jsonl"))
            .map_err(|_| ())?;
    let mut reader = std::io::BufReader::new(file);
    let mut line = Vec::new();
    let mut hasher = Sha256::new();
    let mut seq = 0;
    let mut completed = Vec::new();
    loop {
        line.clear();
        let read = (&mut reader)
            .take(aiperf_core::model::agent::trajectory::MAX_INLINE_RECORD_BYTES as u64 + 2)
            .read_until(b'\n', &mut line)
            .map_err(|_| ())?;
        if read == 0 {
            break;
        }
        if line.len() > aiperf_core::model::agent::trajectory::MAX_INLINE_RECORD_BYTES + 1
            || line.last() != Some(&b'\n')
            || seq >= reference.records
        {
            return Err(());
        }
        hasher.update(&line);
        let record: TrajectoryRecord = serde_json::from_slice(&line).map_err(|_| ())?;
        if record.seq != seq {
            return Err(());
        }
        seq += 1;
        if let TrajectoryEvent::ModelCallCompleted(call) = record.event {
            completed.push((call.record_uuid, call.usage));
        }
    }
    if seq != reference.records || format!("{:x}", hasher.finalize()) != reference.sha256 {
        return Err(());
    }
    Ok(completed)
}
