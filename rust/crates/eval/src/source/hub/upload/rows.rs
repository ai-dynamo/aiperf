// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Upload write-plane row DTOs (oracle upload-client rows and generated
//! column sets), pinned at
//! `bfc6c005e9a572ba22fd7e2d3b414bf014ae1ab0`.
//!
//! Two field classes must not be conflated:
//!
//! * **Omitted-when-absent** insert optionals use
//!   `skip_serializing_if = "Option::is_none"`, reproducing the oracle's
//!   omit-when-None semantics field-for-field — load-bearing for
//!   `model.provider` (omission lets the DB default `'unknown'` fire; sending
//!   null violates NOT NULL), `job.org_id` (an
//!   additive column absent from the generated client schema), and the trial
//!   timing/rewards/exception fields.
//! * **Always-serialized nullable** update fields serialize `None` as an
//!   explicit JSON null, never skip: `finalize_trial_artifacts` sends
//!   `trajectory_path: null` when there is no trajectory).
//!
//! Timestamps serialize as the ISO 8601 strings the pinned tree documents
//! carry, including naive job times (oracle `_serialize_row`);
//! UUIDs are hyphenated strings. Field declaration order matches the oracle's
//! dict construction order so the serialized bytes match the committed
//! goldens (`tests/source/goldens/upload/`).

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

/// Decodes a required-but-nullable response field: the key must be present
/// (explicit JSON null decodes to `None`), and its *absence* is a protocol
/// error, never a silent default. The comparison selects every record field
/// explicitly, so a missing key is schema drift on a decision field; a missing or mistyped decision
/// field is a protocol error, not a default.
fn deserialize_present<'de, T, D>(deserializer: D) -> Result<Option<T>, D::Error>
where
    T: Deserialize<'de>,
    D: Deserializer<'de>,
{
    Option::<T>::deserialize(deserializer)
}

/// `upsert_agent` row.
#[derive(Debug, Serialize)]
pub struct AgentInsert {
    /// Agent name.
    pub name: String,
    /// Agent version.
    pub version: String,
}

/// `upsert_model` row.
/// `provider` is omitted when unset so the DB default `'unknown'` fires.
#[derive(Debug, Serialize)]
pub struct ModelInsert {
    /// Model name.
    pub name: String,
    /// Provider, only when the caller specified one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
}

/// `insert_job` row. The base
/// five columns are always sent; the rest are omit-when-absent. `org_id` is
/// the additive column the oracle adds dynamically.
#[derive(Debug, Serialize)]
#[serde(rename = "JobInsert")]
pub struct HarborJobInsert {
    /// Job UUID.
    pub id: String,
    /// Job name.
    pub job_name: String,
    /// ISO 8601 start timestamp (may be naive local time for Harbor jobs).
    pub started_at: String,
    /// Job config column, re-serialized with the oracle's `exclude_defaults`.
    pub config: Value,
    /// `public` or `private`.
    pub visibility: String,
    /// Owner org UUID; absent on a Hub that predates org ownership.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub org_id: Option<String>,
    /// Published archive object path; NULL until finalize.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub archive_path: Option<String>,
    /// Completion timestamp; NULL until finalize.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<String>,
    /// Published log object path; NULL until finalize with a log.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub log_path: Option<String>,
    /// Planned trial count for the viewer's progress hint.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_planned_trials: Option<u64>,
}

/// `finalize_job` update: `archive_path` and
/// `finished_at` always; `log_path` only when a log was uploaded.
#[derive(Debug, Serialize)]
#[serde(rename = "JobFinalize")]
pub struct HarborJobFinalize {
    /// Published job archive object path.
    pub archive_path: String,
    /// RFC 3339 completion timestamp.
    pub finished_at: String,
    /// Published job log object path.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub log_path: Option<String>,
}

/// `update_job_visibility` update.
#[derive(Debug, Serialize)]
#[serde(rename = "JobVisibilityUpdate")]
pub struct HarborJobVisibilityUpdate {
    /// `public` or `private`.
    pub visibility: String,
}

/// `insert_trial` row. The eight
/// identity columns are always sent; `started_at`, `finished_at`, `rewards`,
/// `exception_type` and the eight per-phase timing columns are
/// omit-when-absent in exactly the oracle's `optional` dict order.
#[derive(Debug, Serialize)]
pub struct HarborTrialInsert {
    /// Trial UUID.
    pub id: String,
    /// Trial name.
    pub trial_name: String,
    /// Task name.
    pub task_name: String,
    /// Task content hash: the lock's task digest minus the `sha256:` prefix.
    pub task_content_hash: String,
    /// The whole lock document, re-serialized with the oracle's
    /// `exclude_none` semantics.
    pub lock: Value,
    /// Owning job UUID.
    pub job_id: String,
    /// The upserted agent row's UUID.
    pub agent_id: String,
    /// Trial config column, re-serialized with `exclude_defaults`.
    pub config: Value,
    /// Trial start timestamp.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub started_at: Option<String>,
    /// Trial completion timestamp.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<String>,
    /// Verifier rewards (finite numbers only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rewards: Option<Value>,
    /// Stable exception type when the trial errored.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exception_type: Option<String>,
    /// Environment setup start.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub environment_setup_started_at: Option<String>,
    /// Environment setup end.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub environment_setup_finished_at: Option<String>,
    /// Agent setup start.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub agent_setup_started_at: Option<String>,
    /// Agent setup end.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub agent_setup_finished_at: Option<String>,
    /// Agent execution start.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub agent_execution_started_at: Option<String>,
    /// Agent execution end.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub agent_execution_finished_at: Option<String>,
    /// Verifier start.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verifier_started_at: Option<String>,
    /// Verifier end.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verifier_finished_at: Option<String>,
}

/// `finalize_trial_artifacts` update. Both columns
/// are always sent; `trajectory_path` is an explicit JSON null when there is
/// no trajectory.
#[derive(Debug, Serialize)]
pub struct HarborTrialArtifactsUpdate {
    /// Published trial archive object path.
    pub archive_path: String,
    /// Published direct trajectory object path, or null.
    pub trajectory_path: Option<String>,
}

/// `insert_trial_model` row.
#[derive(Debug, Serialize)]
pub struct HarborTrialModelInsert {
    /// Trial UUID.
    pub trial_id: String,
    /// The upserted model row's UUID.
    pub model_id: String,
    /// Input tokens including cached tokens.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_input_tokens: Option<u64>,
    /// Cached tokens.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_cache_tokens: Option<u64>,
    /// Output tokens.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_output_tokens: Option<u64>,
    /// Total USD cost.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
}

/// The full-record job probe row: the job columns the sweep compares
/// (`job_name`, `config`, `n_planned_trials`) plus the start timestamp,
/// `archive_path` finalized sentinel and the fields `finalize_job` writes.
/// Selected columns are required keys: a *missing* key is a protocol error
/// (`deserialize_present` — omission is schema drift on a decision field),
/// while an explicit JSON null is a valid value; additive server columns
/// are tolerated.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename = "JobRecord")]
pub struct HarborJobRecord {
    /// Job UUID.
    pub id: String,
    /// Job name.
    pub job_name: String,
    /// Start timestamp (nullable in the pinned schema).
    #[serde(deserialize_with = "deserialize_present")]
    pub started_at: Option<String>,
    /// Stored job config column.
    pub config: Value,
    /// Current visibility.
    pub visibility: String,
    /// Finalized sentinel: non-NULL once the job archive is published.
    #[serde(deserialize_with = "deserialize_present")]
    pub archive_path: Option<String>,
    /// Completion timestamp.
    #[serde(deserialize_with = "deserialize_present")]
    pub finished_at: Option<String>,
    /// Published log object path.
    #[serde(deserialize_with = "deserialize_present")]
    pub log_path: Option<String>,
    /// Planned trial count.
    #[serde(deserialize_with = "deserialize_present")]
    pub n_planned_trials: Option<u64>,
}

/// The full-record trial probe row: the complete `insert_trial` column set
/// plus the `archive_path`/`trajectory_path` publish fields, read back for
/// the changed-content comparison (a far wider select than the oracle's
/// `id, trial_name, archive_path` probe).
/// Every column is a required key (`deserialize_present`): a missing key is
/// a protocol error, never a silent default.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename = "TrialRecord")]
pub struct HarborTrialRecord {
    /// Trial UUID.
    pub id: String,
    /// Trial name.
    pub trial_name: String,
    /// Task name.
    pub task_name: String,
    /// Task content hash.
    pub task_content_hash: String,
    /// Stored lock column (nullable in the pinned schema).
    #[serde(deserialize_with = "deserialize_present")]
    pub lock: Option<Value>,
    /// Owning job UUID.
    pub job_id: String,
    /// Agent row UUID (nullable in the pinned schema).
    #[serde(deserialize_with = "deserialize_present")]
    pub agent_id: Option<String>,
    /// Stored trial config column.
    pub config: Value,
    /// Trial start timestamp.
    #[serde(deserialize_with = "deserialize_present")]
    pub started_at: Option<String>,
    /// Trial completion timestamp.
    #[serde(deserialize_with = "deserialize_present")]
    pub finished_at: Option<String>,
    /// Stored rewards.
    #[serde(deserialize_with = "deserialize_present")]
    pub rewards: Option<Value>,
    /// Stored exception type.
    #[serde(deserialize_with = "deserialize_present")]
    pub exception_type: Option<String>,
    /// Environment setup start.
    #[serde(deserialize_with = "deserialize_present")]
    pub environment_setup_started_at: Option<String>,
    /// Environment setup end.
    #[serde(deserialize_with = "deserialize_present")]
    pub environment_setup_finished_at: Option<String>,
    /// Agent setup start.
    #[serde(deserialize_with = "deserialize_present")]
    pub agent_setup_started_at: Option<String>,
    /// Agent setup end.
    #[serde(deserialize_with = "deserialize_present")]
    pub agent_setup_finished_at: Option<String>,
    /// Agent execution start.
    #[serde(deserialize_with = "deserialize_present")]
    pub agent_execution_started_at: Option<String>,
    /// Agent execution end.
    #[serde(deserialize_with = "deserialize_present")]
    pub agent_execution_finished_at: Option<String>,
    /// Verifier start.
    #[serde(deserialize_with = "deserialize_present")]
    pub verifier_started_at: Option<String>,
    /// Verifier end.
    #[serde(deserialize_with = "deserialize_present")]
    pub verifier_finished_at: Option<String>,
    /// Finalized sentinel: non-NULL once the archive is published.
    #[serde(deserialize_with = "deserialize_present")]
    pub archive_path: Option<String>,
    /// Published direct trajectory object path.
    #[serde(deserialize_with = "deserialize_present")]
    pub trajectory_path: Option<String>,
}

/// The `trial_model` probe row for the changed-content comparison, read when
/// a model link exists.
#[derive(Debug, Clone, Deserialize)]
pub struct HarborTrialModelRecord {
    /// Trial UUID.
    pub trial_id: String,
    /// Model UUID.
    pub model_id: String,
    /// Input tokens including cached tokens.
    #[serde(deserialize_with = "deserialize_present")]
    pub n_input_tokens: Option<u64>,
    /// Cached tokens.
    #[serde(deserialize_with = "deserialize_present")]
    pub n_cache_tokens: Option<u64>,
    /// Output tokens.
    #[serde(deserialize_with = "deserialize_present")]
    pub n_output_tokens: Option<u64>,
    /// Total USD cost.
    #[serde(deserialize_with = "deserialize_present")]
    pub cost_usd: Option<f64>,
}

/// One `list_my_orgs` entry:
/// `{id, name, display_name, kind, role}` with `kind` `personal` or `team`.
#[derive(Debug, Clone, Deserialize)]
pub struct OrgRecord {
    /// Org UUID.
    pub id: String,
    /// Org name.
    pub name: Option<String>,
    /// Display name.
    pub display_name: Option<String>,
    /// `personal` or `team`.
    pub kind: Option<String>,
    /// The caller's role.
    pub role: Option<String>,
}

/// An existing job's owner org: the FK embed when
/// visible, else the minimal bare-`org_id` record the oracle falls back to
/// when RLS hides the org row.
#[derive(Debug, Clone, Deserialize)]
pub struct OwnerOrg {
    /// Org UUID.
    pub id: String,
    /// Org name, when the embed was visible.
    pub name: Option<String>,
    /// Display name, when the embed was visible.
    pub display_name: Option<String>,
    /// `personal` or `team`, when the embed was visible.
    pub kind: Option<String>,
}

/// One `agent` dimension row, resolved for the identity comparison:
/// the Hub-evidenceable `(name, version)` behind a
/// trial row's `agent_id`.
#[derive(Debug, Clone, Deserialize)]
pub struct AgentRecord {
    /// Agent UUID.
    pub id: String,
    /// Agent name.
    pub name: String,
    /// Agent version.
    pub version: String,
}

/// One `model` dimension row, resolved for the identity comparison.
/// `provider` is a required key (`'unknown'` when
/// the upsert omitted it and the DB default fired).
#[derive(Debug, Clone, Deserialize)]
pub struct ModelRecord {
    /// Model UUID.
    pub id: String,
    /// Model name.
    pub name: String,
    /// Provider (DB-defaulted to `'unknown'` when the upsert omitted it).
    #[serde(deserialize_with = "deserialize_present")]
    pub provider: Option<String>,
}
