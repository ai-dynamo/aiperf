// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Controller-owned atomic checkpointing for recorded-agent replay.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::{self, Display};
use std::fs;
use std::io::Write;
use std::path::Path;

#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;

use serde::{Deserialize, Serialize};

use aiperf_core::model::graph::driver::ReplayTaskIdentity;

use super::{ReplayRunIdentity, TraceTerminalReason};

/// The run's declared topology facts bound into the resume identity: a
/// resumed run with different facts never joins silently — it begins a separately attributed
/// execution segment (the identity check fails closed).
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct ReplayTopologyFacts {
    /// Free-form hardware description, when the source binding declared one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hardware: Option<String>,
    /// The cache-isolation transform identity actually applied to the wire.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_isolation_mode: Option<String>,
    /// The endpoint authority as invoked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint_authority: Option<String>,
    /// The docker daemon locality as observed through the client.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub docker_daemon: Option<String>,
    /// The docker daemon's platform, when it reported one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub docker_platform: Option<String>,
    /// Logical CPUs on the client host, when reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_cpus: Option<u64>,
    /// Total memory bytes on the client host, when reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_memory_bytes: Option<u64>,
    /// Trials replayed simultaneously.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub concurrency: Option<u32>,
}

/// Bounded terminal classification retained in a replay checkpoint.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReplayTaskClassification {
    /// Profiling completed and all expected calls were observed.
    Successful,
    /// The trace reached a terminal failure.
    Failed,
    /// The trace ended without enough evidence to verify completion.
    Partial,
}

/// Controller-folded terminal facts for one replay task.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CompletedReplayTask {
    /// Source manifest ordinal.
    pub manifest_ordinal: usize,
    /// Source recording digest.
    pub source_digest: String,
    /// Resolved request-profile digest.
    pub request_profile_digest: String,
    /// Resolved environment recipe digest.
    pub environment_digest: String,
    /// Successful profiling model-call count.
    pub successful_call_count: u64,
    /// Terminal task classification.
    pub classification: ReplayTaskClassification,
    /// Successful terminal reason observed by the replay runtime. Absent reads
    /// as `exhausted`, which keeps the fail-closed exhausted-count requirement.
    #[serde(default)]
    pub terminal_reason: TraceTerminalReason,
    /// Inclusive per-record artifact offset at task start.
    #[serde(default)]
    pub artifact_offset_start: u64,
    /// Exclusive per-record artifact offset at task end.
    #[serde(default)]
    pub artifact_offset_end: u64,
    /// Fidelity annotations collected from the program's comparability
    /// annotations at fold time (`serialized_async`, `unknown_think_time`,
    /// `verify_incomplete`): the measurement is numerically valid but
    /// deviates from faithful replay, so the run's reports label it rather
    /// than conceal the narrowing.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fidelity_annotations: Vec<String>,
    /// The bounded, content-free cause of this task's trial-local failure
    /// (the typed stage + cause diagnostic; string-matched classification
    /// has no standing). Absent for successful tasks and for failures
    /// outside the bounded trial-local vocabulary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_cause: Option<crate::graph::errors::TraceFailureCause>,
}

impl CompletedReplayTask {
    /// Build verified successful terminal facts.
    #[must_use]
    pub fn successful(
        manifest_ordinal: usize,
        source_digest: impl Into<String>,
        request_profile_digest: impl Into<String>,
        environment_digest: impl Into<String>,
        successful_call_count: u64,
    ) -> Self {
        Self {
            manifest_ordinal,
            source_digest: source_digest.into(),
            request_profile_digest: request_profile_digest.into(),
            environment_digest: environment_digest.into(),
            successful_call_count,
            classification: ReplayTaskClassification::Successful,
            terminal_reason: TraceTerminalReason::Exhausted,
            artifact_offset_start: 0,
            artifact_offset_end: 0,
            fidelity_annotations: Vec::new(),
            failure_cause: None,
        }
    }

    /// Build an incomplete terminal fact which must always rerun on resume.
    #[must_use]
    pub fn partial(
        manifest_ordinal: usize,
        source_digest: impl Into<String>,
        request_profile_digest: impl Into<String>,
        environment_digest: impl Into<String>,
        successful_call_count: u64,
    ) -> Self {
        Self {
            classification: ReplayTaskClassification::Partial,
            ..Self::successful(
                manifest_ordinal,
                source_digest,
                request_profile_digest,
                environment_digest,
                successful_call_count,
            )
        }
    }

    /// Whether this terminal fact is sufficient to skip a task on resume.
    #[must_use]
    pub fn is_verified_success_for(
        &self,
        _task: &ReplayTaskIdentity,
        manifest_ordinal: usize,
        source_digest: &str,
        request_profile_digest: &str,
        expected_call_count: u64,
    ) -> bool {
        self.classification == ReplayTaskClassification::Successful
            && self.manifest_ordinal == manifest_ordinal
            && self.source_digest == source_digest
            && self.request_profile_digest == request_profile_digest
            && self.terminal_reason.verifies_success(
                true,
                self.successful_call_count,
                expected_call_count,
            )
    }
}

/// Persistent controller-owned replay progress.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayCheckpoint {
    /// Opaque replay-run identity and protected namespace state.
    pub run: ReplayRunIdentity,
    /// Manifest digest copied to the checkpoint header for fail-closed loading.
    pub manifest_digest: String,
    /// Completed bounded terminal facts keyed by stable task identity.
    pub completed: BTreeMap<ReplayTaskIdentity, CompletedReplayTask>,
    /// The declared topology facts bound into the resume identity: a resumed
    /// run with different facts never joins silently — the join is refused, and an
    /// accepted resume of an unfinished run is a separately attributed
    /// execution segment, never a silent average.
    pub topology_facts: ReplayTopologyFacts,
    /// The 1-based execution-segment ordinal: 1 for the initial run, one
    /// higher per accepted resume that skipped verified-successful trials.
    /// A run whose top-level artifacts were written by a later segment does
    /// not cover the checkpoint's completed set, so comparison marks its
    /// metric families undetermined (`resumed_segment`) rather than
    /// presenting one segment's metrics beside whole-run denominators.
    pub segment_count: u32,
}

impl ReplayCheckpoint {
    /// Start an empty checkpoint before warmup or profiling begins.
    #[must_use]
    pub fn new(run: ReplayRunIdentity, manifest_digest: impl Into<String>) -> Self {
        Self {
            run,
            manifest_digest: manifest_digest.into(),
            completed: BTreeMap::new(),
            topology_facts: ReplayTopologyFacts::default(),
            segment_count: 1,
        }
    }

    /// Record that an accepted resume opens a new execution segment. The
    /// caller invokes this once, after the identity check passes and the
    /// unfinished-trial filter still leaves work, and persists the
    /// checkpoint before any resumed work runs: even a crashed segment then
    /// records that the run's top-level artifacts are segment-scoped. A
    /// resume that skipped nothing covers the whole run and never
    /// increments; a no-op resume never writes the checkpoint at all.
    pub fn begin_resumed_segment(&mut self) {
        self.segment_count = self.segment_count.saturating_add(1);
    }

    /// Bind the run's declared topology facts into the resume identity.
    #[must_use]
    pub fn with_topology_facts(mut self, facts: ReplayTopologyFacts) -> Self {
        self.topology_facts = facts;
        self
    }

    /// Add one completed task for test and single-owner controller composition.
    #[must_use]
    pub fn with_completed(
        mut self,
        task: ReplayTaskIdentity,
        completed: CompletedReplayTask,
    ) -> Self {
        self.completed.insert(task, completed);
        self
    }

    /// Persist the complete checkpoint by atomic replacement.
    pub fn write_atomic(&self, path: &Path) -> Result<(), ReplayResumeError> {
        let identity = self.run.checkpoint_identity().ok_or_else(|| {
            ReplayResumeError::new("checkpoint identity is missing persistent replay fields")
        })?;
        let disk = ReplayCheckpointDisk {
            version: CHECKPOINT_SCHEMA_VERSION,
            run_id: identity.run_id.clone(),
            replay_root_digest: identity.replay_root_digest.clone(),
            manifest_digest: identity.manifest_digest.clone(),
            recording_digests: identity.recording_digests.clone(),
            request_profile_digests: identity.request_profile_digests.clone(),
            environment_digests: identity.environment_digests.clone(),
            cache_namespace: identity.cache_namespace.clone(),
            topology_facts: self.topology_facts.clone(),
            segment_count: self.segment_count,
            completed: CheckpointTasks(
                self.completed
                    .iter()
                    .map(|(identity, completed)| CheckpointTask {
                        identity: identity.clone(),
                        completed: completed.clone(),
                    })
                    .collect(),
            ),
        };
        let bytes = serde_json::to_vec(&disk).map_err(|error| {
            ReplayResumeError::new(format!("serializing replay checkpoint: {error}"))
        })?;
        let parent = path
            .parent()
            .ok_or_else(|| ReplayResumeError::new("checkpoint path has no parent"))?;
        fs::create_dir_all(parent).map_err(|error| {
            ReplayResumeError::new(format!("creating checkpoint directory: {error}"))
        })?;
        let temporary = path.with_extension("tmp");
        let mut file = fs::File::create(&temporary).map_err(|error| {
            ReplayResumeError::new(format!("creating replay checkpoint: {error}"))
        })?;
        #[cfg(unix)]
        file.set_permissions(fs::Permissions::from_mode(0o600))
            .map_err(|error| {
                ReplayResumeError::new(format!("protecting replay checkpoint: {error}"))
            })?;
        file.write_all(&bytes).map_err(|error| {
            ReplayResumeError::new(format!("writing replay checkpoint: {error}"))
        })?;
        file.sync_all().map_err(|error| {
            ReplayResumeError::new(format!("syncing replay checkpoint: {error}"))
        })?;
        fs::rename(&temporary, path).map_err(|error| {
            ReplayResumeError::new(format!("replacing replay checkpoint: {error}"))
        })?;
        fs::File::open(parent)
            .and_then(|directory| directory.sync_all())
            .map_err(|error| {
                ReplayResumeError::new(format!("syncing replay checkpoint directory: {error}"))
            })
    }

    /// Load a checkpoint and reject mismatched persistent identity.
    pub fn read_for_resume(
        path: &Path,
        run: &ReplayRunIdentity,
        current_topology_facts: &ReplayTopologyFacts,
    ) -> Result<Self, ReplayResumeError> {
        let bytes = fs::read(path).map_err(|error| {
            ReplayResumeError::new(format!("reading replay checkpoint: {error}"))
        })?;
        let disk = decode_checkpoint_disk(&bytes)?;
        let checkpoint = Self {
            run: ReplayRunIdentity::for_checkpoint_with_environment(
                disk.run_id,
                disk.replay_root_digest,
                disk.manifest_digest.clone(),
                disk.recording_digests,
                disk.request_profile_digests,
                disk.environment_digests,
                disk.cache_namespace,
            ),
            manifest_digest: disk.manifest_digest,
            completed: completed_map(disk.completed.0)?,
            topology_facts: disk.topology_facts,
            segment_count: disk.segment_count,
        };
        checkpoint.validate_resume(run, current_topology_facts)?;
        Ok(checkpoint)
    }

    /// Recover the protected run id and namespace from disk before validating a resumed run.
    ///
    /// A second unseeded invocation cannot reproduce the namespace by minting it
    /// again, so the controller must build its comparison identity from this
    /// protected checkpoint value.
    pub fn restore_run_identity(
        path: &Path,
        replay_root_digest: impl Into<String>,
        manifest_digest: impl Into<String>,
        recording_digests: BTreeMap<String, String>,
        request_profile_digests: BTreeMap<String, String>,
        environment_digests: BTreeMap<String, String>,
    ) -> Result<ReplayRunIdentity, ReplayResumeError> {
        let checkpoint = Self::read(path)?;
        let identity = checkpoint.run.checkpoint_identity().ok_or_else(|| {
            ReplayResumeError::IdentityMismatch("checkpoint has no persistent identity".into())
        })?;
        Ok(ReplayRunIdentity::for_checkpoint_with_environment(
            identity.run_id.clone(),
            replay_root_digest,
            manifest_digest,
            recording_digests,
            request_profile_digests,
            environment_digests,
            identity.cache_namespace.clone(),
        ))
    }

    fn read(path: &Path) -> Result<Self, ReplayResumeError> {
        let bytes = fs::read(path).map_err(|error| {
            ReplayResumeError::new(format!("reading replay checkpoint: {error}"))
        })?;
        let disk = decode_checkpoint_disk(&bytes)?;
        Ok(Self {
            run: ReplayRunIdentity::for_checkpoint_with_environment(
                disk.run_id,
                disk.replay_root_digest,
                disk.manifest_digest.clone(),
                disk.recording_digests,
                disk.request_profile_digests,
                disk.environment_digests,
                disk.cache_namespace,
            ),
            manifest_digest: disk.manifest_digest,
            completed: completed_map(disk.completed.0)?,
            topology_facts: disk.topology_facts,
            segment_count: disk.segment_count,
        })
    }

    /// Reject any resume trial with a changed root, source, profile, or namespace.
    /// A changed topology fact refuses the join: the resumed work begins a
    /// separately attributed segment, never a silent average.
    pub fn validate_resume(
        &self,
        run: &ReplayRunIdentity,
        current_topology_facts: &ReplayTopologyFacts,
    ) -> Result<(), ReplayResumeError> {
        let Some(saved) = self.run.checkpoint_identity() else {
            return Err(ReplayResumeError::IdentityMismatch(
                "checkpoint has no persistent identity".into(),
            ));
        };
        let Some(current) = run.checkpoint_identity() else {
            return Err(ReplayResumeError::IdentityMismatch(
                "resume run has no persistent identity".into(),
            ));
        };
        if saved.run_id != current.run_id
            || saved.replay_root_digest != current.replay_root_digest
            || saved.manifest_digest != current.manifest_digest
            || saved.recording_digests != current.recording_digests
            || saved.request_profile_digests != current.request_profile_digests
            || saved.environment_digests != current.environment_digests
            || saved.cache_namespace != current.cache_namespace
            || self.manifest_digest != current.manifest_digest
            || self.topology_facts != *current_topology_facts
        {
            return Err(ReplayResumeError::IdentityMismatch(
                "recorded-agent replay identity changed".into(),
            ));
        }
        Ok(())
    }

    /// Return true only for an exact, successful, fully verified prior task.
    #[must_use]
    pub fn should_skip(
        &self,
        task: &ReplayTaskIdentity,
        manifest_ordinal: usize,
        source_digest: &str,
        request_profile_digest: &str,
        expected_call_count: u64,
    ) -> bool {
        self.completed.get(task).is_some_and(|completed| {
            completed.is_verified_success_for(
                task,
                manifest_ordinal,
                source_digest,
                request_profile_digest,
                expected_call_count,
            )
        })
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ReplayCheckpointDisk {
    version: u8,
    run_id: String,
    replay_root_digest: String,
    manifest_digest: String,
    recording_digests: BTreeMap<String, String>,
    request_profile_digests: BTreeMap<String, String>,
    #[serde(default)]
    environment_digests: BTreeMap<String, String>,
    cache_namespace: String,
    #[serde(default)]
    topology_facts: ReplayTopologyFacts,
    /// The execution-segment ordinal: 1 for a fresh run, incremented by each
    /// accepted resume segment.
    segment_count: u32,
    completed: CheckpointTasks,
}

#[derive(Deserialize)]
struct ReplayCheckpointSchema {
    version: u8,
}

/// The checkpoint schema version this binary writes and reads.
const CHECKPOINT_SCHEMA_VERSION: u8 = 1;

fn decode_checkpoint_disk(bytes: &[u8]) -> Result<ReplayCheckpointDisk, ReplayResumeError> {
    let schema: ReplayCheckpointSchema = serde_json::from_slice(bytes).map_err(|error| {
        ReplayResumeError::new(format!("parsing replay checkpoint schema: {error}"))
    })?;
    if schema.version != CHECKPOINT_SCHEMA_VERSION {
        return Err(ReplayResumeError::new(format!(
            "unsupported replay checkpoint schema version {}",
            schema.version
        )));
    }
    serde_json::from_slice(bytes)
        .map_err(|error| ReplayResumeError::new(format!("parsing replay checkpoint: {error}")))
}

fn completed_map(
    completed: Vec<CheckpointTask>,
) -> Result<BTreeMap<ReplayTaskIdentity, CompletedReplayTask>, ReplayResumeError> {
    let mut entries = BTreeMap::new();
    for entry in completed {
        if entries
            .insert(entry.identity.clone(), entry.completed)
            .is_some()
        {
            return Err(ReplayResumeError::new(format!(
                "replay checkpoint contains duplicate task identity {}:{}",
                entry.identity.adapter, entry.identity.task_id
            )));
        }
    }
    Ok(entries)
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct CheckpointTask {
    identity: ReplayTaskIdentity,
    completed: CompletedReplayTask,
}

/// Checkpoint task entries, written and read as a vector.
#[derive(Deserialize, Serialize)]
struct CheckpointTasks(Vec<CheckpointTask>);

/// Failure loading, writing, or validating persistent replay state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReplayResumeError {
    /// Persisted replay identity does not match the proposed resume run.
    IdentityMismatch(String),
    /// A checkpoint filesystem or encoding operation failed.
    Other(String),
}

impl ReplayResumeError {
    fn new(message: impl Into<String>) -> Self {
        Self::Other(message.into())
    }
}

impl Display for ReplayResumeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IdentityMismatch(message) | Self::Other(message) => formatter.write_str(message),
        }
    }
}

impl Error for ReplayResumeError {}
