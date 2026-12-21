// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Gold-patch eligibility (`aiperf eval eligibility`).
//!
//! The oracle stage ([`crate::runs::trial::run_oracle_attempt`]) runs each
//! selected task's reference solution once (k = 1) in place of an agent and
//! sends the result through the same freeze → verify path an agent trial
//! takes. A task is **eligible** when that verification reports reward 1;
//! otherwise it is **excluded** with a typed reason, or, when a stage failed
//! on infrastructure, **infrastructure-failed** (its eligibility is unknown,
//! and the document is incomplete).
//!
//! `eligibility.json` (`aiperf.eval.eligibility/3`, Protected) is keyed by
//! the executable lock, the image ledger digest, the verify mode, the
//! verifier egress, [`VERIFIER_VERSION`] and oracle
//! wall-budget policy; a later
//! run with the same key reuses every non-infrastructure verdict (cached)
//! and reruns only the rest. A document with a different key is never
//! overwritten.
//!
//! Exclusions are compared with the pinned known-issues list
//! (`data/swebench-verified-known-issues.json`, versioned with this
//! producer as [`KNOWN_ISSUES_VERSION`]) only for the original immutable
//! executable lock. A matching dataset name is not source identity; every
//! other exclusion is reported as unexplained.

mod diagnostics;

/// Original program evidence identity and descriptor-relative transfer.
pub mod program_evidence;

#[cfg(unix)]
mod oracle_execution;
#[cfg(unix)]
mod oracle_publication;
#[cfg(unix)]
mod oracle_record;
#[cfg(unix)]
mod program_bundle;
#[cfg(unix)]
mod program_inputs;
#[cfg(unix)]
mod program_stream;

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use aiperf_core::model::agent::tool::ToolTermination;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;

use crate::capture::run_config::SandboxConfig;
use crate::execution::task::harbor::BoundHarborTask;
use crate::execution::task::image::TaskImage;
use crate::model::wire::policy::{VerifierEgress, VerifyMode};
use crate::model::wire::task::identity::execution_task_ids;
use crate::model::wire::trial::record::VerifyRecord;
use crate::runs::trial::images::attached_ledger_digest;
use crate::runs::trial::{OracleRun, TrialPlan, TrialServices, run_oracle_attempt};

/// The schema tag of `eligibility.json`.
pub const ELIGIBILITY_SCHEMA: &str = "aiperf.eval.eligibility/3";
/// Pre-release identity of the freeze → verify path.
/// Identity of the freeze → verify path.
pub const VERIFIER_VERSION: &str = "aiperf.eval.verify/0";
/// The known-issues list version this producer reads. The data file carries
/// the same number; a mismatch fails the producer's own tests.
pub const KNOWN_ISSUES_VERSION: u32 = 1;
/// The known-issues list's schema tag.
const KNOWN_ISSUES_SCHEMA: &str = "aiperf.eval.known-issues/1";
/// The pinned known-issues list (Harbor
/// `bf991e490394ef9c3250a6db2bc5cbda903cb4c3`).
pub const KNOWN_ISSUES_JSON: &str = include_str!("data/swebench-verified-known-issues.json");
/// Original canonical V1 lock to which these known-issue annotations are bound.
const KNOWN_ISSUES_LOCK_SHA256: &str =
    "a34f12a992f32b6423ec342baf26741757f152231afe9c366f9039e59097306a";
/// The largest `eligibility.json` read.
const MAX_DOCUMENT_BYTES: u64 = 64 * 1024 * 1024;

/// The pinned known-issues list.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KnownIssues {
    /// Always `aiperf.eval.known-issues/1`.
    pub schema: String,
    /// The list's version; equals [`KNOWN_ISSUES_VERSION`].
    pub version: u32,
    /// The producer that reads this list.
    pub producer: String,
    /// The Harbor dataset name the list applies to.
    pub dataset: String,
    /// Where the list was taken from.
    pub source: KnownIssuesSource,
    /// Tasks whose oracle fails deterministically.
    pub deterministic_oracle_failures: Vec<KnownIssue>,
    /// Tasks whose oracle passes or times out depending on the host; either
    /// verdict is accepted.
    pub timeout_dependent: Vec<KnownIssue>,
}

/// The known-issues list's source citation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KnownIssuesSource {
    /// The upstream repository.
    pub repository: String,
    /// The pinned revision.
    pub revision: String,
    /// The file.
    pub path: String,
    /// The line range.
    pub lines: String,
    /// The section heading.
    pub section: String,
}

/// One known issue.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KnownIssue {
    /// The task id.
    pub task: String,
    /// The upstream reason.
    pub reason: String,
}

/// Which known-issues category a task falls in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KnownIssueKind {
    /// The oracle fails deterministically.
    DeterministicOracleFailure,
    /// The oracle's verdict depends on the host.
    TimeoutDependent,
}

impl KnownIssues {
    /// The pinned list, decoded strictly. Fails only if the committed data
    /// file and this producer disagree (the producer's tests pin both).
    pub fn pinned() -> Result<Self, String> {
        let issues: Self = serde_json::from_str(KNOWN_ISSUES_JSON)
            .map_err(|error| format!("the pinned known-issues list does not decode: {error}"))?;
        if issues.schema != KNOWN_ISSUES_SCHEMA || issues.version != KNOWN_ISSUES_VERSION {
            return Err(format!(
                "the pinned known-issues list is {} v{}; this producer reads {KNOWN_ISSUES_SCHEMA} \
                 v{KNOWN_ISSUES_VERSION}",
                issues.schema, issues.version
            ));
        }
        Ok(issues)
    }

    /// The task's known-issue category, when it has one.
    pub fn kind_of(&self, task: &str) -> Option<KnownIssueKind> {
        if self
            .deterministic_oracle_failures
            .iter()
            .any(|issue| issue.task == task)
        {
            Some(KnownIssueKind::DeterministicOracleFailure)
        } else if self
            .timeout_dependent
            .iter()
            .any(|issue| issue.task == task)
        {
            Some(KnownIssueKind::TimeoutDependent)
        } else {
            None
        }
    }
}

/// The oracle's wall-time source. Task-authored timeouts are bound by the
/// executable lock's source/package digests; overrides use canonical durations.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "OracleBudgetPolicyWire", rename_all = "snake_case")]
pub enum OracleBudgetPolicy {
    /// Use each locked task's authored agent timeout.
    TaskAuthored,
    /// Use the same explicit duration for every selected task.
    Override {
        /// Whole seconds.
        seconds: u64,
        /// Fractional nanoseconds, less than one second.
        nanoseconds: u32,
    },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
enum OracleBudgetPolicyWire {
    TaskAuthored,
    Override { seconds: u64, nanoseconds: u32 },
}

impl TryFrom<OracleBudgetPolicyWire> for OracleBudgetPolicy {
    type Error = &'static str;

    fn try_from(value: OracleBudgetPolicyWire) -> Result<Self, Self::Error> {
        match value {
            OracleBudgetPolicyWire::TaskAuthored => Ok(Self::TaskAuthored),
            OracleBudgetPolicyWire::Override {
                seconds,
                nanoseconds,
            } if nanoseconds < 1_000_000_000 => Ok(Self::Override {
                seconds,
                nanoseconds,
            }),
            OracleBudgetPolicyWire::Override { .. } => Err("invalid oracle budget duration"),
        }
    }
}

impl OracleBudgetPolicy {
    /// Resolve the explicit wall override without floating-point key identity.
    pub fn from_wall_time_seconds(seconds: Option<f64>) -> anyhow::Result<Self> {
        let Some(seconds) = seconds else {
            return Ok(Self::TaskAuthored);
        };
        if !seconds.is_finite() || seconds <= 0.0 {
            anyhow::bail!("oracle wall_time_seconds must be finite and positive");
        }
        let duration = std::time::Duration::try_from_secs_f64(seconds)
            .map_err(|_| anyhow::anyhow!("oracle wall_time_seconds is out of range"))?;
        Ok(Self::Override {
            seconds: duration.as_secs(),
            nanoseconds: duration.subsec_nanos(),
        })
    }

    fn budget(&self, task: &BoundHarborTask) -> anyhow::Result<Option<std::time::Duration>> {
        match self {
            Self::TaskAuthored => Ok(task.manifest.agent_timeout),
            Self::Override {
                seconds,
                nanoseconds,
            } => {
                if *nanoseconds >= 1_000_000_000 {
                    anyhow::bail!("invalid oracle budget duration");
                }
                Ok(Some(std::time::Duration::new(*seconds, *nanoseconds)))
            }
        }
    }
}

/// What an eligibility verdict depends on: two documents with
/// equal keys judged the same lock members through the same verify path,
/// and — when the images come from a ledger — the same images. Without a
/// ledger (images built per trial) the key does
/// not bind the image bytes: a rebuilt image whose base layers moved
/// reuses the verdicts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EligibilityKey {
    /// The executable lock's digest.
    pub lock_sha256: String,
    /// The image ledger digest over the selected tasks' entries; `None`
    /// when the images are built per trial (no ledger).
    pub image_ledger_sha256: Option<String>,
    /// The verify mode, recorded under its fidelity label (`fresh_verify`
    /// or `in_place`).
    #[serde(with = "crate::model::wire::policy::verify_mode_label")]
    pub verify: VerifyMode,
    /// The verifier egress, recorded under its label.
    #[serde(with = "crate::model::wire::policy::verifier_egress_label")]
    pub verifier_egress: VerifierEgress,
    /// [`VERIFIER_VERSION`].
    pub verifier_version: String,
    /// Effective oracle wall-time semantics, including any explicit override.
    pub oracle_budget: OracleBudgetPolicy,
    /// Independently recorded exact effective reference allowances; an omitted field stays absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_timing: Option<Vec<crate::model::wire::budget::ReferenceTaskTiming>>,
    /// Compact binding of actual ordered program allowances; absent singleton bytes stay unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub program_timing: Option<crate::model::wire::budget::ReferenceProgramTimingBinding>,
}

impl EligibilityKey {
    /// Bind selected tasks, prepared images, verifier posture and oracle budget.
    pub fn for_tasks(
        sandbox: &SandboxConfig,
        wall_time_seconds: Option<f64>,
        multipliers: Option<crate::capture::run_config::TimeoutMultipliers>,
        tasks: &[&BoundHarborTask],
    ) -> anyhow::Result<Self> {
        let first = tasks
            .first()
            .ok_or_else(|| anyhow::anyhow!("eval eligibility needs at least one task"))?;
        let oracle_budget = OracleBudgetPolicy::from_wall_time_seconds(wall_time_seconds)?;
        for task in tasks {
            oracle_budget.budget(task)?;
            if task.manifest.lock_sha256 != first.manifest.lock_sha256 {
                anyhow::bail!("eligibility tasks must share an executable lock");
            }
        }
        Ok(Self {
            lock_sha256: first.manifest.lock_sha256.clone(),
            image_ledger_sha256: attached_ledger_digest(tasks)?,
            verify: sandbox.verify,
            verifier_egress: sandbox.verifier_egress,
            verifier_version: VERIFIER_VERSION.to_owned(),
            oracle_budget,
            task_timing: Some(crate::execution::task::timing::reference_task_timing(
                wall_time_seconds,
                multipliers,
                tasks,
            )?),
            program_timing: crate::execution::task::timing::reference_program_timing(
                wall_time_seconds,
                multipliers,
                tasks,
            )?,
        })
    }

    fn timing_for_tasks(
        &self,
        tasks: &[&BoundHarborTask],
    ) -> anyhow::Result<&[crate::model::wire::budget::ReferenceTaskTiming]> {
        let timing = self.task_timing.as_deref().ok_or_else(|| {
            anyhow::anyhow!("reference execution requires recorded effective task timing")
        })?;
        crate::model::wire::budget::validate_reference_task_timing(
            timing,
            tasks
                .iter()
                .map(|task| (task.manifest.ordinal, task.manifest.name.as_str())),
        )?;
        let override_budget = match self.oracle_budget {
            OracleBudgetPolicy::TaskAuthored => None,
            OracleBudgetPolicy::Override {
                seconds,
                nanoseconds,
            } => Some(std::time::Duration::new(seconds, nanoseconds)),
        };
        crate::execution::task::timing::check_reference_program_timing(
            self.program_timing.as_ref(),
            override_budget,
            tasks,
        )?;
        if let Some(policy) = &self.program_timing {
            for (index, task) in tasks.iter().enumerate() {
                if let Some(program) = task.prepared_program() {
                    let first = program
                        .bindings()
                        .first()
                        .ok_or_else(|| anyhow::anyhow!("empty original program"))?;
                    let actual = crate::execution::task::timing::reference_program_agent_allowance(
                        policy,
                        override_budget,
                        first.manifest.agent_timeout,
                    )?;
                    if timing[index].agent_allowance.map(|value| value.duration()) != actual {
                        anyhow::bail!(
                            "reference program first allowance differs from the original root timing"
                        );
                    }
                }
            }
        }
        if self.verifier_version != VERIFIER_VERSION
            || tasks
                .iter()
                .any(|task| task.manifest.lock_sha256 != self.lock_sha256)
            || attached_ledger_digest(tasks)? != self.image_ledger_sha256
            || timing.iter().zip(tasks).any(|(row, task)| {
                row.verifier_allowance.duration()
                    != crate::execution::task::timing::verifier_allowance(task.verifier_timeout())
            })
        {
            anyhow::bail!("reference timing or task provenance does not match the eligibility key");
        }
        Ok(timing)
    }

    /// Retains the caller's original metadata bound plus known fixed companion-reference overhead.
    /// Program step/report bytes live in streamed companions, never in this allowance.
    pub fn document_read_limit(
        &self,
        base_limit: u64,
    ) -> Result<u64, crate::model::wire::budget::InvalidReferenceTaskTiming> {
        use crate::model::wire::budget::InvalidReferenceTaskTiming;
        let Some(policy) = &self.program_timing else {
            return Ok(base_limit);
        };
        policy.validate(self.task_timing.as_ref().map_or(0, Vec::len))?;
        // Canonical writer overhead: at most 256 bytes per two-field reference,
        // plus 512 bytes for the compact timing descriptor and its indentation.
        u64::try_from(policy.programs)
            .ok()
            .and_then(|count| count.checked_mul(256))
            .and_then(|extra| extra.checked_add(512))
            .and_then(|extra| base_limit.checked_add(extra))
            .ok_or(InvalidReferenceTaskTiming)
    }

    /// SHA-256 over a domain tag and the key's canonical serialization.
    pub fn digest(&self) -> Result<String, serde_json::Error> {
        let mut hash = Sha256::new();
        hash.update(if self.program_timing.is_some() {
            b"aiperf:eval-eligibility-key-v6\0"
        } else if self.task_timing.is_some() {
            b"aiperf:eval-eligibility-key-v4\0"
        } else {
            b"aiperf:eval-eligibility-key-v3\0"
        });
        hash.update(serde_json::to_vec(self)?);
        Ok(format!("{:x}", hash.finalize()))
    }
}

/// Why a task is not eligible.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExclusionReason {
    /// The package has no `solution/solve.sh`.
    NoSolution,
    /// Authored verification of the oracle did not establish the required reward 1.
    OracleFailed,
    /// No apply strategy could apply the oracle's frozen patch.
    PatchApplyFailed,
    /// The oracle's frozen patch exceeded the patch cap.
    PatchTooLarge,
}

/// One task's eligibility verdict.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case", deny_unknown_fields)]
pub enum EligibilityVerdict {
    /// The oracle's patch verified with reward 1.
    Eligible {
        /// The verified reward.
        reward: f64,
    },
    /// The task is excluded.
    Excluded {
        /// Why.
        reason: ExclusionReason,
        /// The usable scalar reward, when present.
        reward: Option<f64>,
    },
    /// A stage failed on infrastructure; eligibility is unknown.
    InfrastructureFailed {
        /// The failing stage.
        stage: String,
        /// A bounded diagnostic.
        reason: String,
    },
}

/// One task's row.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EligibilityTask {
    /// The selection's execution task ID; unique authored names stay unchanged.
    pub task: String,
    /// The member's registry ordinal.
    pub ordinal: u32,
    /// The image the oracle ran.
    pub image_id: Option<String>,
    /// How the solution script terminated, when it ran.
    pub solve: Option<ToolTermination>,
    /// Exact companion evidence of a genuine original program, never an execution capability.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub program: Option<program_evidence::ProgramEvidenceReference>,
    /// The verdict.
    pub verdict: EligibilityVerdict,
    /// The task's known-issue category, when the list applies and names it.
    pub known_issue: Option<KnownIssueKind>,
}

impl EligibilityTask {
    fn is_reusable(&self) -> bool {
        !matches!(
            self.verdict,
            EligibilityVerdict::InfrastructureFailed { .. }
        )
    }
}

/// The known-issues list a document was judged against.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KnownIssuesBinding {
    /// The list's version.
    pub version: u32,
    /// SHA-256 of the committed list's bytes.
    pub sha256: String,
    /// The list's dataset.
    pub dataset: String,
    /// Whether the lock's dataset is the list's (else no task is annotated).
    pub applies: bool,
}

/// The document's tallies.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EligibilityCounts {
    /// Eligible tasks.
    pub eligible: usize,
    /// Excluded tasks.
    pub excluded: usize,
    /// Excluded tasks the known-issues list explains.
    pub excluded_known: Vec<String>,
    /// Excluded tasks the known-issues list does not explain.
    pub excluded_unexplained: Vec<String>,
    /// Deterministic known issues whose oracle nevertheless verified.
    pub eligible_known_issues: Vec<String>,
    /// Tasks whose eligibility is unknown (infrastructure).
    pub infrastructure_failed: usize,
}

/// `eligibility.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EligibilityDocument {
    /// Always [`ELIGIBILITY_SCHEMA`].
    pub schema: String,
    /// What the verdicts depend on.
    pub key: EligibilityKey,
    /// [`EligibilityKey::digest`].
    pub key_sha256: String,
    /// The known-issues list.
    pub known_issues: KnownIssuesBinding,
    /// One row per selected task, in selection order.
    pub tasks: Vec<EligibilityTask>,
    /// Tallies over [`Self::tasks`].
    pub counts: EligibilityCounts,
    /// Selected tasks whose image holds a uv version outside
    /// [`crate::runs::trial::images::PROVEN_UV_VERSIONS`] (flagged before eligibility ran).
    pub uv_unproven: Vec<String>,
    /// Selected tasks with no row yet: a checkpoint written while the sweep
    /// is still running (or was interrupted) names the members it has not
    /// judged. Empty in a finished document.
    pub pending: Vec<String>,
    /// Whether every selected task has a row (`pending` is empty) and no row
    /// is an infrastructure failure: only a complete document judges the
    /// whole selection.
    pub complete: bool,
    /// Runtime-only original companion custody carried across application handoffs.
    #[serde(skip)]
    pub program_files: program_evidence::ProgramEvidenceFiles,
}

impl PartialEq for EligibilityDocument {
    fn eq(&self, other: &Self) -> bool {
        // File leases are not document values or serialized authority.
        self.schema == other.schema
            && self.key_sha256 == other.key_sha256
            && self.key == other.key
            && self.known_issues == other.known_issues
            && self.tasks == other.tasks
            && self.counts == other.counts
            && self.uv_unproven == other.uv_unproven
            && self.pending == other.pending
            && self.complete == other.complete
    }
}

impl EligibilityDocument {
    /// Transfers original companions before publishing a document beneath held output custody.
    #[cfg(unix)]
    pub fn copy_program_evidence_at(&self, directory: &File) -> anyhow::Result<()> {
        self.validate_program_evidence()?;
        let references = self.program_references()?;
        self.program_files
            .copy_to(directory, &references.iter().collect::<Vec<_>>())
    }

    /// Reacquires exact descriptive companions under the original document directory.
    #[cfg(unix)]
    pub fn load_program_evidence_at(&mut self, directory: &File) -> anyhow::Result<()> {
        let references = self.program_references()?;
        let files = program_evidence::ProgramEvidenceFiles::reacquire(
            directory,
            &references.iter().collect::<Vec<_>>(),
        )?;
        self.validate_program_evidence_with(&files)?;
        self.program_files = files;
        Ok(())
    }

    /// Validates original program correspondence under the independently held key.
    /// Decoded descriptions never become execution, custody or grading capabilities.
    #[cfg(unix)]
    pub fn validate_program_evidence(&self) -> anyhow::Result<()> {
        self.validate_program_evidence_with(&self.program_files)
    }

    #[cfg(unix)]
    fn validate_program_evidence_with(
        &self,
        files: &program_evidence::ProgramEvidenceFiles,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.schema == ELIGIBILITY_SCHEMA,
            "original eligibility schema differs"
        );
        anyhow::ensure!(
            self.key_sha256 == self.key.digest()?,
            "original eligibility key digest differs"
        );
        let Some(reference) = program_inputs::expected_reference(&self.key) else {
            anyhow::ensure!(
                self.tasks.iter().all(|row| row.program.is_none()),
                "unexpected program evidence"
            );
            return Ok(());
        };
        let timing = self
            .key
            .task_timing
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("original selection timing unavailable"))?;
        let identities =
            execution_task_ids(timing.iter().map(|row| (row.name.as_str(), row.ordinal)));
        let rows = self
            .tasks
            .iter()
            .map(|row| ((row.task.as_str(), row.ordinal), row))
            .collect::<BTreeMap<_, _>>();
        anyhow::ensure!(
            rows.len() == self.tasks.len(),
            "duplicate original eligibility row"
        );
        let selected = identities
            .iter()
            .zip(timing)
            .map(|(id, row)| (id.as_str(), row.ordinal))
            .collect::<std::collections::BTreeSet<_>>();
        anyhow::ensure!(
            selected.len() == timing.len()
                && rows.keys().all(|identity| selected.contains(identity)),
            "foreign original eligibility member"
        );
        let expected_pending = identities
            .iter()
            .zip(timing)
            .filter(|(id, timing)| !rows.contains_key(&(id.as_str(), timing.ordinal)))
            .map(|(id, _)| id.clone())
            .collect::<Vec<_>>();
        anyhow::ensure!(
            self.pending == expected_pending
                && self.counts == tally(&self.tasks)
                && self.complete
                    == (self.pending.is_empty() && self.counts.infrastructure_failed == 0),
            "original eligibility coverage or tallies differ"
        );
        let mut programs = std::collections::BTreeSet::new();
        program_inputs::read_programs(files, &reference, &self.key, |index, bindings| {
            let root = timing
                .get(index)
                .ok_or_else(|| anyhow::anyhow!("foreign program member"))?;
            let id = identities
                .get(index)
                .ok_or_else(|| anyhow::anyhow!("foreign program identity"))?;
            if let Some(row) = rows.get(&(id.as_str(), root.ordinal)) {
                let reference = row
                    .program
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("original program row lacks its companion"))?;
                program_bundle::verify(files, reference, &self.key, index, bindings, row)?;
                programs.insert((id.as_str(), root.ordinal));
            }
            Ok(())
        })?;
        anyhow::ensure!(
            self.tasks
                .iter()
                .all(|row| row.program.is_none()
                    || programs.contains(&(row.task.as_str(), row.ordinal))),
            "foreign original program row reference"
        );
        Ok(())
    }

    fn program_references(
        &self,
    ) -> anyhow::Result<Vec<program_evidence::ProgramEvidenceReference>> {
        let mut references = self
            .tasks
            .iter()
            .filter_map(|task| task.program.clone())
            .collect::<Vec<_>>();
        let expected = self
            .key
            .program_timing
            .as_ref()
            .map_or(0, |policy| policy.programs);
        anyhow::ensure!(
            references.len() <= expected,
            "foreign original program evidence references"
        );
        if let Some(binding) = &self.key.program_timing {
            binding.validate(self.key.task_timing.as_ref().map_or(0, Vec::len))?;
            references.insert(
                0,
                program_evidence::ProgramEvidenceReference {
                    sha256: binding.encoded_sha256.clone(),
                    length: binding.encoded_length,
                },
            );
        }
        Ok(references)
    }
}

/// An eligibility read or write failure.
#[derive(Debug, thiserror::Error)]
pub enum EligibilityError {
    /// I/O on the document.
    #[error("eligibility document {path}: {source}")]
    Io {
        /// The document path.
        path: PathBuf,
        /// The failure.
        source: std::io::Error,
    },
    /// The document is malformed.
    #[error("eligibility document {path}: {reason}")]
    Invalid {
        /// The document path.
        path: PathBuf,
        /// What is wrong.
        reason: String,
    },
    /// An existing document was judged under another key.
    #[error(
        "eligibility document {path} was judged under another key ({existing}); this \
         configuration's key is {current} — recompute using a new output path, preserving the old file"
    )]
    KeyMismatch {
        /// The document path.
        path: PathBuf,
        /// The existing key digest.
        existing: String,
        /// This run's key digest.
        current: String,
    },
    /// The pinned known-issues list does not decode.
    #[error("{0}")]
    KnownIssues(String),
}

/// One oracle-run member: the original prepared task, each ordinal's actual
/// trial plan and whether any selected image holds an unproven uv version.
pub struct EligibilityInput<'a> {
    /// The bound task (with its prepared image attached, when any).
    pub task: &'a BoundHarborTask,
    /// Exact per-original-ordinal verify mode, effective Agent budget and networks.
    /// An ordinary singleton carries one plan; no root plan is copied to successors.
    pub plans: Vec<TrialPlan>,
    /// Whether the task's ledger image holds an unproven uv version.
    pub is_uv_unproven: bool,
}

/// One worker-local originating Oracle latch with an optional upstream run source.
/// Observing the upstream source synchronously fences publication as well as awaits.
/// This state is never serialized or reconstructed from an outcome or cache.
pub struct EligibilityCancellation<'a> {
    latch: aiperf_workloads::agent::api::cancel::CancelLatch,
    run: Option<&'a aiperf_core::clock::cancellation::RunCancellation>,
}

impl<'a> EligibilityCancellation<'a> {
    /// Owns one actual latch for this sweep; `run` is the caller's existing source.
    pub fn new(run: Option<&'a aiperf_core::clock::cancellation::RunCancellation>) -> Self {
        Self {
            latch: aiperf_workloads::agent::api::cancel::CancelLatch::new(),
            run,
        }
    }

    /// Borrows the same originating latch after observing upstream cancellation.
    pub fn latch(&self) -> &aiperf_workloads::agent::api::cancel::CancelLatch {
        if self.run.is_some_and(|run| run.is_cancelled()) {
            self.latch
                .fire(aiperf_core::model::agent::cancel::CancelSource::Operator);
        }
        &self.latch
    }

    async fn cancelled(&self) {
        match self.run {
            Some(run) => run.cancelled().await,
            None => self.latch.token().cancelled().await,
        }
        self.latch
            .fire(aiperf_core::model::agent::cancel::CancelSource::Operator);
    }
}

/// Runs the oracle stage over `inputs`, reusing `previous`'s
/// non-infrastructure verdicts under the same key, and returns the document.
/// After every newly judged task, `checkpoint` receives the document so far
/// (judged rows, then the rest of `previous`'s reusable rows), so an
/// interrupted sweep keeps every verdict it reached.
pub async fn run_eligibility(
    inputs: &[EligibilityInput<'_>],
    key: EligibilityKey,
    dataset_name: &str,
    previous: Option<&EligibilityDocument>,
    svc: &TrialServices<'_>,
    cancellation: &EligibilityCancellation<'_>,
    mut checkpoint: impl FnMut(&EligibilityDocument) -> Result<(), EligibilityError>,
) -> Result<EligibilityDocument, EligibilityError> {
    // Keep the full Oracle lifecycle out of callers' inline future state.
    let mut work = Box::pin(async {
        let sweep_started = svc.clock.now_ns();
        let refs: Vec<_> = inputs.iter().map(|input| input.task).collect();
        let timing = key
            .timing_for_tasks(&refs)
            .map_err(|error| EligibilityError::Invalid {
                path: PathBuf::new(),
                reason: error.to_string(),
            })?;
        for (input, row) in inputs.iter().zip(timing) {
            let bindings = input
                .task
                .prepared_program()
                .map_or(std::slice::from_ref(input.task), |program| {
                    program.bindings()
                });
            let valid = !input.plans.is_empty()
                && input.plans.len() == bindings.len()
                && input.plans.iter().zip(bindings).all(|(plan, binding)| {
                    reference_agent_allowance(&key, input.task, binding, row)
                        .is_ok_and(|allowance| plan.agent_budget == allowance)
                        && plan.verify == key.verify
                        && plan.networks.agent == binding.manifest.agent_network
                        && match key.verifier_egress {
                            VerifierEgress::Authored => {
                                plan.networks.verifier == binding.manifest.verifier_network
                            }
                            VerifierEgress::None | VerifierEgress::OfflinePrewarmed => {
                                plan.networks.verifier
                                    == crate::model::wire::policy::PhaseNetwork::NoNetwork
                            }
                        }
                });
            if !valid {
                return Err(EligibilityError::Invalid {
                path: PathBuf::new(),
                reason: "original Oracle plan coverage, budget, verify mode or networks differ from the eligibility key".to_owned(),
            });
            }
        }
        if let Some(previous) = previous {
            let current = key.digest().map_err(|error| EligibilityError::Invalid {
                path: PathBuf::new(),
                reason: error.to_string(),
            })?;
            if previous.schema != ELIGIBILITY_SCHEMA
                || previous.key != key
                || previous.key_sha256 != current
            {
                return Err(EligibilityError::KeyMismatch {
                    path: PathBuf::new(),
                    existing: previous.key_sha256.clone(),
                    current,
                });
            }
        }
        let execution_ids = execution_task_ids(inputs.iter().map(|input| {
            (
                input.task.manifest.name.as_str(),
                input.task.manifest.ordinal,
            )
        }));
        let issues = KnownIssues::pinned().map_err(EligibilityError::KnownIssues)?;
        // Known-issue annotations authorize only the original unique-name selection,
        // never an acquired same-name member from a different source.
        let applies = issues.dataset == dataset_name
            && key.lock_sha256 == KNOWN_ISSUES_LOCK_SHA256
            && execution_ids
                .iter()
                .zip(inputs)
                .all(|(id, input)| *id == input.task.manifest.name);
        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut program_files = previous
            .map(|document| document.program_files.clone())
            .unwrap_or_default();
        let invalid = |error: anyhow::Error| EligibilityError::Invalid {
            path: PathBuf::new(),
            reason: error.to_string(),
        };
        #[cfg(unix)]
        let scratch = key
            .program_timing
            .as_ref()
            .map(|_| tempfile::tempdir())
            .transpose()
            .map_err(|error| invalid(error.into()))?;
        #[cfg(unix)]
        let directory_label = scratch
            .as_ref()
            .map(|scratch| std::path::absolute(scratch.path()))
            .transpose()
            .map_err(|error| invalid(error.into()))?;
        #[cfg(unix)]
        let directory = scratch
            .as_ref()
            .map(|scratch| {
                aiperf_core::fsio::artifact_file::open_directory_no_follow(scratch.path())
            })
            .transpose()
            .map_err(invalid)?;
        #[cfg(unix)]
        if let Some(previous) = previous {
            previous.validate_program_evidence().map_err(invalid)?;
        } else if let Some(directory) = &directory {
            program_inputs::publish(directory, inputs, &key, &mut program_files)
                .map_err(invalid)?;
        }
        let reusable: BTreeMap<(&str, u32), &EligibilityTask> = previous
            .map(|document| {
                document
                    .tasks
                    .iter()
                    .filter(|row| row.is_reusable())
                    .map(|row| ((row.task.as_str(), row.ordinal), row))
                    .collect()
            })
            .unwrap_or_default();
        let uv_unproven: Vec<String> = inputs
            .iter()
            .zip(&execution_ids)
            .filter(|(input, _)| input.is_uv_unproven)
            .map(|(_, id)| id.clone())
            .collect();
        // Every row's known-issue label comes from the list pinned now, reused
        // rows included: a changed list relabels them rather than keeping the
        // label a previous build wrote.
        let annotate = |mut row: EligibilityTask| {
            row.known_issue = applies.then(|| issues.kind_of(&row.task)).flatten();
            row
        };
        let reused = |index: usize| {
            reusable
                .get(&(
                    execution_ids[index].as_str(),
                    inputs[index].task.manifest.ordinal,
                ))
                .map(|row| annotate((*row).clone()))
        };
        let mut tasks = Vec::with_capacity(inputs.len());
        let total = inputs.len();
        let mut ran = 0_usize;
        let mut reused_rows = 0_usize;
        tracing::info!(
            dataset = dataset_name,
            tasks = total,
            "eval eligibility: sweep starting"
        );
        if key.program_timing.is_some() && reusable.len() != inputs.len() {
            let initial_tasks = (0..inputs.len()).filter_map(reused).collect();
            let initial_pending = execution_ids
                .iter()
                .enumerate()
                .filter(|(index, _)| reused(*index).is_none())
                .map(|(_, id)| id.clone())
                .collect();
            checkpoint(&document(
                &key,
                &issues,
                applies,
                initial_tasks,
                uv_unproven.clone(),
                initial_pending,
                &program_files,
            )?)?;
        }
        for (index, input) in inputs.iter().enumerate() {
            if cancellation.latch().source().is_some() {
                tasks.extend((index..inputs.len()).filter_map(reused));
                break;
            }
            if let Some(row) = reused(index) {
                reused_rows += 1;
                tracing::debug!(
                    task = %aiperf_core::fsio::text::strip_display_controls(&row.task),
                    ordinal = row.ordinal,
                    verdict = %verdict_label(&row.verdict),
                    "eval eligibility: reusing cached verdict"
                );
                tasks.push(row);
                continue;
            }
            let manifest = &input.task.manifest;
            // Reference-solution runs are slow (a full docker trial per task):
            // log every one.
            tracing::info!(
                task = %aiperf_core::fsio::text::strip_display_controls(&manifest.name),
                ordinal = manifest.ordinal,
                position = index + 1,
                total,
                "eval eligibility: running reference solution"
            );
            let run_started = svc.clock.now_ns();
            let row = if input.task.prepared_program().is_some() {
                #[cfg(unix)]
                {
                    let directory = directory.as_ref().ok_or_else(|| {
                        invalid(anyhow::anyhow!(
                            "original program output custody unavailable"
                        ))
                    })?;
                    oracle_execution::run(
                        input,
                        index,
                        execution_ids[index].clone(),
                        &key,
                        svc,
                        cancellation,
                        directory,
                        directory_label.as_deref().ok_or_else(|| {
                            invalid(anyhow::anyhow!("original program output label unavailable"))
                        })?,
                        &mut program_files,
                    )
                    .await
                    .map_err(invalid)?
                }
                #[cfg(not(unix))]
                {
                    return Err(invalid(anyhow::anyhow!(
                        "original program directory custody is unavailable on this host"
                    )));
                }
            } else {
                let run = run_oracle_attempt(
                    input.task,
                    input.plans[0],
                    svc,
                    Some(cancellation.latch()),
                    None,
                )
                .await;
                let mut row = classify(execution_ids[index].clone(), manifest.ordinal, run);
                if cancellation.latch().source().is_some() {
                    row.verdict = EligibilityVerdict::InfrastructureFailed {
                        stage: "oracle".into(),
                        reason: "original reference execution was cancelled".into(),
                    };
                }
                row
            };
            let row = annotate(row);
            ran += 1;
            tracing::info!(
                task = %aiperf_core::fsio::text::strip_display_controls(&row.task),
                ordinal = row.ordinal,
                verdict = %verdict_label(&row.verdict),
                elapsed_ms = svc.clock.now_ns().saturating_sub(run_started) / 1_000_000,
                "eval eligibility: reference solution finished"
            );
            tasks.push(row);
            let mut so_far = tasks.clone();
            let mut pending = Vec::new();
            for (rest, id) in execution_ids.iter().enumerate().skip(index + 1) {
                match reused(rest) {
                    Some(row) => so_far.push(row),
                    None => pending.push(id.clone()),
                }
            }
            checkpoint(&document(
                &key,
                &issues,
                applies,
                so_far,
                uv_unproven.clone(),
                pending,
                &program_files,
            )?)?;
        }
        let judged = tasks
            .iter()
            .map(|row| row.task.as_str())
            .collect::<std::collections::BTreeSet<_>>();
        let pending = execution_ids
            .iter()
            .filter(|id| !judged.contains(id.as_str()))
            .cloned()
            .collect();
        let document = document(
            &key,
            &issues,
            applies,
            tasks,
            uv_unproven,
            pending,
            &program_files,
        )?;
        tracing::info!(
            dataset = dataset_name,
            tasks = document.tasks.len(),
            eligible = document.counts.eligible,
            excluded = document.counts.excluded,
            infrastructure_failed = document.counts.infrastructure_failed,
            ran,
            reused = reused_rows,
            elapsed_ms = svc.clock.now_ns().saturating_sub(sweep_started) / 1_000_000,
            "eval eligibility: sweep finished"
        );
        Ok(document)
    });
    tokio::select! {
        biased;
        _ = cancellation.cancelled() => work.await,
        result = &mut work => result,
    }
}

fn document(
    key: &EligibilityKey,
    issues: &KnownIssues,
    applies: bool,
    tasks: Vec<EligibilityTask>,
    uv_unproven: Vec<String>,
    pending: Vec<String>,
    program_files: &program_evidence::ProgramEvidenceFiles,
) -> Result<EligibilityDocument, EligibilityError> {
    let counts = tally(&tasks);
    Ok(EligibilityDocument {
        schema: ELIGIBILITY_SCHEMA.to_owned(),
        key_sha256: key.digest().map_err(|error| EligibilityError::Invalid {
            path: PathBuf::new(),
            reason: error.to_string(),
        })?,
        key: key.clone(),
        known_issues: KnownIssuesBinding {
            version: issues.version,
            sha256: format!("{:x}", Sha256::digest(KNOWN_ISSUES_JSON.as_bytes())),
            dataset: issues.dataset.clone(),
            applies,
        },
        complete: pending.is_empty() && counts.infrastructure_failed == 0,
        program_files: program_files.clone(),
        counts,
        uv_unproven,
        pending,
        tasks,
    })
}

fn reference_agent_allowance(
    key: &EligibilityKey,
    task: &BoundHarborTask,
    binding: &BoundHarborTask,
    root_timing: &crate::model::wire::budget::ReferenceTaskTiming,
) -> anyhow::Result<Option<std::time::Duration>> {
    if task.prepared_program().is_none() {
        return Ok(root_timing.agent_allowance.map(|value| value.duration()));
    }
    let policy = key
        .program_timing
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("original program timing is unavailable"))?;
    let override_budget = match key.oracle_budget {
        OracleBudgetPolicy::TaskAuthored => None,
        OracleBudgetPolicy::Override {
            seconds,
            nanoseconds,
        } => Some(std::time::Duration::new(seconds, nanoseconds)),
    };
    crate::execution::task::timing::reference_program_agent_allowance(
        policy,
        override_budget,
        binding.manifest.agent_timeout,
    )
}

fn reference_attempt_plans(
    sandbox: &SandboxConfig,
    key: &EligibilityKey,
    task: &BoundHarborTask,
    root_timing: &crate::model::wire::budget::ReferenceTaskTiming,
) -> anyhow::Result<Vec<TrialPlan>> {
    let bindings = task
        .prepared_program()
        .map_or(std::slice::from_ref(task), |program| program.bindings());
    bindings
        .iter()
        .map(|binding| {
            Ok(TrialPlan {
                verify: sandbox.verify,
                agent_budget: reference_agent_allowance(key, task, binding, root_timing)?,
                networks: crate::execution::task::policy::attempt_networks(binding, sandbox)
                    .map_err(|error| anyhow::anyhow!(error))?,
            })
        })
        .collect()
}

/// `aiperf eval eligibility`: the oracle stage over `tasks` (bound, with the
/// sandbox's ledger images attached) on local services over `provider` (the
/// Docker daemon outside the CLI fake e2e), cached in and
/// checkpointed to `output` (`eligibility.json`). The uv flags come from the
/// attached ledger images. The held key supplies exact resolved Agent allowances,
/// including configured/authored precedence and scaling; effective bound verifier
/// allowances must match it. No model configuration or task-timeout mutation is needed.
pub async fn eligibility_command(
    sandbox: &SandboxConfig,
    key: EligibilityKey,
    tasks: &[BoundHarborTask],
    output: &Path,
    provider: &crate::runs::trial::LocalProvider,
    cancellation: Option<&aiperf_core::clock::cancellation::RunCancellation>,
) -> anyhow::Result<EligibilityDocument> {
    let first = tasks
        .first()
        .ok_or_else(|| anyhow::anyhow!("eval eligibility needs at least one task"))?;
    let refs: Vec<&BoundHarborTask> = tasks.iter().collect();
    let timing = key.timing_for_tasks(&refs)?;
    anyhow::ensure!(
        key.verify == sandbox.verify && key.verifier_egress == sandbox.verifier_egress,
        "reference verifier posture does not match the eligibility key"
    );
    let previous = read_existing(output, &key)?;
    let mut inputs = Vec::with_capacity(tasks.len());
    for (task, timing) in tasks.iter().zip(timing) {
        inputs.push(EligibilityInput {
            task,
            plans: reference_attempt_plans(sandbox, &key, task, timing)?,
            is_uv_unproven: has_unproven_uv(task),
        });
    }
    let clock: Rc<dyn Clock> = RealClock::new();
    let worker =
        crate::runs::trial::HarborWorker::open_on(provider, &clock, cancellation.cloned())?;
    let cancellation = EligibilityCancellation::new(cancellation);
    let result = run_eligibility(
        &inputs,
        key,
        &first.manifest.dataset_name,
        previous.as_ref(),
        &worker.services(&clock),
        &cancellation,
        |document| write_document(output, document),
    )
    .await;
    worker.close().await;
    let cleanup = worker.cleanup_errors().join("; ");
    if !cleanup.is_empty() {
        return Err(match result {
            Ok(_) => anyhow::anyhow!(cleanup),
            Err(error) => anyhow::Error::new(error).context(cleanup),
        });
    }
    let document = result?;
    write_document(output, &document)?;
    if cancellation.latch().source().is_some() {
        return Err(aiperf_core::clock::cancellation::RunCancellationError(
            "reference eligibility cancelled after original cleanup",
        )
        .into());
    }
    Ok(document)
}

fn has_unproven_uv(task: &BoundHarborTask) -> bool {
    let bindings = task
        .prepared_program()
        .map_or_else(|| std::slice::from_ref(task), |program| program.bindings());
    bindings.iter().any(|binding| {
        let agent_is_unproven = match &binding.image {
            TaskImage::Prepared(image) => !image.uv_is_proven,
            TaskImage::Registry(image) => !image.uv_is_proven,
            TaskImage::Build => false,
        };
        agent_is_unproven
            || binding.verifier.as_ref().is_some_and(|verifier| {
                verifier
                    .image
                    .as_ref()
                    .is_some_and(|image| !image.uv_is_proven)
                    || verifier
                        .registry_image
                        .as_ref()
                        .is_some_and(|image| !image.uv_is_proven)
            })
    })
}

/// A verdict's stable log label: the kind, plus the typed exclusion reason or
/// the failed stage — never the free-text diagnostic, which can embed
/// task-private detail.
fn verdict_label(verdict: &EligibilityVerdict) -> String {
    match verdict {
        EligibilityVerdict::Eligible { .. } => "eligible".to_owned(),
        EligibilityVerdict::Excluded { reason, .. } => {
            let reason = match reason {
                ExclusionReason::NoSolution => "no_solution",
                ExclusionReason::OracleFailed => "oracle_failed",
                ExclusionReason::PatchApplyFailed => "patch_apply_failed",
                ExclusionReason::PatchTooLarge => "patch_too_large",
            };
            format!("excluded:{reason}")
        }
        EligibilityVerdict::InfrastructureFailed { stage, .. } => {
            format!("infrastructure_failed:{stage}")
        }
    }
}

/// Maps one oracle run onto its row.
fn classify(task: String, ordinal: u32, run: OracleRun) -> EligibilityTask {
    let (image_id, solve, verdict) = match run {
        OracleRun::Program { .. } => (
            None,
            None,
            EligibilityVerdict::InfrastructureFailed {
                stage: "oracle".into(),
                reason: "original program result lacks its publication context".into(),
            },
        ),
        OracleRun::NoSolution => (
            None,
            None,
            EligibilityVerdict::Excluded {
                reason: ExclusionReason::NoSolution,
                reward: None,
            },
        ),
        OracleRun::Ran { record, solve } => {
            // The eligibility row intentionally omits the private trial record.
            // Retain only bounded typed facts in the always-uploaded run log;
            // never emit solution contents, verifier text, or failure reasons.
            tracing::info!(
                ordinal,
                diagnostics = ?diagnostics::singleton(&record, solve),
                "eval eligibility: reference diagnostics"
            );
            let verdict = match &record.verification {
                VerifyRecord::Verified { metrics, .. } => match metrics.get("reward") {
                    Some(&reward) if reward == 1.0 => EligibilityVerdict::Eligible { reward },
                    Some(&reward) => EligibilityVerdict::Excluded {
                        reason: ExclusionReason::OracleFailed,
                        reward: Some(reward),
                    },
                    None => EligibilityVerdict::InfrastructureFailed {
                        stage: "verify".to_owned(),
                        reason: "the verifier reported no reward metric".to_owned(),
                    },
                },
                // The verifier never ran on these patches: no verified reward.
                VerifyRecord::PatchTooLarge { .. } => EligibilityVerdict::Excluded {
                    reason: ExclusionReason::PatchTooLarge,
                    reward: None,
                },
                VerifyRecord::PatchApplyFailed {} => EligibilityVerdict::Excluded {
                    reason: ExclusionReason::PatchApplyFailed,
                    reward: None,
                },
                VerifyRecord::NoReward { .. } => EligibilityVerdict::Excluded {
                    reason: ExclusionReason::OracleFailed,
                    reward: None,
                },
                VerifyRecord::NotRun {} => EligibilityVerdict::InfrastructureFailed {
                    stage: "oracle".to_owned(),
                    reason: "verification did not run".to_owned(),
                },
                VerifyRecord::Failed(failure) => EligibilityVerdict::InfrastructureFailed {
                    stage: failure.stage.label().to_owned(),
                    reason: failure.reason.clone(),
                },
            };
            (record.image_id, solve, verdict)
        }
    };
    EligibilityTask {
        task,
        ordinal,
        image_id,
        solve,
        verdict,
        known_issue: None,
        program: None,
    }
}

fn tally(tasks: &[EligibilityTask]) -> EligibilityCounts {
    let mut counts = EligibilityCounts::default();
    for row in tasks {
        match &row.verdict {
            EligibilityVerdict::Eligible { .. } => {
                counts.eligible += 1;
                if row.known_issue == Some(KnownIssueKind::DeterministicOracleFailure) {
                    counts.eligible_known_issues.push(row.task.clone());
                }
            }
            EligibilityVerdict::Excluded { .. } => {
                counts.excluded += 1;
                if row.known_issue.is_some() {
                    counts.excluded_known.push(row.task.clone());
                } else {
                    counts.excluded_unexplained.push(row.task.clone());
                }
            }
            EligibilityVerdict::InfrastructureFailed { .. } => counts.infrastructure_failed += 1,
        }
    }
    counts
}

pub(crate) fn check_document_schema(bytes: &[u8]) -> Result<(), String> {
    #[derive(Deserialize)]
    struct Schema {
        schema: String,
    }
    let schema: Schema = serde_json::from_slice(bytes).map_err(|error| error.to_string())?;
    if schema.schema != ELIGIBILITY_SCHEMA {
        return Err(format!(
            "eligibility cache schema is not {ELIGIBILITY_SCHEMA}; key provenance is unavailable; recompute eligibility using a new output path, preserving the old file"
        ));
    }
    Ok(())
}

/// Reads an existing document strictly (bounded, no-follow); `Ok(None)` when
/// absent. A document under another key is [`EligibilityError::KeyMismatch`].
pub fn read_existing(
    path: &Path,
    key: &EligibilityKey,
) -> Result<Option<EligibilityDocument>, EligibilityError> {
    let io = |source| EligibilityError::Io {
        path: path.to_owned(),
        source,
    };
    #[cfg(unix)]
    {
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let directory = match aiperf_core::fsio::artifact_file::open_run_directory(parent) {
            Ok(directory) => directory,
            Err(error)
                if error
                    .downcast_ref::<std::io::Error>()
                    .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound) =>
            {
                return Ok(None);
            }
            Err(error) => return Err(io(std::io::Error::other(error))),
        };
        read_existing_at(&directory, path, key)
    }
    #[cfg(not(unix))]
    {
        let file = match open_read(path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(io(error)),
        };
        read_existing_from(file, path, key)
    }
}

#[cfg(unix)]
fn read_existing_at(
    directory: &File,
    path: &Path,
    key: &EligibilityKey,
) -> Result<Option<EligibilityDocument>, EligibilityError> {
    let name = document_name(path)?;
    let file = match open_read_at(directory, &name) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(source) => {
            return Err(EligibilityError::Io {
                path: path.to_owned(),
                source,
            });
        }
    };
    read_existing_from(file, path, key, directory)
}

fn read_existing_from(
    file: File,
    path: &Path,
    key: &EligibilityKey,
    #[cfg(unix)] directory: &File,
) -> Result<Option<EligibilityDocument>, EligibilityError> {
    let io = |source| EligibilityError::Io {
        path: path.to_owned(),
        source,
    };
    let limit = key
        .document_read_limit(MAX_DOCUMENT_BYTES)
        .map_err(|error| EligibilityError::Invalid {
            path: path.to_owned(),
            reason: error.to_string(),
        })?;
    let mut bytes = Vec::new();
    (&file)
        .take(limit.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(io)?;
    let invalid = |reason: String| EligibilityError::Invalid {
        path: path.to_owned(),
        reason,
    };
    if bytes.len() as u64 > limit {
        return Err(invalid("the document exceeds its size bound".to_owned()));
    }
    check_document_schema(&bytes).map_err(invalid)?;
    let document: EligibilityDocument =
        serde_json::from_slice(&bytes).map_err(|error| invalid(error.to_string()))?;
    let actual = document
        .key
        .digest()
        .map_err(|error| invalid(error.to_string()))?;
    if document.key_sha256 != actual {
        return Err(invalid("eligibility key digest mismatch".into()));
    }
    let current = key.digest().map_err(|error| invalid(error.to_string()))?;
    if document.key != *key || document.key_sha256 != current {
        return Err(EligibilityError::KeyMismatch {
            path: path.to_owned(),
            existing: document.key_sha256,
            current,
        });
    }
    #[cfg(unix)]
    let mut document = document;
    if !document
        .program_references()
        .map_err(|_| invalid("foreign original program evidence references".into()))?
        .is_empty()
    {
        #[cfg(unix)]
        {
            document.load_program_evidence_at(directory).map_err(|_| {
                invalid("original program evidence is unavailable or mismatched".into())
            })?;
        }
        #[cfg(not(unix))]
        return Err(invalid(
            "original program evidence requires available directory custody".into(),
        ));
    }
    #[cfg(unix)]
    {
        let named = open_read_at(directory, &document_name(path)?).map_err(io)?;
        program_evidence::ensure_same_file(&file, &named)
            .map_err(|_| invalid("original eligibility metadata entry was replaced".into()))?;
    }
    Ok(Some(document))
}

/// Writes the document: a private (0600) staging file beside `path`, fsynced,
/// then renamed over it. Only a same-key document is ever replaced
/// ([`read_existing`] refuses any other).
#[cfg(unix)]
pub fn write_document(path: &Path, document: &EligibilityDocument) -> Result<(), EligibilityError> {
    write_document_with(path, document, |_| Ok(()), |_, _, _| Ok(()))
}

#[cfg(unix)]
fn write_document_with(
    path: &Path,
    document: &EligibilityDocument,
    after_copy: impl FnOnce(&File) -> anyhow::Result<()>,
    after_stage: impl FnOnce(&File, &str, &File) -> anyhow::Result<()>,
) -> Result<(), EligibilityError> {
    use std::os::fd::AsRawFd as _;
    let invalid = |reason: &str| EligibilityError::Invalid {
        path: path.to_owned(),
        reason: reason.into(),
    };
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let name = document_name(path)?;
    let directory = aiperf_core::fsio::artifact_file::open_run_directory(parent)
        .map_err(|_| invalid("original eligibility directory is unavailable"))?;
    // All subsequent effects stay beneath this same held parent, including when
    // its pathname is renamed or replaced during a companion transfer.
    document
        .copy_program_evidence_at(&directory)
        .map_err(|_| invalid("original program evidence transfer did not complete"))?;
    after_copy(&directory).map_err(|_| invalid("eligibility publication interrupted"))?;
    read_existing_at(&directory, path, &document.key)?;
    let mut bytes =
        serde_json::to_vec_pretty(document).map_err(|error| invalid(&error.to_string()))?;
    bytes.push(b'\n');
    let (temporary, mut staged) = program_evidence::stage_file(&directory, "eligibility")
        .map_err(|_| invalid("eligibility metadata staging failed"))?;
    let result = (|| -> anyhow::Result<()> {
        staged.write_all(&bytes)?;
        staged.sync_all()?;
        after_stage(&directory, &temporary, &staged)?;
        let staged_read =
            aiperf_core::fsio::artifact_file::open_regular_file_at(&directory, &temporary)?;
        program_evidence::ensure_same_file(&staged, &staged_read)?;
        anyhow::ensure!(
            program_evidence::stream_file(&staged_read, bytes.len() as u64, None)?
                == format!("{:x}", Sha256::digest(&bytes)),
            "eligibility staging bytes changed"
        );
        let named_stage =
            aiperf_core::fsio::artifact_file::open_regular_file_at(&directory, &temporary)?;
        program_evidence::ensure_same_file(&staged, &named_stage)?;
        let temporary = std::ffi::CString::new(temporary.as_str())?;
        // SAFETY: both single-component names and the original parent descriptor
        // are live. No parent pathname is consulted for metadata publication.
        if unsafe {
            libc::renameat(
                directory.as_raw_fd(),
                temporary.as_ptr(),
                directory.as_raw_fd(),
                name.as_ptr(),
            )
        } < 0
        {
            return Err(std::io::Error::last_os_error().into());
        }
        directory.sync_all()?;
        let published = open_read_at(&directory, &name)?;
        program_evidence::ensure_same_file(&staged, &published)?;
        anyhow::ensure!(
            program_evidence::stream_file(&published, bytes.len() as u64, None)?
                == format!("{:x}", Sha256::digest(&bytes)),
            "eligibility published bytes changed"
        );
        let named = open_read_at(&directory, &name)?;
        program_evidence::ensure_same_file(&published, &named)?;
        Ok(())
    })();
    // Rename consumes the stage on success. On failure, remove only our own
    // remaining staging inode; never delete a final or replacement entry.
    let cleanup = program_evidence::remove_own_stage(&directory, &temporary, &staged);
    match (result, cleanup) {
        (Ok(()), Ok(())) => Ok(()),
        _ => Err(invalid("eligibility metadata publication did not complete")),
    }
}

/// Writes singleton metadata where descriptor-relative custody is unavailable.
#[cfg(not(unix))]
pub fn write_document(path: &Path, document: &EligibilityDocument) -> Result<(), EligibilityError> {
    let io = |source| EligibilityError::Io {
        path: path.to_owned(),
        source,
    };
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = path.file_name().ok_or_else(|| EligibilityError::Invalid {
        path: path.to_owned(),
        reason: "the output path names no file".to_owned(),
    })?;
    if !document
        .program_references()
        .map_err(|_| EligibilityError::Invalid {
            path: path.to_owned(),
            reason: "foreign original program evidence references".into(),
        })?
        .is_empty()
    {
        return Err(EligibilityError::Invalid {
            path: path.to_owned(),
            reason: "original program evidence requires available directory custody".into(),
        });
    }
    let stem = file_name.to_string_lossy();
    let mut bytes =
        serde_json::to_vec_pretty(document).map_err(|error| EligibilityError::Invalid {
            path: path.to_owned(),
            reason: error.to_string(),
        })?;
    bytes.push(b'\n');
    let mut staging = None;
    let result = (|| {
        let (name, mut file) = aiperf_core::fsio::staging_name::create_staged(&stem, |name| {
            create_new(&parent.join(name))
        })?;
        let staged = staging.insert(parent.join(name));
        file.write_all(&bytes)?;
        file.sync_all()?;
        std::fs::rename(staged, path)?;
        File::open(parent)?.sync_all()
    })();
    if result.is_err()
        && let Some(staged) = &staging
    {
        let _ = std::fs::remove_file(staged);
    }
    result.map_err(io)
}

#[cfg(not(unix))]
fn create_new(path: &Path) -> std::io::Result<File> {
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
}

#[cfg(unix)]
fn document_name(path: &Path) -> Result<std::ffi::CString, EligibilityError> {
    use std::os::unix::ffi::OsStrExt as _;
    path.file_name()
        .and_then(|name| std::ffi::CString::new(name.as_bytes()).ok())
        .ok_or_else(|| EligibilityError::Invalid {
            path: path.to_owned(),
            reason: "the output path names no valid file".into(),
        })
}

#[cfg(unix)]
fn open_read_at(directory: &File, name: &std::ffi::CStr) -> std::io::Result<File> {
    use std::os::fd::{AsRawFd as _, FromRawFd as _};
    // SAFETY: the caller supplies a checked single document filename and a held
    // parent; NONBLOCK prevents a substituted FIFO from hanging the read.
    let descriptor = unsafe {
        libc::openat(
            directory.as_raw_fd(),
            name.as_ptr(),
            libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK,
        )
    };
    if descriptor < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: a successful openat returned a fresh owned descriptor.
    let file = unsafe { File::from_raw_fd(descriptor) };
    if !file.metadata()?.is_file() {
        return Err(std::io::ErrorKind::InvalidData.into());
    }
    Ok(file)
}

#[cfg(not(unix))]
fn open_read(path: &Path) -> std::io::Result<File> {
    File::open(path)
}

// Every caller sits in a `#[cfg(unix)]` module (`oracle_execution`,
// `program_bundle`), so gating on `test` alone leaves `tempdir` unused on
// Windows and the warnings-denied build fails on dead code. Gate the include
// at the granularity of its references.
#[cfg(all(test, unix))]
use aiperf_test_support::scratch;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::wire::trial::record::StageFailure;
    use crate::model::wire::trial::stage::TrialStage;
    use crate::runs::trial::TrialRecord;

    pub(super) fn prepared_program_bindings(count: usize) -> Vec<BoundHarborTask> {
        use crate::execution::task::harbor::OriginalHarborTask;
        use crate::execution::task::image::{PreparedImage, PreparedVerifierImage};
        use crate::execution::task::source_identity::TaskSourceIdentity;
        use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};

        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join("tests")).unwrap();
        std::fs::write(root.path().join("tests/test.sh"), "exit 0\n").unwrap();
        std::fs::write(root.path().join("instruction.md"), "Root").unwrap();
        let mut authored = "schema_version = '1.0'\n[environment]\ndocker_image = 'agent:source'\nworkdir = '/work'\n".to_owned();
        for ordinal in 0..count {
            let step = root.path().join(format!("steps/step-{ordinal}"));
            std::fs::create_dir_all(&step).unwrap();
            std::fs::write(step.join("instruction.md"), format!("Step {ordinal}")).unwrap();
            authored.push_str(&format!("[[steps]]\nname = 'step-{ordinal}'\n[steps.agent]\ntimeout_sec = {agent_timeout}\n[steps.verifier]\ntimeout_sec = {verifier_timeout}\nenvironment_mode = 'separate'\n[steps.verifier.environment]\ndocker_image = 'checker:{ordinal}'\nworkdir = '/checker-{ordinal}'\nnetwork_mode = '{network}'\n", agent_timeout = ordinal + 2, verifier_timeout = ordinal + 5, network = if ordinal % 2 == 0 { "no-network" } else { "public" }));
        }
        std::fs::write(root.path().join("task.toml"), authored).unwrap();
        let imported = HarborImporter::new(&NativeSourceAcquirer)
            .import(&HarborSource::local(root.path().to_string_lossy()).unwrap())
            .unwrap();
        let identity = TaskSourceIdentity::from_package(&imported, "uv-program");
        let mut bindings = OriginalHarborTask::materialize(imported)
            .unwrap()
            .bind_step(identity, 0, None)
            .unwrap()
            .into_program_bindings()
            .unwrap();
        let config = serde_json::from_value(serde_json::json!({
            "schema":"aiperf.eval/1", "dataset":{"kind":"instruction","instruction":"fixture"},
            "agent":{"kind":"native","preset":"echo"}
        }))
        .unwrap();
        for (ordinal, binding) in bindings.iter_mut().enumerate() {
            binding.resolve_task_environment(&config, |_| None).unwrap();
            binding.image = TaskImage::Prepared(PreparedImage {
                image_id: "agent-observation".into(),
                entry_sha256: format!("row-{ordinal}"),
                uv_is_proven: true,
                emulation: None,
            });
            let verifier = binding.verifier.as_mut().unwrap();
            verifier.image = Some(PreparedVerifierImage {
                image_id: format!("checker-observation-{ordinal}"),
                source_digest: verifier.source_digest.clone(),
                entry_sha256: format!("row-{ordinal}"),
                uv_is_proven: true,
                image_selection: None,
                compose_cache_observation: None,
                workdir: verifier.workdir.clone().unwrap(),
                emulation: None,
            });
        }
        bindings
    }

    #[test]
    fn uv_flags_include_later_original_agent_and_separate_verifier_bindings() {
        let mut bindings = prepared_program_bindings(2);
        let program = BoundHarborTask::from_prepared_bindings(bindings.clone()).unwrap();
        assert!(!has_unproven_uv(&program));
        let TaskImage::Prepared(agent) = &mut bindings[1].image else {
            panic!("prepared fixture")
        };
        agent.uv_is_proven = false;
        let program = BoundHarborTask::from_prepared_bindings(bindings.clone()).unwrap();
        assert!(has_unproven_uv(&program));
        assert!(!has_unproven_uv(&bindings[0]));
        let TaskImage::Prepared(agent) = &mut bindings[1].image else {
            panic!("prepared fixture")
        };
        agent.uv_is_proven = true;
        bindings[1]
            .verifier
            .as_mut()
            .unwrap()
            .image
            .as_mut()
            .unwrap()
            .uv_is_proven = false;
        let program = BoundHarborTask::from_prepared_bindings(bindings).unwrap();
        assert!(has_unproven_uv(&program));
    }

    #[test]
    fn reference_plans_select_each_original_allowance_and_verifier_network() {
        let multipliers = crate::capture::run_config::TimeoutMultipliers {
            agent: Some(2.0),
            verifier: Some(3.0),
            ..Default::default()
        };
        let mut bindings = prepared_program_bindings(2);
        for binding in &mut bindings {
            binding.bind_timeout_multipliers(Some(multipliers)).unwrap();
        }
        let program = BoundHarborTask::from_prepared_bindings(bindings).unwrap();
        let sandbox = serde_json::from_value(
            serde_json::json!({"verify":"authored", "verifier_egress":"authored"}),
        )
        .unwrap();
        for wall in [None, Some(7.25)] {
            let key =
                EligibilityKey::for_tasks(&sandbox, wall, Some(multipliers), &[&program]).unwrap();
            let timing = key.timing_for_tasks(&[&program]).unwrap();
            let plans = reference_attempt_plans(&sandbox, &key, &program, &timing[0]).unwrap();
            let expected = if wall.is_some() {
                [14_500, 14_500]
            } else {
                [4_000, 6_000]
            };
            assert_eq!(
                plans
                    .iter()
                    .map(|plan| plan.agent_budget)
                    .collect::<Vec<_>>(),
                expected.map(|millis| Some(std::time::Duration::from_millis(millis)))
            );
            assert_eq!(
                plans[0].networks.verifier,
                crate::model::wire::policy::PhaseNetwork::NoNetwork
            );
            assert_eq!(
                plans[1].networks.verifier,
                crate::model::wire::policy::PhaseNetwork::Public
            );
            let retained = program.prepared_program().unwrap().bindings();
            assert_eq!(
                retained[0].verifier_timeout(),
                Some(std::time::Duration::from_secs(15))
            );
            assert_eq!(
                retained[1].verifier_timeout(),
                Some(std::time::Duration::from_secs(18))
            );
            assert!(retained[0].original_step().is_followed_by(&retained[1]));
        }
    }

    #[test]
    fn compact_program_timing_keeps_key_size_independent_of_authored_step_count() {
        let sandbox = serde_json::from_value(
            serde_json::json!({"verify":"authored", "verifier_egress":"authored"}),
        )
        .unwrap();
        let mut lengths = Vec::new();
        let mut digests = Vec::new();
        for count in [2, 128] {
            let program =
                BoundHarborTask::from_prepared_bindings(prepared_program_bindings(count)).unwrap();
            let key = EligibilityKey::for_tasks(&sandbox, None, None, &[&program]).unwrap();
            key.timing_for_tasks(&[&program]).unwrap();
            let policy = key.program_timing.as_ref().unwrap();
            let fields = serde_json::to_value(policy).unwrap();
            let mut names = fields
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>();
            names.sort_unstable();
            assert_eq!(
                names,
                [
                    "agent_multiplier_bits",
                    "encoded_length",
                    "encoded_sha256",
                    "programs",
                    "sha256"
                ]
            );
            let digits = policy.encoded_length.to_string().len();
            assert!((1..=u64::MAX.to_string().len()).contains(&digits));
            lengths.push((serde_json::to_vec(&key).unwrap().len(), digits));
            digests.push(key.digest().unwrap());
        }
        // Only the decimal width of the checked u64 byte count may grow; no
        // per-step collection enters the fixed-field key.
        assert_eq!(lengths[0].0 - lengths[0].1, lengths[1].0 - lengths[1].1);
        assert!(lengths[0].0.abs_diff(lengths[1].0) < u64::MAX.to_string().len());
        assert_ne!(digests[0], digests[1]);
    }

    #[test]
    fn program_timing_changes_cache_domain_and_binds_each_original_allowance() {
        let mut bindings = prepared_program_bindings(2);
        let multipliers = crate::capture::run_config::TimeoutMultipliers {
            agent: Some(2.0),
            verifier: Some(3.0),
            ..Default::default()
        };
        for binding in &mut bindings {
            binding.bind_timeout_multipliers(Some(multipliers)).unwrap();
        }
        let program = BoundHarborTask::from_prepared_bindings(bindings.clone()).unwrap();
        let sandbox = serde_json::from_value(
            serde_json::json!({"verify":"authored", "verifier_egress":"authored"}),
        )
        .unwrap();
        let key =
            EligibilityKey::for_tasks(&sandbox, None, Some(multipliers), &[&program]).unwrap();
        let policy = key.program_timing.as_ref().unwrap();
        assert_eq!(policy.programs, 1);
        assert_eq!(policy.sha256.len(), 64);
        assert_eq!(
            bindings
                .iter()
                .map(|binding| {
                    crate::execution::task::timing::reference_program_agent_allowance(
                        policy,
                        None,
                        binding.manifest.agent_timeout,
                    )
                    .unwrap()
                    .unwrap()
                    .as_secs()
                })
                .collect::<Vec<_>>(),
            [4, 6]
        );
        assert_eq!(
            bindings
                .iter()
                .map(|binding| binding.verifier_timeout().unwrap().as_secs())
                .collect::<Vec<_>>(),
            [15, 18]
        );
        assert!(!serde_json::to_string(policy).unwrap().contains("steps"));
        key.timing_for_tasks(&[&program]).unwrap();
        let mut untimed = key.clone();
        untimed.program_timing = None;
        assert_ne!(key.digest().unwrap(), untimed.digest().unwrap());
        assert!(untimed.timing_for_tasks(&[&program]).is_err());
        let root = tempfile::tempdir().unwrap();
        let output = root.path().join("eligibility.json");
        write_document(&output, &document(untimed)).unwrap();
        let bytes = std::fs::read(&output).unwrap();
        assert!(matches!(
            read_existing(&output, &key),
            Err(EligibilityError::KeyMismatch { .. })
        ));
        assert_eq!(std::fs::read(&output).unwrap(), bytes);
        let mut foreign = key.clone();
        foreign
            .program_timing
            .as_mut()
            .unwrap()
            .sha256
            .replace_range(
                0..1,
                if policy.sha256.starts_with('0') {
                    "1"
                } else {
                    "0"
                },
            );
        assert!(foreign.timing_for_tasks(&[&program]).is_err());
        let mut incomplete = key.clone();
        incomplete.program_timing.as_mut().unwrap().programs += 1;
        assert!(incomplete.timing_for_tasks(&[&program]).is_err());
        let mut changed = key.clone();
        changed
            .program_timing
            .as_mut()
            .unwrap()
            .agent_multiplier_bits = Some(3.0_f64.to_bits());
        assert_ne!(changed.digest().unwrap(), key.digest().unwrap());
        bindings[1].manifest.agent_timeout = Some(std::time::Duration::from_secs(99));
        let changed_program = BoundHarborTask::from_prepared_bindings(bindings.clone()).unwrap();
        assert!(key.timing_for_tasks(&[&changed_program]).is_err());
        let singleton =
            EligibilityKey::for_tasks(&sandbox, None, Some(multipliers), &[&bindings[0]]).unwrap();
        assert!(singleton.program_timing.is_none());
        let serialized = serde_json::to_vec(&singleton).unwrap();
        assert!(
            serde_json::from_slice::<serde_json::Value>(&serialized)
                .unwrap()
                .get("program_timing")
                .is_none()
        );
        let mut expected_v4 = Sha256::new();
        expected_v4.update(b"aiperf:eval-eligibility-key-v4\0");
        expected_v4.update(serialized);
        assert_eq!(
            singleton.digest().unwrap(),
            format!("{:x}", expected_v4.finalize())
        );
    }

    /// The committed list decodes under this producer's version, names the
    /// six deterministic failures and the one timeout-dependent task of the
    /// pinned Harbor README (lines 181-198), and cites that source.
    #[test]
    fn the_pinned_known_issues_list_is_the_producers_version() {
        let issues = KnownIssues::pinned().expect("the committed list decodes");
        assert_eq!(issues.version, KNOWN_ISSUES_VERSION);
        assert_eq!(issues.dataset, "swebench-verified");
        assert_eq!(
            issues.source.revision,
            "bf991e490394ef9c3250a6db2bc5cbda903cb4c3"
        );
        let deterministic: Vec<_> = issues
            .deterministic_oracle_failures
            .iter()
            .map(|issue| issue.task.as_str())
            .collect();
        assert_eq!(
            deterministic,
            [
                "astropy__astropy-8872",
                "astropy__astropy-7606",
                "astropy__astropy-8707",
                "django__django-10097",
                "sphinx-doc__sphinx-8595",
                "sphinx-doc__sphinx-9711",
            ]
        );
        assert_eq!(issues.timeout_dependent.len(), 1);
        assert_eq!(
            issues.kind_of("scikit-learn__scikit-learn-14710"),
            Some(KnownIssueKind::TimeoutDependent)
        );
        assert_eq!(issues.kind_of("django__django-11099"), None);
    }

    fn record(verification: VerifyRecord) -> TrialRecord {
        let mut record = TrialRecord::failed(TrialStage::Verify, "passive classification fixture");
        record.image_id = Some("sha256:image".to_owned());
        record.verification = verification;
        record
    }

    fn verified(reward: f64) -> VerifyRecord {
        VerifyRecord::Verified {
            metrics: BTreeMap::from([("reward".to_owned(), reward)]),
            exit_status: 0,
            apply: crate::model::wire::trial::record::PatchApply::Index,
            reward_digest: "d".to_owned(),
            is_reward_json: false,
        }
    }

    fn ran(verification: VerifyRecord) -> OracleRun {
        OracleRun::Ran {
            record: Box::new(record(verification)),
            solve: Some(ToolTermination::Exited { code: 0 }),
        }
    }

    #[test]
    fn verdicts_follow_the_verification_terminal() {
        let row = |run| classify("t".to_owned(), 0, run).verdict;
        assert_eq!(
            row(ran(verified(1.0))),
            EligibilityVerdict::Eligible { reward: 1.0 }
        );
        assert_eq!(
            row(ran(verified(0.0))),
            EligibilityVerdict::Excluded {
                reason: ExclusionReason::OracleFailed,
                reward: Some(0.0)
            }
        );
        assert_eq!(
            row(OracleRun::NoSolution),
            EligibilityVerdict::Excluded {
                reason: ExclusionReason::NoSolution,
                reward: None
            }
        );
        assert!(matches!(
            row(ran(VerifyRecord::PatchApplyFailed {})),
            EligibilityVerdict::Excluded {
                reason: ExclusionReason::PatchApplyFailed,
                ..
            }
        ));
        assert!(matches!(
            row(ran(VerifyRecord::Failed(StageFailure {
                stage: TrialStage::Verify,
                reason: "daemon".to_owned(),
                admission: None,
            }))),
            EligibilityVerdict::InfrastructureFailed { stage, .. } if stage == "verify"
        ));
        for cause in [
            crate::model::wire::trial::record::NoRewardCause::VerifierTimeout,
            crate::model::wire::trial::record::NoRewardCause::RewardAbsent,
            crate::model::wire::trial::record::NoRewardCause::RewardInvalid,
        ] {
            assert_eq!(
                row(ran(VerifyRecord::NoReward {
                    cause,
                    exit_status: None
                })),
                EligibilityVerdict::Excluded {
                    reason: ExclusionReason::OracleFailed,
                    reward: None
                }
            );
        }
        let mut no_reward = verified(1.0);
        if let VerifyRecord::Verified { metrics, .. } = &mut no_reward {
            metrics.clear();
        }
        assert!(matches!(
            row(ran(no_reward)),
            EligibilityVerdict::InfrastructureFailed { .. }
        ));
    }

    #[test]
    fn exclusions_are_split_by_the_known_issues_list() {
        let row = |task: &str, verdict, known_issue| EligibilityTask {
            task: task.to_owned(),
            ordinal: 0,
            image_id: None,
            solve: None,
            verdict,
            known_issue,
            program: None,
        };
        let excluded = || EligibilityVerdict::Excluded {
            reason: ExclusionReason::OracleFailed,
            reward: Some(0.0),
        };
        let counts = tally(&[
            row("ok", EligibilityVerdict::Eligible { reward: 1.0 }, None),
            row(
                "astropy__astropy-8872",
                excluded(),
                Some(KnownIssueKind::DeterministicOracleFailure),
            ),
            row("mystery", excluded(), None),
            row(
                "django__django-10097",
                EligibilityVerdict::Eligible { reward: 1.0 },
                Some(KnownIssueKind::DeterministicOracleFailure),
            ),
            row(
                "infra",
                EligibilityVerdict::InfrastructureFailed {
                    stage: "provision".to_owned(),
                    reason: "x".to_owned(),
                },
                None,
            ),
        ]);
        assert_eq!(counts.eligible, 2);
        assert_eq!(counts.excluded, 2);
        assert_eq!(counts.excluded_known, ["astropy__astropy-8872"]);
        assert_eq!(counts.excluded_unexplained, ["mystery"]);
        assert_eq!(counts.eligible_known_issues, ["django__django-10097"]);
        assert_eq!(counts.infrastructure_failed, 1);
    }

    fn key() -> EligibilityKey {
        EligibilityKey {
            lock_sha256: "lock".to_owned(),
            image_ledger_sha256: Some("ledger".to_owned()),
            verify: VerifyMode::Fresh,
            verifier_egress: VerifierEgress::None,
            verifier_version: VERIFIER_VERSION.to_owned(),
            oracle_budget: OracleBudgetPolicy::TaskAuthored,
            task_timing: None,
            program_timing: None,
        }
    }

    fn document(key: EligibilityKey) -> EligibilityDocument {
        EligibilityDocument {
            schema: ELIGIBILITY_SCHEMA.to_owned(),
            key_sha256: key.digest().unwrap(),
            key,
            known_issues: KnownIssuesBinding {
                version: 1,
                sha256: "s".to_owned(),
                dataset: "swebench-verified".to_owned(),
                applies: false,
            },
            tasks: Vec::new(),
            counts: EligibilityCounts::default(),
            uv_unproven: Vec::new(),
            pending: Vec::new(),
            complete: true,
            program_files: Default::default(),
        }
    }

    #[test]
    fn independent_grader_semantics_never_reuse_other_version_verifier_verdicts() {
        let mut current = key();
        current.oracle_budget = OracleBudgetPolicy::from_wall_time_seconds(Some(600.0)).unwrap();
        assert_eq!(current.verifier_version, "aiperf.eval.verify/0");
        for version in [
            "aiperf.eval.verify/1",
            "aiperf.eval.verify/2",
            "aiperf.eval.verify/3",
            "aiperf.eval.verify/4",
        ] {
            let mut other_version = current.clone();
            other_version.verifier_version = version.to_owned();
            assert_ne!(current.digest().unwrap(), other_version.digest().unwrap());
            let root = tempfile::tempdir().unwrap();
            let path = root.path().join("eligibility.json");
            write_document(&path, &document(other_version)).unwrap();
            let bytes = std::fs::read(&path).unwrap();
            assert!(matches!(
                read_existing(&path, &current),
                Err(EligibilityError::KeyMismatch { .. })
            ));
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
        }
    }

    #[test]
    fn oracle_budget_keys_use_canonical_durations_and_reject_invalid_inputs() {
        let policy = OracleBudgetPolicy::from_wall_time_seconds(Some(60.25)).unwrap();
        assert_eq!(
            policy,
            OracleBudgetPolicy::Override {
                seconds: 60,
                nanoseconds: 250_000_000
            }
        );
        assert_eq!(
            serde_json::from_value::<OracleBudgetPolicy>(serde_json::to_value(&policy).unwrap())
                .unwrap(),
            policy
        );
        for value in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::MAX] {
            assert!(OracleBudgetPolicy::from_wall_time_seconds(Some(value)).is_err());
        }
        assert!(
            serde_json::from_value::<OracleBudgetPolicy>(
                serde_json::json!({"override": {"seconds": 60, "nanoseconds": 1_000_000_000}})
            )
            .is_err()
        );
        let mut explicit = key();
        explicit.oracle_budget = policy;
        assert_ne!(explicit.digest().unwrap(), key().digest().unwrap());
        let mut other = explicit.clone();
        other.oracle_budget = OracleBudgetPolicy::from_wall_time_seconds(Some(240.0)).unwrap();
        assert_ne!(explicit.digest().unwrap(), other.digest().unwrap());
    }

    #[test]
    fn timing_absence_preserves_canonical_v3_key_bytes() {
        let untimed = key();
        let bytes = serde_json::to_vec(&untimed).unwrap();
        assert!(
            serde_json::from_slice::<serde_json::Value>(&bytes)
                .unwrap()
                .get("task_timing")
                .is_none()
        );
        assert_eq!(
            untimed.digest().unwrap(),
            "d07a8e148657608817306813bcf2c569eae4b4ecda2a20271ff0ed8da89d2548"
        );
        let decoded: EligibilityKey = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(decoded.task_timing, None);
        assert_eq!(serde_json::to_vec(&decoded).unwrap(), bytes);
    }

    #[test]
    fn posture_variants_serialize_byte_identically_to_the_label_encoding() {
        /// The pre-typing encoding: the same key with the posture fields
        /// held as their fidelity-label strings.
        #[derive(Serialize)]
        struct LabelledKey {
            lock_sha256: String,
            image_ledger_sha256: Option<String>,
            verify: String,
            verifier_egress: String,
            verifier_version: String,
            oracle_budget: OracleBudgetPolicy,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            task_timing: Option<Vec<crate::model::wire::budget::ReferenceTaskTiming>>,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            program_timing: Option<crate::model::wire::budget::ReferenceProgramTimingBinding>,
        }
        for verify in [VerifyMode::Authored, VerifyMode::Fresh, VerifyMode::InPlace] {
            for egress in [
                VerifierEgress::Authored,
                VerifierEgress::None,
                VerifierEgress::OfflinePrewarmed,
            ] {
                let key = EligibilityKey {
                    verify,
                    verifier_egress: egress,
                    ..key()
                };
                let labelled = LabelledKey {
                    lock_sha256: key.lock_sha256.clone(),
                    image_ledger_sha256: key.image_ledger_sha256.clone(),
                    verify: verify.label().to_owned(),
                    verifier_egress: egress.label().to_owned(),
                    verifier_version: key.verifier_version.clone(),
                    oracle_budget: key.oracle_budget.clone(),
                    task_timing: key.task_timing.clone(),
                    program_timing: key.program_timing.clone(),
                };
                let bytes = serde_json::to_vec(&key).unwrap();
                assert_eq!(bytes, serde_json::to_vec(&labelled).unwrap());
                assert_eq!(
                    serde_json::from_slice::<EligibilityKey>(&bytes).unwrap(),
                    key
                );
            }
        }
        // The configuration spelling is not a label: the durable key fails
        // closed rather than decoding `fresh` as `fresh_verify`.
        let mut config_spelling = serde_json::to_value(key()).unwrap();
        config_spelling["verify"] = serde_json::json!("fresh");
        assert!(serde_json::from_value::<EligibilityKey>(config_spelling).is_err());
    }

    #[test]
    fn previous_schema_caches_are_refused_without_overwriting() {
        for schema in ["aiperf.eval.eligibility/1", "aiperf.eval.eligibility/2"] {
            let root = tempfile::tempdir().unwrap();
            let path = root.path().join("eligibility.json");
            let mut previous = serde_json::to_value(document(key())).unwrap();
            previous["schema"] = serde_json::json!(schema);
            if schema.ends_with("/1") {
                previous["key"]
                    .as_object_mut()
                    .unwrap()
                    .remove("oracle_budget");
            }
            let bytes = serde_json::to_vec(&previous).unwrap();
            std::fs::write(&path, &bytes).unwrap();
            let error = read_existing(&path, &key()).unwrap_err();
            assert!(error.to_string().contains("recompute"));
            assert!(error.to_string().contains("new output"));
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
        }
    }

    #[cfg(unix)]
    #[test]
    fn document_publication_holds_original_parent_through_replacement_and_retry() {
        for failure in ["none", "before-stage", "after-stage", "replaced-stage"] {
            let interrupted = failure != "none";
            let root = tempfile::tempdir().unwrap();
            let source = tempfile::tempdir().unwrap();
            let original = root.path().join("original");
            let moved = root.path().join("moved");
            std::fs::create_dir(&original).unwrap();
            let bindings =
                BoundHarborTask::from_prepared_bindings(prepared_program_bindings(2)).unwrap();
            let sandbox = serde_json::from_value(
                serde_json::json!({"verify":"authored", "verifier_egress":"authored"}),
            )
            .unwrap();
            let key = EligibilityKey::for_tasks(&sandbox, None, None, &[&bindings]).unwrap();
            let mut document = document(key.clone());
            let held = aiperf_core::fsio::artifact_file::open_run_directory(source.path()).unwrap();
            let inputs = [EligibilityInput {
                task: &bindings,
                plans: reference_attempt_plans(
                    &sandbox,
                    &key,
                    &bindings,
                    &key.task_timing.as_ref().unwrap()[0],
                )
                .unwrap(),
                is_uv_unproven: false,
            }];
            let reference =
                program_inputs::publish(&held, &inputs, &key, &mut document.program_files)
                    .unwrap()
                    .unwrap();
            let mut bytes = Vec::new();
            std::io::Read::read_to_end(
                &mut document.program_files.file(&reference).unwrap(),
                &mut bytes,
            )
            .unwrap();
            // A genuine unjudged checkpoint still carries the full canonical
            // cohort. Publication exercises custody without inventing a grade.
            document.pending = execution_task_ids(std::iter::once((
                bindings.manifest.name.as_str(),
                bindings.manifest.ordinal,
            )));
            document.complete = false;
            document.validate_program_evidence().unwrap();
            let output = original.join("eligibility.json");
            let mut stage_name = None;
            let mut expected = serde_json::to_vec_pretty(&document).unwrap();
            expected.push(b'\n');
            let result = write_document_with(
                &output,
                &document,
                |_| {
                    std::fs::rename(&original, &moved)?;
                    std::fs::create_dir(&original)?;
                    std::fs::write(
                        original.join("eligibility.json"),
                        b"foreign replacement namespace",
                    )?;
                    if failure == "before-stage" {
                        anyhow::bail!("injected interruption before staging");
                    }
                    Ok(())
                },
                |directory, name, staged| {
                    // Prove this failure is after actual metadata bytes reached
                    // the original moved held parent's real create-new stage.
                    assert_eq!(staged.metadata()?.len(), expected.len() as u64);
                    assert!(!expected.is_empty());
                    let named =
                        aiperf_core::fsio::artifact_file::open_regular_file_at(directory, name)?;
                    program_evidence::ensure_same_file(staged, &named)?;
                    assert_eq!(std::fs::read(moved.join(name))?, expected);
                    stage_name = Some(name.to_owned());
                    std::fs::write(original.join(name), b"foreign same-name replacement stage")?;
                    if failure == "replaced-stage" {
                        std::fs::rename(moved.join(name), moved.join("detached-own-stage"))?;
                        aiperf_core::fsio::artifact_file::write_create_new_at(
                            directory,
                            name,
                            b"foreign original-parent stage",
                        )?;
                    }
                    if interrupted {
                        anyhow::bail!("injected interruption after actual staging");
                    }
                    Ok(())
                },
            );
            assert_eq!(stage_name.is_some(), failure != "before-stage");
            if let Some(name) = &stage_name {
                assert_eq!(
                    std::fs::read(original.join(name)).unwrap(),
                    b"foreign same-name replacement stage"
                );
                if failure == "replaced-stage" {
                    assert_eq!(
                        std::fs::read(moved.join(name)).unwrap(),
                        b"foreign original-parent stage"
                    );
                    assert_eq!(
                        std::fs::read(moved.join("detached-own-stage")).unwrap(),
                        expected
                    );
                } else {
                    assert!(
                        !moved.join(name).exists(),
                        "own staged entry was not consumed or cleaned"
                    );
                }
            }
            assert_eq!(result.is_err(), interrupted);
            assert_eq!(
                std::fs::read(original.join("eligibility.json")).unwrap(),
                b"foreign replacement namespace"
            );
            assert!(!original.join("eligibility-programs").exists());
            assert_eq!(moved.join("eligibility.json").exists(), !interrupted);
            assert_eq!(
                std::fs::read(
                    moved
                        .join("eligibility-programs")
                        .join(format!("{}.jsonl", reference.sha256))
                )
                .unwrap(),
                bytes
            );
            write_document(&moved.join("eligibility.json"), &document).unwrap();
            assert_eq!(
                read_existing(&moved.join("eligibility.json"), &key).unwrap(),
                Some(document)
            );
            let remaining_stages = std::fs::read_dir(&moved)
                .unwrap()
                .filter(|entry| {
                    entry
                        .as_ref()
                        .unwrap()
                        .file_name()
                        .to_string_lossy()
                        .ends_with(".tmp")
                })
                .count();
            assert_eq!(remaining_stages, usize::from(failure == "replaced-stage"));
            if let Some(name) = stage_name {
                assert_eq!(
                    std::fs::read(original.join(&name)).unwrap(),
                    b"foreign same-name replacement stage"
                );
                if failure == "replaced-stage" {
                    assert_eq!(
                        std::fs::read(moved.join(name)).unwrap(),
                        b"foreign original-parent stage"
                    );
                    assert_eq!(
                        std::fs::read(moved.join("detached-own-stage")).unwrap(),
                        expected
                    );
                }
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn held_document_publication_preserves_non_utf8_operator_filename() {
        use std::os::unix::ffi::OsStringExt as _;
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join(std::ffi::OsString::from_vec(
            b"eligibility-\xff.json".to_vec(),
        ));
        write_document(&path, &document(key())).unwrap();
        assert_eq!(read_existing(&path, &key()).unwrap(), Some(document(key())));
    }

    #[cfg(unix)]
    #[test]
    fn publication_skips_occupied_staging_names_and_preserves_them() {
        let root = tempfile::tempdir().unwrap();
        let pid = std::process::id();
        let occupied: Vec<_> = (7_000..7_003)
            .map(|ordinal| {
                root.path()
                    .join(format!(".eligibility.{pid}-{ordinal}.tmp"))
            })
            .collect();
        for path in &occupied {
            std::fs::write(path, b"foreign").unwrap();
        }
        let path = root.path().join("eligibility.json");
        let forced = aiperf_core::fsio::staging_name::force_ordinals_from(7_000);
        write_document(&path, &document(key())).unwrap();
        assert_eq!(forced.next_ordinal(), 7_004);
        assert_eq!(read_existing(&path, &key()).unwrap(), Some(document(key())));
        for occupied in &occupied {
            assert_eq!(std::fs::read(occupied).unwrap(), b"foreign");
        }
    }

    #[test]
    fn concurrent_publications_share_a_directory_without_staging_collisions() {
        let root = tempfile::tempdir().unwrap();
        std::thread::scope(|scope| {
            for index in 0..8 {
                let path = root.path().join(format!("eligibility-{index}.json"));
                scope.spawn(move || write_document(&path, &document(key())).unwrap());
            }
        });
        let mut names: Vec<_> = std::fs::read_dir(root.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        let expected: Vec<_> = (0..8)
            .map(|index| format!("eligibility-{index}.json"))
            .collect();
        assert_eq!(names, expected, "no staging entry survives");
        for name in &expected {
            let path = root.path().join(name);
            assert_eq!(read_existing(&path, &key()).unwrap(), Some(document(key())));
        }
    }

    #[test]
    fn documents_round_trip_and_another_key_is_never_reused() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("eligibility.json");
        assert!(read_existing(&path, &key()).unwrap().is_none());
        write_document(&path, &document(key())).unwrap();
        assert_eq!(read_existing(&path, &key()).unwrap(), Some(document(key())));
        for change in [
            |key: &mut EligibilityKey| key.image_ledger_sha256 = None,
            |key: &mut EligibilityKey| key.verify = VerifyMode::InPlace,
            |key: &mut EligibilityKey| key.verifier_egress = VerifierEgress::OfflinePrewarmed,
            |key: &mut EligibilityKey| key.lock_sha256 = "other".to_owned(),
            |key: &mut EligibilityKey| key.verifier_version = "other".to_owned(),
        ] {
            let mut other = key();
            change(&mut other);
            assert!(matches!(
                read_existing(&path, &other),
                Err(EligibilityError::KeyMismatch { .. })
            ));
        }
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 1);
    }
}

/// The oracle stage on fixtures, end to end through the real
/// trial lifecycle and environment factory over the in-memory fake
/// provider (a solution's `write` lines are its `solve.sh`).
#[cfg(test)]
mod oracle_tests {
    use std::collections::BTreeMap;
    use std::rc::Rc;
    use std::sync::Arc;
    use std::time::Duration;

    use aiperf_core::clock::Clock;
    use aiperf_core::clock::SimClock;

    use super::*;
    use crate::execution::task::harbor::TaskManifest;
    use crate::model::wire::policy::VerifyMode;
    use crate::runs::trial::fake::{FakeContainerState, FakeScript};
    use aiperf_core::digest::artifact_digest::ArtifactDigest;

    /// A fixture member whose verifier expects `answer.txt` = 42; `solve`
    /// is its `solution/solve.sh`, when it has one.
    fn task(name: &str, solve: Option<&str>) -> BoundHarborTask {
        let root = tempfile::tempdir().expect("tempdir");
        for directory in ["environment", "tests"] {
            std::fs::create_dir(root.path().join(directory)).unwrap();
        }
        std::fs::write(
            root.path().join("environment/fake-image.json"),
            serde_json::to_vec(
                &serde_json::json!({ "task": name, "files": { "answer.txt": "41" } }),
            )
            .unwrap(),
        )
        .unwrap();
        std::fs::write(root.path().join("tests/test.sh"), "#!/bin/sh\n").unwrap();
        std::fs::write(
            root.path().join("tests/fake-expect.json"),
            br#"{"answer.txt":"42"}"#,
        )
        .unwrap();
        if let Some(solve) = solve {
            std::fs::create_dir(root.path().join("solution")).unwrap();
            std::fs::write(root.path().join("solution/solve.sh"), solve).unwrap();
        }
        let digest = ArtifactDigest::from_bytes(name.as_bytes());
        BoundHarborTask::synthetic(
            TaskManifest {
                name: name.to_owned(),
                ordinal: 0,
                dataset_name: "swebench-verified".to_owned(),
                lock_sha256: "1".repeat(64),
                selection_sha256: "2".repeat(64),
                harbor_sha256: "3".repeat(64),
                source_digest: digest.clone(),
                normalized_package_digest: digest,
                workdir: "/testbed".to_owned(),
                user: None,
                verifier_user: None,
                environment: BTreeMap::new(),
                verifier_environment: BTreeMap::new(),
                resources: None,
                agent_timeout: Some(Duration::from_secs(600)),
                verifier_timeout: None,
                agent_network: crate::model::wire::policy::PhaseNetwork::NoNetwork,
                verifier_network: crate::model::wire::policy::PhaseNetwork::NoNetwork,
            },
            "fix it",
            root,
        )
    }

    fn key(inputs: &[EligibilityInput<'_>], wall_time_seconds: Option<f64>) -> EligibilityKey {
        let sandbox = serde_json::from_value(serde_json::json!({
            "verify": "fresh", "verifier_egress": "none"
        }))
        .unwrap();
        EligibilityKey::for_tasks(
            &sandbox,
            wall_time_seconds,
            None,
            &inputs.iter().map(|input| input.task).collect::<Vec<_>>(),
        )
        .unwrap()
    }
    async fn command(
        sandbox: &SandboxConfig,
        wall_time_seconds: Option<f64>,
        tasks: &[BoundHarborTask],
        output: &Path,
        provider: &crate::runs::trial::LocalProvider,
    ) -> anyhow::Result<EligibilityDocument> {
        let refs: Vec<_> = tasks.iter().collect();
        let key = EligibilityKey::for_tasks(sandbox, wall_time_seconds, None, &refs)?;
        eligibility_command(sandbox, key, tasks, output, provider, None).await
    }

    /// Runs `body` with trial services over the fake provider, inside a
    /// `LocalSet` (the reaper spawns its task there).
    fn with_services<T>(
        state: &Arc<FakeContainerState>,
        body: impl AsyncFnOnce(&TrialServices<'_>) -> T,
    ) -> T {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        tokio::task::LocalSet::new().block_on(&runtime, async {
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker = crate::runs::trial::HarborWorker::open_on(
                &crate::runs::trial::LocalProvider::Fake(state.clone()),
                &clock,
                None,
            )
            .expect("worker");
            let result = body(&worker.services(&clock)).await;
            worker.close().await;
            result
        })
    }

    fn input(task: &BoundHarborTask) -> EligibilityInput<'_> {
        let sandbox = serde_json::from_value(
            serde_json::json!({ "verify": "fresh", "verifier_egress": "none" }),
        )
        .unwrap();
        let key = EligibilityKey::for_tasks(&sandbox, None, None, &[task]).unwrap();
        let timing = key.timing_for_tasks(&[task]).unwrap();
        EligibilityInput {
            task,
            plans: reference_attempt_plans(&sandbox, &key, task, &timing[0]).unwrap(),
            is_uv_unproven: false,
        }
    }

    #[cfg(unix)]
    #[test]
    fn all_cache_hit_reconstruction_retains_original_companion_custody() {
        let (_source, task) =
            crate::runs::trial::eligibility::oracle_execution::tests::fixture(false);
        let inputs = [input(&task)];
        let key = key(&inputs, None);
        let root = tempfile::tempdir().unwrap();
        let state = FakeContainerState::new(FakeScript::default());
        // Genuine original shared-kernel solutions and both graders, not a
        // fabricated successful record or a hash-only transport fixture.
        let previous = with_services(&state, async |svc| {
            run_eligibility(
                &inputs,
                key.clone(),
                "transport",
                None,
                svc,
                &EligibilityCancellation::new(None),
                |_| Ok(()),
            )
            .await
            .unwrap()
        });
        assert_eq!(
            previous.tasks[0].verdict,
            EligibilityVerdict::Eligible { reward: 1.0 }
        );
        let reference = previous.tasks[0].program.clone().unwrap();
        let mut bytes = Vec::new();
        previous
            .program_files
            .file(&reference)
            .unwrap()
            .read_to_end(&mut bytes)
            .unwrap();
        let path = root.path().join("eligibility.json");
        write_document(&path, &previous).unwrap();
        let previous = read_existing(&path, &key).unwrap().unwrap();
        let state = FakeContainerState::new(FakeScript::default());
        let reconstructed = with_services(&state, async |svc| {
            let before = state.log();
            let result = run_eligibility(
                &inputs,
                key.clone(),
                "transport",
                Some(&previous),
                svc,
                &EligibilityCancellation::new(None),
                |_| {
                    panic!("all-cache-hit sweep must not run or checkpoint an Oracle");
                },
            )
            .await
            .unwrap();
            assert_eq!(state.log(), before);
            result
        });
        assert_eq!(reconstructed.tasks, previous.tasks);
        write_document(&path, &reconstructed).unwrap();
        let handoff = tempfile::tempdir().unwrap();
        write_document(
            &handoff.path().join("eligibility.json"),
            &reconstructed.clone(),
        )
        .unwrap();
        assert_eq!(
            std::fs::read(
                handoff
                    .path()
                    .join("eligibility-programs")
                    .join(format!("{}.jsonl", reference.sha256))
            )
            .unwrap(),
            bytes
        );
        let reopened = read_existing(&handoff.path().join("eligibility.json"), &key)
            .unwrap()
            .unwrap();
        assert_eq!(reopened.tasks, previous.tasks);
        let mut detached = reopened;
        detached.program_files = Default::default();
        let missing = tempfile::tempdir().unwrap();
        assert!(write_document(&missing.path().join("eligibility.json"), &detached).is_err());
        assert!(!missing.path().join("eligibility.json").exists());
    }

    #[test]
    fn raw_runner_rejects_incomplete_reordered_or_foreign_original_plan_budgets() {
        let task =
            BoundHarborTask::from_prepared_bindings(super::tests::prepared_program_bindings(2))
                .unwrap();
        let valid = input(&task);
        let key = key(std::slice::from_ref(&valid), None);
        let state = FakeContainerState::new(FakeScript::default());
        with_services(&state, async |svc| {
            let before = state.log();
            for case in 0..8 {
                let mut plans = valid.plans.clone();
                match case {
                    0 => plans.clear(),
                    1 => {
                        plans.pop();
                    }
                    2 => plans.push(plans[1]),
                    3 => plans.swap(0, 1),
                    4 => plans[1].agent_budget = Some(Duration::from_secs(999)),
                    5 => plans[1].verify = VerifyMode::InPlace,
                    6 => {
                        plans[1].networks.agent =
                            crate::model::wire::policy::PhaseNetwork::NoNetwork
                    }
                    7 => {
                        plans[1].networks.verifier =
                            crate::model::wire::policy::PhaseNetwork::Public
                    }
                    _ => panic!("unexpected test case"),
                }
                let inputs = [EligibilityInput {
                    task: &task,
                    plans,
                    is_uv_unproven: false,
                }];
                assert!(
                    run_eligibility(
                        &inputs,
                        key.clone(),
                        "transport",
                        None,
                        svc,
                        &EligibilityCancellation::new(None),
                        |_| panic!("invalid original plans must not checkpoint")
                    )
                    .await
                    .is_err(),
                    "case {case}"
                );
                assert_eq!(state.log(), before);
            }
        });
    }

    #[test]
    fn raw_runner_rejects_budget_and_previous_key_mismatch_before_side_effects() {
        let task = task("gold", Some("write answer.txt 42\n"));
        let inputs = [input(&task)];
        let state = FakeContainerState::new(FakeScript::default());
        with_services(&state, async |svc| {
            let mut previous = run_eligibility(
                &inputs,
                key(&inputs, None),
                "swebench-verified",
                None,
                svc,
                &EligibilityCancellation::new(None),
                |_| Ok(()),
            )
            .await
            .unwrap();
            let operations = state.log();
            let mut checkpoints = 0;
            let mismatched = key(&inputs, Some(300.0));
            assert!(
                run_eligibility(
                    &inputs,
                    mismatched,
                    "swebench-verified",
                    None,
                    svc,
                    &EligibilityCancellation::new(None),
                    |_| {
                        checkpoints += 1;
                        Ok(())
                    }
                )
                .await
                .is_err()
            );
            for case in 0..7 {
                let mut invalid = key(&inputs, None);
                match case {
                    0 => invalid.task_timing = None,
                    1 => invalid.task_timing.as_mut().unwrap().clear(),
                    2 => {
                        let row = invalid.task_timing.as_ref().unwrap()[0].clone();
                        invalid.task_timing.as_mut().unwrap().push(row);
                    }
                    3 => invalid.task_timing.as_mut().unwrap()[0].name = "foreign".to_owned(),
                    4 => invalid.task_timing.as_mut().unwrap()[0].ordinal = 7,
                    5 => invalid.task_timing.as_mut().unwrap()[0].agent_allowance = None,
                    6 => {
                        invalid.task_timing.as_mut().unwrap()[0].verifier_allowance =
                            Duration::ZERO.into()
                    }
                    _ => panic!("unexpected test case"),
                }
                assert!(
                    run_eligibility(
                        &inputs,
                        invalid,
                        "swebench-verified",
                        None,
                        svc,
                        &EligibilityCancellation::new(None),
                        |_| {
                            checkpoints += 1;
                            Ok(())
                        }
                    )
                    .await
                    .is_err(),
                    "case {case}"
                );
                assert_eq!(checkpoints, 0);
                assert_eq!(state.log(), operations);
            }
            previous.key.verifier_version = "aiperf.eval.verify/2".to_owned();
            previous.key_sha256 = previous.key.digest().unwrap();
            let error = run_eligibility(
                &inputs,
                key(&inputs, None),
                "swebench-verified",
                Some(&previous),
                svc,
                &EligibilityCancellation::new(None),
                |_| {
                    checkpoints += 1;
                    Ok(())
                },
            )
            .await
            .unwrap_err();
            assert!(matches!(error, EligibilityError::KeyMismatch { .. }));
            assert_eq!(checkpoints, 0);
            assert_eq!(state.log(), operations);
        });
    }

    #[test]
    fn cache_key_binds_effective_verifier_allowance() {
        let mut task = task("gold", Some("write answer.txt 42\n"));
        let sandbox: SandboxConfig = serde_json::from_value(serde_json::json!({
            "verify": "fresh", "verifier_egress": "none"
        }))
        .unwrap();
        let original = EligibilityKey::for_tasks(&sandbox, None, None, &[&task]).unwrap();
        task.bind_timeout_multipliers(Some(
            serde_json::from_value(serde_json::json!({"verifier": 2.0})).unwrap(),
        ))
        .unwrap();
        let changed = EligibilityKey::for_tasks(&sandbox, None, None, &[&task]).unwrap();
        assert_ne!(
            original.digest().unwrap(),
            changed.digest().unwrap(),
            "effective verifier allowance must participate in cache identity"
        );
    }

    #[test]
    fn cache_key_binds_effective_authored_agent_allowance() {
        let mut task = task("gold", Some("write answer.txt 42\n"));
        let sandbox: SandboxConfig = serde_json::from_value(serde_json::json!({
            "verify": "fresh", "verifier_egress": "none"
        }))
        .unwrap();
        let original = EligibilityKey::for_tasks(&sandbox, None, None, &[&task]).unwrap();
        task.manifest.agent_timeout = Some(Duration::from_secs(300));
        let changed = EligibilityKey::for_tasks(&sandbox, None, None, &[&task]).unwrap();
        assert_ne!(
            original.digest().unwrap(),
            changed.digest().unwrap(),
            "effective Agent allowance must participate in cache identity"
        );
    }

    #[test]
    fn reference_keys_keep_untimed_zero_and_distinct_ordered_members() {
        let mut task = task("gold", Some("write answer.txt 42\n"));
        let sandbox: SandboxConfig = serde_json::from_value(serde_json::json!({
            "verify": "fresh", "verifier_egress": "none"
        }))
        .unwrap();
        task.manifest.agent_timeout = None;
        let untimed = EligibilityKey::for_tasks(&sandbox, None, None, &[&task]).unwrap();
        assert_eq!(
            untimed.task_timing.as_ref().unwrap()[0].agent_allowance,
            None
        );
        task.manifest.agent_timeout = Some(Duration::ZERO);
        let zero = EligibilityKey::for_tasks(&sandbox, None, None, &[&task]).unwrap();
        assert_eq!(
            zero.task_timing.as_ref().unwrap()[0]
                .agent_allowance
                .unwrap()
                .duration(),
            Duration::ZERO
        );
        assert_ne!(untimed.digest().unwrap(), zero.digest().unwrap());
        assert!(EligibilityKey::for_tasks(&sandbox, None, None, &[&task, &task]).is_err());
    }

    #[test]
    fn model_free_command_grades_persists_and_rejects_a_changed_key() {
        let tasks = [task("gold", Some("write answer.txt 42\n"))];
        let sandbox: SandboxConfig = serde_json::from_value(serde_json::json!({
            "verify": "fresh", "verifier_egress": "none"
        }))
        .unwrap();
        let state = FakeContainerState::new(FakeScript::default());
        let provider = crate::runs::trial::LocalProvider::Fake(state.clone());
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("eligibility.json");
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        tokio::task::LocalSet::new().block_on(&runtime, async {
            let document = command(&sandbox, None, &tasks, &output, &provider)
                .await
                .unwrap();
            assert!(document.complete);
            assert_eq!(document.counts.eligible, 1);
            assert_eq!(document.tasks[0].task, "gold");
            assert_eq!(
                document.key,
                key(&tasks.iter().map(input).collect::<Vec<_>>(), None)
            );
            let bytes = std::fs::read(&output).unwrap();
            assert_eq!(
                read_existing(&output, &document.key).unwrap(),
                Some(document)
            );
            let mut changed = sandbox.clone();
            changed.verify = VerifyMode::InPlace;
            let operations = state.log();
            let error = command(&changed, None, &tasks, &output, &provider)
                .await
                .unwrap_err();
            assert!(matches!(
                error.downcast_ref::<EligibilityError>(),
                Some(EligibilityError::KeyMismatch { .. })
            ));
            assert_eq!(state.log(), operations);
            assert_eq!(std::fs::read(&output).unwrap(), bytes);
            let error = command(&sandbox, Some(600.0), &tasks, &output, &provider)
                .await
                .unwrap_err();
            assert!(matches!(
                error.downcast_ref::<EligibilityError>(),
                Some(EligibilityError::KeyMismatch { .. })
            ));
            assert_eq!(state.log(), operations);
            assert_eq!(std::fs::read(&output).unwrap(), bytes);
        });
    }

    #[test]
    fn model_free_command_uses_exact_scaled_reference_key_without_task_mutation() {
        let mut tasks = [task("gold", Some("write answer.txt 42\n"))];
        let sandbox: SandboxConfig = serde_json::from_value(serde_json::json!({
            "verify": "fresh", "verifier_egress": "none"
        }))
        .unwrap();
        let state = FakeContainerState::new(FakeScript::default());
        let provider = crate::runs::trial::LocalProvider::Fake(state.clone());
        let directory = tempfile::tempdir().unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let multipliers: crate::capture::run_config::TimeoutMultipliers = serde_json::from_value(
            serde_json::json!({"general": 2.0, "agent": 3.0, "verifier": 0.5}),
        )
        .unwrap();
        tasks[0]
            .bind_timeout_multipliers(Some(multipliers))
            .unwrap();
        let authored = tasks[0].manifest.agent_timeout;
        tokio::task::LocalSet::new().block_on(&runtime, async {
            for (index, (wall, seconds)) in [(None, 1800), (Some(10.0), 30)].into_iter().enumerate()
            {
                let output = directory.path().join(format!("{index}.json"));
                let expected =
                    EligibilityKey::for_tasks(&sandbox, wall, Some(multipliers), &[&tasks[0]])
                        .unwrap();
                let timing = &expected.task_timing.as_ref().unwrap()[0];
                assert_eq!(
                    timing.agent_allowance.unwrap().duration(),
                    Duration::from_secs(seconds)
                );
                assert_eq!(
                    timing.verifier_allowance.duration(),
                    Duration::from_secs(300)
                );
                let document = eligibility_command(
                    &sandbox,
                    expected.clone(),
                    &tasks,
                    &output,
                    &provider,
                    None,
                )
                .await
                .unwrap();
                assert!(document.complete);
                assert_eq!(document.counts.eligible, 1);
                assert_eq!(document.key, expected);
                assert_eq!(tasks[0].manifest.agent_timeout, authored);
                let operations = state.log();
                let retained = std::fs::read(&output).unwrap();
                let changed = EligibilityKey::for_tasks(
                    &sandbox,
                    wall,
                    Some(crate::capture::run_config::TimeoutMultipliers {
                        agent: Some(4.0),
                        ..multipliers
                    }),
                    &[&tasks[0]],
                )
                .unwrap();
                assert!(
                    eligibility_command(&sandbox, changed, &tasks, &output, &provider, None)
                        .await
                        .is_err()
                );
                assert_eq!(std::fs::read(&output).unwrap(), retained);
                assert_eq!(state.log(), operations);
            }
        });
        assert_eq!(state.live_containers(), 0);
    }

    #[test]
    fn model_free_command_accepts_untimed_authored_and_explicit_finite_budgets() {
        let mut task = task("gold", Some("write answer.txt 42\n"));
        task.manifest.agent_timeout = None;
        let sandbox: SandboxConfig = serde_json::from_value(serde_json::json!({
            "verifier_egress": "none"
        }))
        .unwrap();
        let state = FakeContainerState::new(FakeScript::default());
        let provider = crate::runs::trial::LocalProvider::Fake(state.clone());
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("eligibility.json");
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        tokio::task::LocalSet::new().block_on(&runtime, async {
            for wall in [Some(0.0), Some(-1.0), Some(f64::NAN), Some(f64::INFINITY)] {
                assert!(
                    command(
                        &sandbox,
                        wall,
                        std::slice::from_ref(&task),
                        &output,
                        &provider
                    )
                    .await
                    .is_err()
                );
                assert!(!output.exists());
                assert!(state.log().is_empty());
            }
            assert_eq!(
                OracleBudgetPolicy::TaskAuthored.budget(&task).unwrap(),
                None
            );
            let untimed_output = directory.path().join("untimed.json");
            let untimed = command(
                &sandbox,
                None,
                std::slice::from_ref(&task),
                &untimed_output,
                &provider,
            )
            .await
            .unwrap();
            assert!(untimed.complete);
            assert_eq!(untimed.counts.eligible, 1);
            assert_eq!(untimed.key.oracle_budget, OracleBudgetPolicy::TaskAuthored);
            assert_eq!(task.manifest.agent_timeout, None);
            assert_eq!(
                OracleBudgetPolicy::from_wall_time_seconds(Some(600.0))
                    .unwrap()
                    .budget(&task)
                    .unwrap(),
                Some(Duration::from_secs(600))
            );
            let too_short = directory.path().join("short.json");
            let short = command(
                &sandbox,
                Some(0.000_000_001),
                std::slice::from_ref(&task),
                &too_short,
                &provider,
            )
            .await
            .unwrap();
            assert!(!short.complete);
            assert_eq!(short.counts.infrastructure_failed, 1);
            assert_eq!(short.counts.eligible, 0);
            assert_eq!(state.live_containers(), 0);
            let document = command(&sandbox, Some(600.0), &[task], &output, &provider)
                .await
                .unwrap();
            assert!(document.complete);
            assert_eq!(document.counts.eligible, 1);
            assert_eq!(
                document.key.oracle_budget,
                OracleBudgetPolicy::from_wall_time_seconds(Some(600.0)).unwrap()
            );
        });
    }

    #[test]
    #[ignore = "requires DinD, alpine:3.21, apk access and about three minutes"]
    fn docker_probe_budget_dependent_cached_exclusion() {
        let name = format!("oracle-budget-{}", uuid::Uuid::new_v4().simple());
        let task = task(
            &name,
            Some(
                "#!/bin/sh\nprintf '0\\n' > /testbed/answer.txt\nsleep 120\nprintf '42\\n' > /testbed/answer.txt\n",
            ),
        );
        let root = task
            .private
            .solution(&crate::execution::task::harbor::VerifyStage::enter())
            .unwrap()
            .parent()
            .unwrap();
        std::fs::write(
            root.join("environment/Dockerfile"),
            "FROM alpine:3.21\nRUN apk add --no-cache bash git && mkdir -p /testbed /logs/verifier\nWORKDIR /testbed\nRUN git init -q && git config user.name fixture && git config user.email fixture@example.invalid && printf 'initial\\n' > answer.txt && git add answer.txt && git commit -qm base\n",
        )
        .unwrap();
        std::fs::write(
            root.join("tests/test.sh"),
            "#!/bin/sh\nmkdir -p /logs/verifier\nif [ \"$(cat /testbed/answer.txt)\" = 42 ]; then printf 1; else printf 0; fi > /logs/verifier/reward.txt\n",
        )
        .unwrap();
        struct RemoveImage(String);
        impl Drop for RemoveImage {
            fn drop(&mut self) {
                let _ = std::process::Command::new("docker")
                    .args(["image", "rm", "-f", &self.0])
                    .output();
            }
        }
        let _cleanup = RemoveImage(crate::execution::task::image::task_image_tag(&task));
        let sandbox: SandboxConfig = serde_json::from_value(serde_json::json!({
            "verify": "fresh", "verifier_egress": "none"
        }))
        .unwrap();
        let directory = tempfile::tempdir().unwrap();
        let cached = directory.path().join("cached.json");
        let control = directory.path().join("control.json");
        let provider = crate::runs::trial::LocalProvider::docker_task_source();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        tokio::task::LocalSet::new().block_on(&runtime, async {
            let short = command(
                &sandbox,
                Some(60.0),
                std::slice::from_ref(&task),
                &cached,
                &provider,
            )
            .await
            .unwrap();
            eprintln!("short={}", serde_json::to_string(&short).unwrap());
            assert!(short.complete, "harness failure is not stale-reuse proof");
            assert!(matches!(
                short.tasks[0].solve,
                Some(ToolTermination::TimedOut { .. })
            ));
            assert!(matches!(
                short.tasks[0].verdict,
                EligibilityVerdict::Excluded {
                    reason: ExclusionReason::OracleFailed,
                    reward: Some(0.0)
                }
            ));
            let reused = command(
                &sandbox,
                Some(60.0),
                std::slice::from_ref(&task),
                &cached,
                &provider,
            )
            .await
            .unwrap();
            assert_eq!(short.key, reused.key);
            assert_eq!(short.tasks, reused.tasks);
            let cached_bytes = std::fs::read(&cached).unwrap();
            let error = command(
                &sandbox,
                Some(240.0),
                std::slice::from_ref(&task),
                &cached,
                &provider,
            )
            .await
            .unwrap_err();
            assert!(matches!(
                error.downcast_ref::<EligibilityError>(),
                Some(EligibilityError::KeyMismatch { .. })
            ));
            assert_eq!(std::fs::read(&cached).unwrap(), cached_bytes);
            eprintln!("changed_budget_refused={error}");
            let fresh = command(&sandbox, Some(240.0), &[task], &control, &provider)
                .await
                .unwrap();
            eprintln!(
                "same_budget_reused={}",
                serde_json::to_string(&reused).unwrap()
            );
            eprintln!("fresh={}", serde_json::to_string(&fresh).unwrap());
            assert_ne!(short.key, fresh.key);
            assert_eq!(short.tasks[0].image_id, fresh.tasks[0].image_id);
            assert!(fresh.complete);
            assert_eq!(fresh.counts.eligible, 1);
        });
    }

    #[test]
    fn the_oracle_judges_fixture_tasks_and_splits_exclusions_by_the_known_issues() {
        let mut tasks = [
            task("gold", Some("write answer.txt 42\n")),
            task("astropy__astropy-8872", Some("write answer.txt 0\n")),
            task("mystery", Some("write answer.txt 7\n")),
            task("unsolved", None),
        ];
        let state = FakeContainerState::new(FakeScript::default());
        for (ordinal, task) in tasks.iter_mut().enumerate() {
            task.manifest.ordinal = ordinal as u32;
            task.manifest.lock_sha256 = KNOWN_ISSUES_LOCK_SHA256.to_owned();
        }
        let inputs: Vec<_> = tasks.iter().map(input).collect();
        let mut checkpoints = Vec::new();
        let document = with_services(&state, async |svc| {
            let known_issues_key = key(&inputs, None);
            run_eligibility(
                &inputs,
                known_issues_key,
                "swebench-verified",
                None,
                svc,
                &EligibilityCancellation::new(None),
                |document| {
                    checkpoints.push((
                        document.tasks.len(),
                        document.pending.len(),
                        document.complete,
                    ));
                    Ok(())
                },
            )
            .await
            .expect("eligibility")
        });
        let verdicts: Vec<_> = document
            .tasks
            .iter()
            .map(|row| (row.task.as_str(), row.verdict.clone()))
            .collect();
        assert_eq!(
            verdicts,
            [
                ("gold", EligibilityVerdict::Eligible { reward: 1.0 }),
                (
                    "astropy__astropy-8872",
                    EligibilityVerdict::Excluded {
                        reason: ExclusionReason::OracleFailed,
                        reward: Some(0.0)
                    }
                ),
                (
                    "mystery",
                    EligibilityVerdict::Excluded {
                        reason: ExclusionReason::OracleFailed,
                        reward: Some(0.0)
                    }
                ),
                (
                    "unsolved",
                    EligibilityVerdict::Excluded {
                        reason: ExclusionReason::NoSolution,
                        reward: None
                    }
                ),
            ]
        );
        assert_eq!(
            document.tasks[0].solve,
            Some(ToolTermination::Exited { code: 0 })
        );
        assert_eq!(document.counts.eligible, 1);
        assert_eq!(document.counts.excluded_known, ["astropy__astropy-8872"]);
        assert_eq!(
            document.counts.excluded_unexplained,
            ["mystery", "unsolved"]
        );
        assert!(document.complete && document.known_issues.applies);
        // Every checkpoint names the members it has not judged, and only the
        // last one (nothing pending) reads as complete.
        assert_eq!(
            checkpoints,
            [(1, 3, false), (2, 2, false), (3, 1, false), (4, 0, true)],
            "a checkpoint after every judged task"
        );
        assert!(document.pending.is_empty());
        // The solution never entered the frozen patch beyond its own change.
        let log = state.log();
        assert!(log.iter().any(|line| line == "verify:gold"), "{log:?}");
    }

    #[test]
    fn a_dataset_name_alone_does_not_authorize_known_issue_annotations() {
        let tasks = [task("astropy__astropy-8872", Some("write answer.txt 0\n"))];
        let state = FakeContainerState::new(FakeScript::default());
        let inputs: Vec<_> = tasks.iter().map(input).collect();
        let document = with_services(&state, async |svc| {
            run_eligibility(
                &inputs,
                key(&inputs, None),
                "swebench-verified",
                None,
                svc,
                &EligibilityCancellation::new(None),
                |_| Ok(()),
            )
            .await
            .unwrap()
        });
        assert!(document.complete);
        assert!(!document.known_issues.applies);
        assert_eq!(document.tasks[0].known_issue, None);
        assert!(document.counts.excluded_known.is_empty());
        assert_eq!(
            document.counts.excluded_unexplained,
            ["astropy__astropy-8872"]
        );
    }

    #[test]
    fn same_name_members_keep_execution_rows_pending_and_reuse_distinct() {
        let mut tasks = [
            task("astropy__astropy-8872", None),
            task("other", None),
            task("astropy__astropy-8872", None),
        ];
        for (task, ordinal) in tasks.iter_mut().zip([42, 3, 7]) {
            task.manifest.ordinal = ordinal;
            task.manifest.lock_sha256 = KNOWN_ISSUES_LOCK_SHA256.to_owned();
        }
        let mut inputs: Vec<_> = tasks.iter().map(input).collect();
        inputs[2].is_uv_unproven = true;
        let known_issues_key = key(&inputs, None);
        let state = FakeContainerState::new(FakeScript::default());
        let mut checkpoints = Vec::new();
        let first = with_services(&state, async |svc| {
            run_eligibility(
                &inputs,
                known_issues_key.clone(),
                "swebench-verified",
                None,
                svc,
                &EligibilityCancellation::new(None),
                |document| {
                    checkpoints.push(document.clone());
                    Ok(())
                },
            )
            .await
            .unwrap()
        });
        let ids = [
            "astropy__astropy-8872.00000042",
            "other.00000003",
            "astropy__astropy-8872.00000007",
        ];
        assert_eq!(
            first
                .tasks
                .iter()
                .map(|row| row.task.as_str())
                .collect::<Vec<_>>(),
            ids
        );
        assert_eq!(
            first
                .tasks
                .iter()
                .map(|row| row.ordinal)
                .collect::<Vec<_>>(),
            [42, 3, 7]
        );
        assert_eq!(checkpoints[0].pending, ids[1..]);
        assert_eq!(checkpoints[1].pending, ids[2..]);
        assert!(first.complete && !first.known_issues.applies);
        assert!(first.tasks.iter().all(|row| row.known_issue.is_none()));
        assert_eq!(first.uv_unproven, [ids[2]]);
        assert_eq!(tasks[0].manifest.name, "astropy__astropy-8872");
        assert_eq!(tasks[2].manifest.name, "astropy__astropy-8872");

        // Reusable rows are keyed by execution identity and original ordinal,
        // not their cache position or their shared authored name.
        let mut cached = first.clone();
        cached.tasks[2].verdict = EligibilityVerdict::Eligible { reward: 1.0 };
        cached.tasks.remove(0);
        cached.tasks.reverse();
        let mut resumed_checkpoints = Vec::new();
        let resumed = with_services(&state, async |svc| {
            run_eligibility(
                &inputs,
                known_issues_key,
                "swebench-verified",
                Some(&cached),
                svc,
                &EligibilityCancellation::new(None),
                |document| {
                    resumed_checkpoints.push(document.clone());
                    Ok(())
                },
            )
            .await
            .unwrap()
        });
        assert_eq!(resumed.tasks[0], first.tasks[0]);
        assert_eq!(resumed.tasks[1], first.tasks[1]);
        assert_eq!(resumed.tasks[2].task, ids[2]);
        assert_eq!(
            resumed.tasks[2].verdict,
            EligibilityVerdict::Eligible { reward: 1.0 }
        );
        assert_eq!(resumed.counts.eligible, 1);
        assert_eq!(resumed.counts.excluded, 2);
        assert_eq!(resumed_checkpoints.len(), 1);
        assert!(resumed_checkpoints[0].pending.is_empty());
    }

    /// A same-key rerun reuses every non-infrastructure verdict: nothing runs.
    #[test]
    fn a_same_key_rerun_reuses_verdicts() {
        let tasks = [task("gold", Some("write answer.txt 42\n"))];
        let state = FakeContainerState::new(FakeScript::default());
        let inputs: Vec<_> = tasks.iter().map(input).collect();
        let first = with_services(&state, async |svc| {
            run_eligibility(
                &inputs,
                key(&inputs, None),
                "other",
                None,
                svc,
                &EligibilityCancellation::new(None),
                |_| Ok(()),
            )
            .await
            .unwrap()
        });
        assert!(!first.known_issues.applies);
        // A label a previous known-issues list wrote is not carried over: the
        // reused row is relabelled from the list pinned now.
        let mut stale = first.clone();
        stale.tasks[0].known_issue = Some(KnownIssueKind::TimeoutDependent);
        let before = state.log().len();
        let second = with_services(&state, async |svc| {
            run_eligibility(
                &inputs,
                key(&inputs, None),
                "other",
                Some(&stale),
                svc,
                &EligibilityCancellation::new(None),
                |_| Ok(()),
            )
            .await
            .unwrap()
        });
        assert_eq!(second.tasks, first.tasks);
        assert_eq!(second.tasks[0].known_issue, None);
        assert_eq!(state.log().len(), before, "no oracle reran");
    }
}
