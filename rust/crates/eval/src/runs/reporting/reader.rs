// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Protected-side run-directory reader for `eval report` and `eval
//! compare`. It reads `plan.json` (seed, suite or strict direct-terminal
//! shape), `results.jsonl` and the journal's `Closed` record when the
//! suite scheduler wrote them, `eligibility.json` when image eligibility ran
//! (the eligibility writer), and the trials' `trial.json` files, and it reduces
//! everything to the reader data [`super`] bridges into `crate::model::report`.
//!
//! Boundary: this module is the only report code that touches Protected content
//! (the report hash key, raw private task ids, endpoint profile blocks). What
//! crosses into `aiperf-eval-model::report` carries display ids only. Nothing here
//! echoes a stage-failure diagnostic, a URL, a model name, or a credential
//! name into an output structure.
//!
//! The `results.jsonl` / journal DTOs are narrow reader projections of the
//! suite scheduler's wire contracts, not a second owner of
//! them; the derive path's verification mapping mirrors the suite's
//! execution classification semantics on the single-worker seed artifacts.

#[cfg(all(test, unix))]
#[path = "reader/eligibility_program_tests.rs"]
mod eligibility_program_tests;
#[cfg(all(test, unix))]
#[path = "reader/prepared_program_tests.rs"]
mod prepared_program_tests;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use crate::execution::contracts::terminal_result::TerminalCommandDisposition;
use crate::model::report::classification::{
    AdmissionFailure, ExclusionReason, NotRunReason, TrialClassification, VerificationOutcome,
    VerifierFailure, classify_trial,
};
use crate::model::report::vocabulary::{Authority, FiniteScore};
use crate::model::wire::policy::{VerifierEgress, VerifyMode};
use crate::runs::run_plan::classification::SCHEDULED_PLAN_KIND;
use aiperf_core::model::agent::limits::AgentCounters;
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::stop::ChildFault;
use aiperf_core::model::agent::trajectory::AgentOutcome;
use serde::Deserialize;
use serde_json::Value;

use super::ReportError;

mod direct_program;
pub mod step_capture;
mod terminal;

/// The largest `plan.json` / `eligibility.json` the reader accepts.
const MAX_JSON_ARTIFACT_BYTES: u64 = 16 << 20;
/// The largest single `results.jsonl` / journal line.
const MAX_JSONL_LINE_BYTES: usize = 1 << 20;
/// The largest `results.jsonl` / journal file (bound on hostile input).
const MAX_JSONL_FILE_BYTES: u64 = 1 << 30;
/// The largest `trial.json`.
const MAX_TRIAL_JSON_BYTES: u64 = 1 << 20;

/// Reads bounded no-follow bytes without normalizing JSON object fields.
fn read_artifact_bytes(path: &Path, max_bytes: u64) -> Result<Vec<u8>, ReportError> {
    use aiperf_core::fsio::artifact_file::BoundedReadError;
    use aiperf_core::fsio::artifact_file::read_no_follow_bounded;
    read_no_follow_bounded(path, max_bytes).map_err(|error| match error {
        BoundedReadError::Open(source) => ReportError::io("opening", path, source),
        BoundedReadError::Metadata(source) | BoundedReadError::Read(source) => {
            ReportError::io("reading", path, source)
        }
        BoundedReadError::TooLarge { .. } => ReportError::Corrupt {
            path: path.display().to_string(),
            reason: format!("exceeds the {max_bytes}-byte bound"),
        },
        BoundedReadError::SizeChanged => ReportError::Corrupt {
            path: path.display().to_string(),
            reason: "changed size while being read".to_owned(),
        },
    })
}

/// Reads one small JSON artifact (bounded, no-follow, strict).
fn read_json_artifact(path: &Path, max_bytes: u64) -> Result<Value, ReportError> {
    let bytes = read_artifact_bytes(path, max_bytes)?;
    serde_json::from_slice(&bytes).map_err(|source| ReportError::Corrupt {
        path: path.display().to_string(),
        reason: format!("invalid JSON: {source}"),
    })
}

/// Opens one regular report artifact through the shared no-follow reader kernel.
fn open_report_file(path: &Path) -> Result<std::fs::File, ReportError> {
    aiperf_core::fsio::artifact_file::open_no_follow(path)
        .map_err(|source| ReportError::io("opening", path, source))
}

/// Iterates a JSONL artifact's lines with bounds.
fn read_jsonl_lines(path: &Path) -> Result<Vec<Value>, ReportError> {
    let file = open_report_file(path)?;
    let mut limited = std::io::Read::take(file, MAX_JSONL_FILE_BYTES + 1);
    let mut bytes = Vec::new();
    std::io::Read::read_to_end(&mut limited, &mut bytes)
        .map_err(|source| ReportError::io("reading", path, source))?;
    if bytes.len() as u64 > MAX_JSONL_FILE_BYTES {
        return Err(ReportError::Corrupt {
            path: path.display().to_string(),
            reason: format!("exceeds the {MAX_JSONL_FILE_BYTES}-byte bound"),
        });
    }
    let mut rows = Vec::new();
    for (index, line) in bytes.split(|byte| *byte == b'\n').enumerate() {
        if line.iter().all(|byte| byte.is_ascii_whitespace()) {
            continue;
        }
        if line.len() > MAX_JSONL_LINE_BYTES {
            return Err(ReportError::Corrupt {
                path: path.display().to_string(),
                reason: format!("line {} exceeds the line bound", index + 1),
            });
        }
        rows.push(
            serde_json::from_slice(line).map_err(|source| ReportError::Corrupt {
                path: path.display().to_string(),
                reason: format!("invalid JSON at line {}: {source}", index + 1),
            })?,
        );
    }
    Ok(rows)
}

/// One run directory's parsed plan view.
#[derive(Clone, Debug)]
pub struct PlanView {
    /// The original plan selects suite ownership, independent of results availability.
    pub is_suite: bool,
    /// Harbor reporting projection of an archival plan without acquisition fields.
    /// This is a shape capability, not proof of lock identity or sealed execution.
    pub has_archival_dataset_projection: bool,
    /// The 32-byte report hash key from `plan.json`.
    pub hash_key: [u8; 32],
    /// The configured repetitions per task (pass@k's k).
    pub configured_repetitions: u32,
    /// The run's execution task ids, sorted.
    pub task_ids: Vec<String>,
    /// Original authored member names by execution id; absent on seed plans.
    pub task_names: BTreeMap<String, String>,
    /// The endpoint profile ids, sorted.
    pub profile_ids: Vec<String>,
    /// The comparability document: named canonical field values two runs
    /// must share (compared field-wise so a mismatch names the differing
    /// field).
    pub comparability: BTreeMap<String, String>,
    /// The suite plan's recorded comparability key (the domain-tagged hash
    /// the writer minted; `None` for the seed plan shape, which never
    /// carried one). The gate enforces equality when both sides carry it:
    /// the key is versioned by meaning, so a key minted before a semantic
    /// change never equals one minted
    /// after, even when every preimage field this reader diffs matches.
    pub comparability_key: Option<String>,
    /// The dataset-level visibility default (`false` = private; the
    /// fail-closed default when the plan carries no marking).
    pub visibility_public: bool,
    /// Per-task public overrides.
    pub public_tasks: BTreeSet<String>,
    /// Per-task private overrides.
    pub private_tasks: BTreeSet<String>,
    /// The suite plan's per-task Harbor-compatible task SHA-256 by task id
    /// (the Harbor export's `task_checksum`; empty on the seed plan shape,
    /// which records no member digests).
    pub task_checksums: BTreeMap<String, String>,
    /// Typed eligibility binding only when all posture fields are recorded.
    eligibility_key: Option<crate::runs::trial::eligibility::EligibilityKey>,
    /// Recorded environment disclosure. Advisory requests stay excluded from
    /// comparability; explicitly recorded verifier platform state has its own guard.
    pub environment: Option<BTreeMap<String, crate::runs::scheduler::plan::EnvironmentDisclosure>>,
    /// The seed plan's validated emulation disclosure (`None` for native
    /// images and for suite plans, whose disclosure carries it per task).
    pub seed_emulation: Option<String>,
    /// Validated Separate verifier disclosure; absent on seed plans that omit it.
    pub seed_verifier_emulation: Option<String>,
    /// Independent preparation method, never inferred from platform/emulation facts.
    pub seed_compose_cache_observation:
        Option<crate::execution::contracts::execution::ComposeCacheObservation>,
    /// Explicit `unrecorded` label in either seed role; false is not native proof.
    pub seed_platform_unrecorded: bool,
    /// Recorded direct-task runtime; absence is unknown, never reconstructed.
    pub seed_runtime: Option<crate::model::wire::task::runtime::RuntimeDisclosure>,
    /// Actual selected terminal runtime, never coerced into the seed container-only DTO.
    pub terminal_runtime: Option<crate::execution::contracts::terminal_identity::TerminalRuntimeV1>,
    /// Validated terminal policy for honest selected-network and capture disclosure.
    pub terminal_policy:
        Option<crate::execution::contracts::terminal_identity::policy::TerminalPolicyV1>,
}

impl PlanView {
    /// An empty plan view for driver-level unit tests.
    #[cfg(test)]
    pub(crate) fn empty_for_test() -> Self {
        Self {
            is_suite: false,
            has_archival_dataset_projection: false,
            hash_key: [0x42; 32],
            configured_repetitions: 1,
            task_ids: Vec::new(),
            task_names: BTreeMap::new(),
            profile_ids: Vec::new(),
            comparability: BTreeMap::new(),
            comparability_key: None,
            visibility_public: false,
            public_tasks: BTreeSet::new(),
            private_tasks: BTreeSet::new(),
            task_checksums: BTreeMap::new(),
            eligibility_key: None,
            environment: None,
            seed_emulation: None,
            seed_verifier_emulation: None,
            seed_compose_cache_observation: None,
            seed_platform_unrecorded: false,
            seed_runtime: None,
            terminal_runtime: None,
            terminal_policy: None,
        }
    }

    /// Whether one task's id may be printed.
    pub fn is_public(&self, task_id: &str) -> bool {
        if self.private_tasks.contains(task_id) {
            return false;
        }
        self.visibility_public || self.public_tasks.contains(task_id)
    }

    /// One task's display id: the raw id when public, else its keyed hash.
    #[must_use]
    pub fn display_id(&self, task_id: &str) -> String {
        if self.is_public(task_id) {
            if self.terminal_runtime.is_some() {
                self.task_names
                    .get(task_id)
                    .cloned()
                    .unwrap_or_else(|| task_id.to_owned())
            } else {
                task_id.to_owned()
            }
        } else {
            super::id_hash::keyed_task_hash(&self.hash_key, task_id)
        }
    }

    /// One task's repository-cluster label: the derived repository when
    /// public, else the keyed repository hash.
    #[must_use]
    pub fn display_repo(&self, task_id: &str) -> String {
        let repo = derive_repo(
            self.task_names
                .get(task_id)
                .map(String::as_str)
                .unwrap_or(task_id),
        );
        if self.is_public(task_id) {
            repo.to_owned()
        } else {
            super::id_hash::keyed_repo_hash(&self.hash_key, repo)
        }
    }
}

/// The repository breakdown label for a task id: SWE-bench instance ids are
/// `owner__repo-<number>`; anything else is `unknown`.
fn derive_repo(task_id: &str) -> &str {
    if let Some((head, tail)) = task_id.rsplit_once('-')
        && !tail.is_empty()
        && tail.bytes().all(|byte| byte.is_ascii_digit())
        && head.contains("__")
    {
        return head;
    }
    "unknown"
}

/// The seed `plan.json` shape (the single-worker writer), with
/// `aiperf` present only once the writer records it.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SeedPlanWire {
    /// Supported eval authoring version; each version keeps its own budget meaning.
    schema: String,
    /// The dataset block.
    dataset: Value,
    /// The endpoint profiles.
    endpoint_profiles: BTreeMap<String, Value>,
    /// The agent block.
    agent: Value,
    /// The run block.
    run: Value,
    /// The hex report hash key.
    report_hash_key: String,
    /// The AIPerf version.
    #[serde(default)]
    aiperf: Option<String>,
    /// Optional capture configuration, not part of score comparability.
    #[serde(default)]
    #[allow(dead_code)]
    capture: Option<crate::capture::run_config::CaptureConfig>,
    /// Recorded token provenance; an omitted field remains unrecorded.
    #[serde(default)]
    #[allow(dead_code)]
    token_source: Option<String>,
    /// Effective runtime/budget identity, required for new-schema task runs.
    #[serde(default)]
    runtime: Option<crate::model::wire::task::runtime::RuntimeDisclosure>,
}

/// The scheduled `plan.json` shape (the eval-run scheduler's writer): a narrow
/// reader projection of the wire contract.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct EvalRunPlanWire {
    /// Supported eval authoring version; each version keeps its own budget meaning.
    schema: String,
    /// Always `SCHEDULED_PLAN_KIND`.
    kind: String,
    /// The validated run configuration (read selectively).
    config: Value,
    /// The executable lock's digest.
    lock_sha256: String,
    /// The selection's digest.
    selection_sha256: String,
    /// The planned tasks.
    tasks: Vec<crate::runs::scheduler::plan::PlannedTask>,
    /// The resolved preset's definition digest.
    agent_definition_digest: String,
    /// The image ledger digest over the members' ledger entries (`None`
    /// when the images are built per trial or the plan records none). The comparability gate diffs it field-wise.
    #[serde(default)]
    image_ledger_sha256: Option<String>,
    /// Recorded verifier semantics; absence means the `/1` verifier path.
    #[serde(default)]
    verifier_version: Option<String>,
    /// Absence stays unrecorded; never inferred from eligibility's own key.
    #[serde(default)]
    eligibility_task_timing: Option<Vec<crate::model::wire::budget::ReferenceTaskTiming>>,
    /// Original program timing is bound by the plan, not borrowed from a verdict.
    #[serde(default)]
    eligibility_program_timing: Option<crate::model::wire::budget::ReferenceProgramTimingBinding>,
    /// The AIPerf version.
    aiperf: String,
    /// The scheduler's recorded comparability key: the gate enforces its
    /// equality when both plans carry one (it is versioned by meaning, so
    /// it catches semantic changes no preimage field sees), and the
    /// field-wise preimage diff still names differing fields.
    comparability_key: String,
    /// Recorded-only metric provenance, excluded from score comparability.
    #[serde(default)]
    #[allow(dead_code)]
    token_source: Option<String>,
    /// Recorded-only timing consistency facet, not a score key or authentication.
    #[serde(default)]
    #[allow(dead_code)]
    timing_comparability_key: Option<String>,
    /// The hex report hash key.
    report_hash_key: String,
    /// Absence stays unrecorded, never inferred from config.
    #[serde(default)]
    environment: Option<BTreeMap<String, crate::runs::scheduler::plan::EnvironmentDisclosure>>,
}

/// The report's reading of one task's eligibility verdict.
#[derive(Debug)]
struct EligibilityReading {
    /// Whether the gold-patch oracle proved the task (false: excluded, or
    /// eligibility unknown after an infrastructure failure — the task never
    /// counts into the eligible denominator unproven).
    eligible: bool,
    /// The ineligibility reason token.
    reason: Option<String>,
}

/// The `results.jsonl` row (a narrow reader projection of the suite
/// scheduler's `aiperf.eval.result/1` rows).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ResultRowWire {
    /// Always `aiperf.eval.result/1`.
    schema: String,
    /// The endpoint profile id.
    endpoint_profile_id: String,
    /// The raw task id.
    task_id: String,
    /// The zero-based repetition index.
    repetition_index: u32,
    /// The trial's status (`finished` or `not_finished`).
    status: String,
    /// The trial's final classification (`None` when it never ran).
    classification: Option<TrialClassification>,
    /// The verified reward, when scored.
    reward: Option<f64>,
    /// The agent stop, when the agent ran.
    stop: Option<AgentStopReason>,
    /// The task's plan-bound disclosure, optional on results that omit it.
    #[serde(default)]
    environment: Option<crate::runs::scheduler::plan::EnvironmentDisclosure>,
}

/// One trial.json read back, normalized across the two shapes that exist:
/// the single-worker seed document (top-level task id, repetition, stop, counters
/// and the Harbor `verification` extra) and the suite's
/// `aiperf.eval.trial/1` [`crate::runs::scheduler::trial_worker::TrialDocument`]
/// (whose verification lives in `verify-<n>/verification.json`, not here).
#[derive(Clone, Debug)]
struct TrialJsonWire {
    /// The raw task id.
    task_id: String,
    /// The zero-based repetition index.
    repetition_index: u32,
    /// The execution ordinal the document itself declares, when it carries one.
    /// The reader compares it against the directory the document sits in, so a
    /// document that contradicts its own path is refused rather than silently
    /// associated with that directory's trial.
    trial_index: Option<u32>,
    /// The agent stop, when the agent ran.
    stop: Option<AgentStopReason>,
    /// The delegated subtree's first infrastructure death, when
    /// the agent ran with delegation and a descendant faulted. The seed
    /// shape predates the fault field and is deliberately unchanged: the
    /// flat `eval run` route admits `agent.delegation` only with
    /// `dataset.kind: instruction` (echo), which is unscored, while the
    /// scored flat Harbor route refuses delegation; a delegating scored
    /// flat-route preset must extend the seed writer first.
    child_fault: Option<ChildFault>,
    /// The folded counters, when the agent ran.
    counters: Option<AgentCounters>,
    /// Opaque terminal reporting facts; never live execution or score authority.
    external_terminal: Option<crate::model::wire::external_agent::ExternalTerminalRecord>,
    /// Reserved-field presence is retained even when its decoded value is null.
    has_terminal_field: bool,
    /// The verification terminal (seed shape only).
    verification: Option<VerifyRecordWire>,
    /// The route's recorded command disposition, when the document carries
    /// one. The direct-terminal route's closure is its only durable lifecycle
    /// record (it has no journal), and the seed route records one too: an
    /// `interrupted` disposition is the operator-cancellation fact the
    /// verification terminal alone cannot express, because an interrupted
    /// trial records `verification: not_run` exactly like a finished but
    /// unverifiable one. Markerless seed records may instead prove completion
    /// through a settled verification terminal; ambiguous absence stays unknown.
    completion_disposition: Option<TerminalCommandDisposition>,
    /// The external seed route's recorded agent termination (`external_agent.
    /// termination`). On an operator cancellation the writer records no agent
    /// stop (the settled outcome is absent). Current writers also record the
    /// interruption in `completion.disposition`; for a markerless
    /// document this termination is the only field that carries it into the
    /// seed trial's lifecycle.
    external_termination: Option<crate::model::wire::external_agent::ExternalTermination>,
    /// Separate direct program evidence, never a replacement verifier record.
    program_reference: Option<crate::model::wire::step::result::ProgramAggregateReference>,
    /// Authenticated parent selection joined to its original journal terminal.
    program_result: Option<(TrialClassification, Option<f64>)>,
}

/// The seed shape (unknown fields stay: Harbor extras ride along).
#[derive(Debug, Deserialize)]
struct SeedTrialJsonWire {
    /// The raw task id.
    task_id: String,
    /// The zero-based repetition index.
    repetition_index: u32,
    /// The zero-based trial index. The writer always emits it; a document that
    /// omits it predates the field, so it is optional on decode but validated
    /// against the directory whenever present.
    #[serde(default)]
    trial_index: Option<u32>,
    /// The agent stop, when the agent ran.
    #[serde(default)]
    stop: Option<AgentStopReason>,
    /// The folded counters, when the agent ran.
    #[serde(default)]
    counters: Option<AgentCounters>,
    /// Opaque terminal reporting facts; never live execution or score authority.
    #[serde(default)]
    external_terminal: Option<crate::model::wire::external_agent::ExternalTerminalRecord>,
    /// The verification terminal, when the trial lifecycle wrote one.
    #[serde(default)]
    verification: Option<VerifyRecordWire>,
    /// The route's recorded command disposition
    /// (`aiperf.eval.terminal-completion/1`). Both the direct-terminal route
    /// and the seed writers record one: the seed route's `completed` is its
    /// positive completion marker, and its `interrupted` is the operator
    /// interruption a retained `submitted` stop cannot express.
    #[serde(default)]
    completion: Option<TerminalCompletionWire>,
    /// The external seed route's recorded agent block. Only its termination
    /// is read: an operator cancellation records no agent stop, so a
    /// markerless document carries the interruption here rather
    /// than in `completion`.
    #[serde(default)]
    external_agent: Option<ExternalAgentWire>,
}

/// The external seed route's `external_agent` block (a narrow projection).
#[derive(Debug, Deserialize)]
struct ExternalAgentWire {
    /// How the external command ended, when the writer recorded it.
    #[serde(default)]
    termination: Option<crate::model::wire::external_agent::ExternalTermination>,
}

/// The terminal closure's recorded command disposition (`aiperf.eval.terminal-completion/1`).
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TerminalCompletionWire {
    /// The completion record's schema tag; a foreign tag is refused rather
    /// than read as a disposition.
    schema: String,
    /// The recorded disposition; the typed enum's own strict decoder refuses
    /// an unknown label rather than defaulting it.
    disposition: TerminalCommandDisposition,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum NoRewardCauseWire {
    VerifierTimeout,
    RewardAbsent,
    RewardInvalid,
}

/// The derive path's `VerifyRecord` wire mirror (the Harbor writer is
/// Serialize-only; this reads its exact shapes).
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum VerifyRecordWire {
    /// The verifier ran and produced reward metrics.
    Verified {
        /// The finite reward metrics.
        metrics: BTreeMap<String, f64>,
    },
    /// The frozen patch exceeded a recorded cap; scored 0. Read-side
    /// only: writers never produce it (oversized patches verify like any
    /// other, with the anomaly labelled on the patch document).
    PatchTooLarge {
        /// The measured bytes.
        #[allow(dead_code)]
        bytes: u64,
    },
    /// The patch could not be applied; scored 0.
    PatchApplyFailed,
    /// Authored verification settled without a usable reward.
    NoReward {
        #[allow(dead_code)]
        cause: NoRewardCauseWire,
        #[allow(dead_code)]
        exit_status: Option<i32>,
    },
    /// Verification did not run.
    NotRun,
    /// An infrastructure stage failed.
    Failed {
        /// The stage's snake-case name.
        stage: String,
        /// Proven-clean admission cause, never inferred from `reason` text.
        #[serde(default)]
        admission: Option<AdmissionFailure>,
    },
}

/// One repetition's reader data.
#[derive(Clone, Debug)]
pub struct RepData {
    /// The zero-based repetition index (the export's per-repetition
    /// identity; sparse under the derive path when a trial is missing).
    pub repetition: u32,
    /// The final classification.
    pub classification: TrialClassification,
    /// The verified reward, when scored.
    pub reward: Option<f64>,
    /// The agent stop, when the agent ran.
    pub stop: Option<AgentStopReason>,
    /// The folded counters, when recorded.
    pub counters: Option<AgentCounters>,
    /// Opaque terminal reporting facts; never live execution or score authority.
    pub external_terminal: Option<crate::model::wire::external_agent::ExternalTerminalRecord>,
    /// `false` when the suite planned the repetition but never ran it (the
    /// report reads it as `not_run`, inside infrastructure failures but out
    /// of the rate denominators).
    pub recorded: bool,
}

/// One task's reader data (raw ids and labels; display mapping happens at
/// the bridge).
#[derive(Clone, Debug)]
pub struct TaskData {
    /// The raw task id.
    pub raw_id: String,
    /// The eligibility verdict (`None`: no `eligibility.json`).
    pub eligible: Option<bool>,
    /// The ineligibility reason.
    pub ineligible_reason: Option<String>,
    /// The recorded repetitions, ascending.
    pub repetitions: Vec<RepData>,
}

/// One endpoint profile's reader data.
#[derive(Clone, Debug, Default)]
pub struct ProfileData {
    /// The profile's tasks, sorted by raw id.
    pub tasks: Vec<TaskData>,
}

/// One run directory's reader output.
#[derive(Clone, Debug)]
pub struct RunData {
    /// The plan view.
    pub plan: PlanView,
    /// The per-profile data.
    pub profiles: BTreeMap<String, ProfileData>,
    /// The run-level completeness input, an explicit three-state. The suite
    /// journal's newest `Closed.complete`; `Some(false)` when the newest
    /// generation never closed, and also when this is a suite plan and no
    /// journal exists at all (the writer materializes `plan.json` first, so
    /// that run never opened). The direct-terminal route uses its validated
    /// closure disposition. The seed (single-trial) route uses its recorded
    /// `trial.json` lifecycle: `Some(false)` when no trial was recorded, a
    /// trial recorded an operator interruption, or a trial records an
    /// affirmative negative (a failed verification or a non-`completed`
    /// disposition); `Some(true)` for a recorded `completed` disposition, a
    /// completed program's parent evidence, or a markerless settled
    /// verification terminal (cancellation always rewrites that terminal to
    /// `not_run`). A markerless record with `not_run` or no verification
    /// establishes neither outcome and stays `None`, as does the archival plan
    /// shape, whose absent journal is *inapplicable* rather than unknown:
    /// the report bridge projects that to an affirmative close, so an
    /// archival run reads complete. Every `None` aggregates to unknown, never
    /// to complete.
    pub journal_complete: Option<bool>,
    /// Independent data-only capture labels for original journal-selected steps.
    pub step_capture: Vec<step_capture::StepCaptureReading>,
}

/// Canonicalizes one JSON value: object keys sorted recursively, so a
/// comparability field's value is byte-stable regardless of the writer's
/// key order, and negative zero folded onto positive zero, so it is also a
/// function of the value's equality class.
fn canonicalize(value: &Value) -> Value {
    match value {
        Value::Object(map) => map
            .iter()
            .map(|(key, value)| (key.clone(), canonicalize(value)))
            .collect::<BTreeMap<_, _>>()
            .into_iter()
            .collect::<serde_json::Map<String, Value>>()
            .into(),
        Value::Array(items) => items.iter().map(canonicalize).collect(),
        // `Value` equality compares finite floats with `f64::eq`, under which
        // `-0.0 == 0.0`, but the JSON writer renders them "-0.0" and "0.0".
        // Fold negative zero onto positive zero so a comparability field's
        // canonical string depends on the equality class instead of the bit
        // pattern. The `is_f64` guard keeps integral numbers exact: going
        // through `as_f64` would lose precision above 2^53 and collapse
        // distinct integers.
        Value::Number(number) if number.is_f64() && number.as_f64() == Some(0.0) => {
            Value::from(0.0)
        }
        _ => value.clone(),
    }
}

/// One value's canonical string form.
fn canonical_string(value: &Value) -> String {
    serde_json::to_string(&canonicalize(value)).unwrap_or_else(|_| "null".to_owned())
}

/// Parses the hex report hash key.
fn parse_hash_key(hex: &str, path: &Path) -> Result<[u8; 32], ReportError> {
    let bytes = hex::decode(hex).map_err(|_| ReportError::Corrupt {
        path: path.display().to_string(),
        reason: "report_hash_key is not hex".to_owned(),
    })?;
    <[u8; 32]>::try_from(bytes.as_slice()).map_err(|_| ReportError::Corrupt {
        path: path.display().to_string(),
        reason: "report_hash_key is not 32 bytes".to_owned(),
    })
}

/// The dataset block's visibility markings.
fn visibility(dataset: &Value) -> (bool, BTreeSet<String>, BTreeSet<String>) {
    let public = dataset.get("visibility").and_then(Value::as_str) == Some("public");
    let list = |name: &str| {
        dataset
            .get(name)
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default()
    };
    (public, list("public_tasks"), list("private_tasks"))
}

/// The seed dataset block's task ids: the instruction dataset's fixed id,
/// or the bound task's one execution id.
///
/// A Harbor member, a local package and a Git package all record their
/// execution task id in the dataset block's `task` field
/// (`task_plan_dataset`), so every single-trial shape names the trial the
/// report must account for. Returning nothing for a bound package left the
/// report with zero tasks while its `trial.json` carried a settled reward.
fn seed_task_ids(dataset: &Value) -> Vec<String> {
    match dataset.get("kind").and_then(Value::as_str) {
        Some("instruction") => vec![crate::runs::run_plan::INSTRUCTION_TASK_ID.to_owned()],
        Some("harbor") | Some("local") | Some("git") => dataset
            .get("task")
            .and_then(Value::as_str)
            .map(|name| vec![name.to_owned()])
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}

/// Reads `plan.json` through its recognized seed, scheduled or direct-terminal shape.
pub(crate) fn read_plan(run_dir: &Path) -> Result<PlanView, ReportError> {
    let path = run_dir.join("plan.json");
    let bytes = read_artifact_bytes(&path, MAX_JSON_ARTIFACT_BYTES)?;
    if let Some(plan) = terminal::try_read(&path, &bytes)? {
        return Ok(plan);
    }
    let value: Value = serde_json::from_slice(&bytes).map_err(|source| ReportError::Corrupt {
        path: path.display().to_string(),
        reason: format!("invalid JSON: {source}"),
    })?;
    if value.get("kind").and_then(Value::as_str) == Some(SCHEDULED_PLAN_KIND) {
        return read_scheduled_plan(&path, &bytes, value);
    }
    let plan: SeedPlanWire =
        serde_json::from_value(value).map_err(|source| ReportError::Corrupt {
            path: path.display().to_string(),
            reason: format!("invalid seed plan: {source}"),
        })?;
    if !matches!(
        plan.schema.as_str(),
        crate::capture::run_config::EVAL_SCHEMA_ID | crate::capture::run_config::EVAL_SCHEMA_V2_ID
    ) {
        return Err(ReportError::Corrupt {
            path: path.display().to_string(),
            reason: format!("unexpected schema {:?}", plan.schema),
        });
    }
    let hash_key = parse_hash_key(&plan.report_hash_key, &path)?;
    let (public, public_tasks, private_tasks) = visibility(&plan.dataset);
    let instruction = plan.dataset.get("kind").and_then(Value::as_str) == Some("instruction");
    let mut comparability = BTreeMap::new();
    if plan.schema == crate::capture::run_config::EVAL_SCHEMA_V2_ID {
        if (!instruction && plan.runtime.is_none())
            || (instruction && plan.runtime.is_some())
            || plan
                .runtime
                .as_ref()
                .is_some_and(|runtime| !runtime.is_valid())
        {
            return Err(ReportError::Corrupt {
                path: path.display().to_string(),
                reason: "new-schema task plan requires valid resolved runtime/budget identity"
                    .to_owned(),
            });
        }
        comparability.insert("schema".to_owned(), plan.schema.clone());
        if let Some(runtime) = &plan.runtime {
            let value = serde_json::to_value(runtime).map_err(|_| ReportError::Corrupt {
                path: path.display().to_string(),
                reason: "invalid runtime identity".to_owned(),
            })?;
            comparability.insert("runtime".to_owned(), canonical_string(&value));
        }
    } else if plan.runtime.is_some() {
        return Err(ReportError::Corrupt {
            path: path.display().to_string(),
            reason: "this plan schema does not carry runtime identity".to_owned(),
        });
    }
    // The comparability preimage: the dataset block minus
    // the lock path and the visibility markings, plus the agent block's
    // preset, limits and sampling, plus the writer's version when recorded.
    let mut dataset = plan.dataset.clone();
    if let Some(object) = dataset.as_object_mut() {
        for removed in ["lock", "visibility", "public_tasks", "private_tasks"] {
            object.remove(removed);
        }
    }
    comparability.insert("dataset".to_owned(), canonical_string(&dataset));
    comparability.insert("preset".to_owned(), canonical_string(&plan.agent["preset"]));
    comparability.insert("limits".to_owned(), canonical_string(&plan.agent["limits"]));
    comparability.insert(
        "sampling".to_owned(),
        canonical_string(&plan.agent["sampling"]),
    );
    if let Some(aiperf) = &plan.aiperf {
        comparability.insert("aiperf".to_owned(), aiperf.clone());
    }
    let configured_repetitions = plan
        .run
        .get("repetitions")
        .and_then(Value::as_u64)
        .and_then(|repetitions| u32::try_from(repetitions).ok())
        .unwrap_or(1)
        .max(1);
    let mut task_ids = seed_task_ids(&plan.dataset);
    task_ids.sort();
    // The instruction dataset's fixed id is a constant, public by
    // construction.
    let public_tasks = if instruction {
        task_ids.iter().cloned().collect()
    } else {
        public_tasks
    };
    // An emulated prepared image records its label beside the sandbox
    // labels; an unknown label is corrupt, never trusted.
    let seed_emulation = plan
        .dataset
        .get("sandbox")
        .and_then(|sandbox| sandbox.get("emulation"))
        .map(crate::runs::scheduler::plan::emulation_disclosure)
        .transpose()
        .map_err(|reason| ReportError::Corrupt {
            path: path.display().to_string(),
            reason,
        })?;
    let seed_verifier_emulation = plan
        .dataset
        .get("sandbox")
        .and_then(|sandbox| sandbox.get("verifier_emulation"))
        .map(crate::runs::scheduler::plan::emulation_disclosure)
        .transpose()
        .map_err(|reason| ReportError::Corrupt {
            path: path.display().to_string(),
            reason,
        })?;
    let seed_compose_cache_observation = plan
        .dataset
        .get("sandbox")
        .and_then(|sandbox| sandbox.get("verifier_compose_cache_observation"))
        .map(|value| serde_json::from_value(value.clone()))
        .transpose()
        .map_err(|_| ReportError::Corrupt {
            path: path.display().to_string(),
            reason: "invalid verifier Compose cache observation".into(),
        })?;
    let seed_platform_unrecorded = ["emulation", "verifier_emulation"].into_iter().any(|role| {
        plan.dataset
            .get("sandbox")
            .and_then(|sandbox| sandbox.get(role))
            .and_then(Value::as_str)
            == Some("unrecorded")
    });
    Ok(PlanView {
        is_suite: false,
        hash_key,
        configured_repetitions,
        task_ids,
        task_names: BTreeMap::new(),
        profile_ids: plan.endpoint_profiles.keys().cloned().collect(),
        comparability,
        comparability_key: None,
        visibility_public: public,
        public_tasks,
        private_tasks,
        task_checksums: BTreeMap::new(),
        eligibility_key: None,
        environment: None,
        seed_emulation,
        seed_verifier_emulation,
        seed_compose_cache_observation,
        seed_platform_unrecorded,
        seed_runtime: plan.runtime,
        has_archival_dataset_projection: false,
        terminal_runtime: None,
        terminal_policy: None,
    })
}

/// Reads the scheduled run `plan.json` shape.
fn read_scheduled_plan(path: &Path, bytes: &[u8], value: Value) -> Result<PlanView, ReportError> {
    if value
        .get("verifier_version")
        .is_some_and(|version| !version.is_string())
    {
        return Err(ReportError::Corrupt {
            path: path.display().to_string(),
            reason: "invalid recorded verifier version".to_owned(),
        });
    }
    drop(value);
    let plan: EvalRunPlanWire =
        serde_json::from_slice(bytes).map_err(|_| ReportError::Corrupt {
            path: path.display().to_string(),
            reason: "invalid eval run plan".to_owned(),
        })?;
    if plan.kind != SCHEDULED_PLAN_KIND
        || plan.comparability_key.len() != 64
        || !plan
            .comparability_key
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit())
    {
        return Err(ReportError::Corrupt {
            path: path.display().to_string(),
            reason: "the scheduled plan's kind or comparability key is malformed".to_owned(),
        });
    }
    if !matches!(
        plan.schema.as_str(),
        crate::capture::run_config::EVAL_SCHEMA_ID | crate::capture::run_config::EVAL_SCHEMA_V2_ID
    ) {
        return Err(ReportError::Corrupt {
            path: path.display().to_string(),
            reason: format!("unexpected schema {:?}", plan.schema),
        });
    }
    // Original registry ordinals distinguish same-name members. Repeating an
    // ordinal would alias execution identities; diagnostics omit private names.
    {
        let mut seen = BTreeSet::new();
        for task in &plan.tasks {
            if !seen.insert(task.ordinal) {
                return Err(ReportError::Corrupt {
                    path: path.display().to_string(),
                    reason: "a plan task ordinal appears twice".to_owned(),
                });
            }
        }
    }
    if let Some(timing) = &plan.eligibility_task_timing {
        crate::model::wire::budget::validate_reference_task_timing(
            timing,
            plan.tasks
                .iter()
                .map(|task| (task.ordinal, task.name.as_str())),
        )
        .map_err(|error| ReportError::Corrupt {
            path: path.display().to_string(),
            reason: error.to_string(),
        })?;
    }
    if let Some(timing) = &plan.eligibility_program_timing {
        if plan.eligibility_task_timing.is_none() {
            return Err(ReportError::Corrupt {
                path: path.display().to_string(),
                reason: "program reference timing requires recorded original root timing"
                    .to_owned(),
            });
        }
        timing
            .validate(plan.tasks.len())
            .map_err(|error| ReportError::Corrupt {
                path: path.display().to_string(),
                reason: error.to_string(),
            })?;
    }
    let verifier_version = plan
        .verifier_version
        .as_deref()
        .unwrap_or("aiperf.eval.verify/1");
    if !matches!(
        verifier_version,
        "aiperf.eval.verify/0" | "aiperf.eval.verify/1"
    ) {
        return Err(ReportError::Corrupt {
            path: path.display().to_string(),
            reason: "unsupported recorded verifier version".to_owned(),
        });
    }
    let hash_key = parse_hash_key(&plan.report_hash_key, path)?;
    let config = &plan.config;
    let has_archival_dataset_projection = plan.schema == crate::capture::run_config::EVAL_SCHEMA_ID
        && verifier_version == "aiperf.eval.verify/1"
        && config["schema"] == crate::capture::run_config::EVAL_SCHEMA_ID
        && config["dataset"]["kind"] == "harbor"
        && config["dataset"].as_object().is_some_and(|dataset| {
            ["max_source_bytes", "max_source_entries", "tasks"]
                .iter()
                .all(|field| !dataset.contains_key(*field))
        });
    // Comparability placeholders are not eligibility authority.
    // Preserve the ledger Option and require explicit, recognized posture.
    let eligibility_key = (|| {
        // The plan records the posture under its configuration spelling; the
        // key binds the typed mode, which serializes under its fidelity label.
        // The spelling is a string: serde's externally tagged object form
        // (`{"fresh": null}`) is not a recorded posture.
        let verify: VerifyMode = serde_json::from_value(serde_json::Value::String(
            config["sandbox"]["verify"].as_str()?.to_owned(),
        ))
        .ok()?;
        let verifier_egress: VerifierEgress = serde_json::from_value(serde_json::Value::String(
            config["sandbox"]["verifier_egress"].as_str()?.to_owned(),
        ))
        .ok()?;
        let wall = &config["agent"]["limits"]["wall_time_seconds"];
        let seconds = if wall.is_null() {
            None
        } else {
            Some(wall.as_f64()?)
        };
        let oracle_budget =
            crate::runs::trial::eligibility::OracleBudgetPolicy::from_wall_time_seconds(seconds)
                .ok()?;
        Some(crate::runs::trial::eligibility::EligibilityKey {
            lock_sha256: plan.lock_sha256.clone(),
            image_ledger_sha256: plan.image_ledger_sha256.clone(),
            verify,
            verifier_egress,
            verifier_version: verifier_version.to_owned(),
            oracle_budget,
            task_timing: plan.eligibility_task_timing.clone(),
            program_timing: plan.eligibility_program_timing.clone(),
        })
    })();
    let dataset = &config["dataset"];
    let (public, public_tasks, private_tasks) = visibility(dataset);
    let mut comparability = BTreeMap::new();
    comparability.insert("lock_sha256".to_owned(), plan.lock_sha256.clone());
    comparability.insert("selection_sha256".to_owned(), plan.selection_sha256.clone());
    comparability.insert("verifier_version".to_owned(), verifier_version.to_owned());
    comparability.insert(
        "agent_definition_digest".to_owned(),
        plan.agent_definition_digest.clone(),
    );
    // The image ledger digest is a plan document field, so the field-wise
    // diff carries it; a plan without the field and an images-built-per-trial
    // plan both read as "none".
    comparability.insert(
        "image_ledger_sha256".to_owned(),
        plan.image_ledger_sha256
            .clone()
            .unwrap_or_else(|| "none".to_owned()),
    );
    comparability.insert(
        "limits".to_owned(),
        canonical_string(&config["agent"]["limits"]),
    );
    comparability.insert(
        "sampling".to_owned(),
        canonical_string(&config["agent"]["sampling"]),
    );
    comparability.insert(
        "model_call_max_attempts".to_owned(),
        if config["agent"]["kind"].as_str() == Some("native") {
            config["run"]["retry"]["model_call_max_attempts"]
                .as_u64()
                .filter(|trials| (1..=u64::from(u32::MAX)).contains(trials))
                .map(|trials| trials.to_string())
                .unwrap_or_else(|| "unrecorded".to_owned())
        } else {
            "none".to_owned()
        },
    );
    comparability.insert(
        "verify".to_owned(),
        config["sandbox"]["verify"]
            .as_str()
            .unwrap_or("unknown")
            .to_owned(),
    );
    comparability.insert(
        "verifier_egress".to_owned(),
        config["sandbox"]["verifier_egress"]
            .as_str()
            .unwrap_or("unknown")
            .to_owned(),
    );
    comparability.insert("aiperf".to_owned(), plan.aiperf.clone());
    let configured_repetitions = config["run"]["repetitions"]
        .as_u64()
        .and_then(|repetitions| u32::try_from(repetitions).ok())
        .unwrap_or(1)
        .max(1);
    let mut task_ids = crate::model::wire::task::identity::execution_task_ids(
        plan.tasks
            .iter()
            .map(|task| (task.name.as_str(), task.ordinal)),
    );
    // Keep selection order until every per-member field is keyed. The reader's
    // public task listing is sorted, but ordinals are never regenerated from it.
    let task_names: BTreeMap<_, _> = task_ids
        .iter()
        .zip(&plan.tasks)
        .map(|(id, task)| (id.clone(), task.name.clone()))
        .collect();
    let task_checksums = task_ids
        .iter()
        .zip(&plan.tasks)
        .map(|(id, task)| (id.clone(), task.harbor_sha256.clone()))
        .collect();
    let public_tasks = task_names
        .iter()
        .filter(|(_, name)| public_tasks.contains(*name))
        .map(|(id, _)| id.clone())
        .collect();
    let private_tasks = task_names
        .iter()
        .filter(|(_, name)| private_tasks.contains(*name))
        .map(|(id, _)| id.clone())
        .collect();
    task_ids.sort();
    if let Some(environment) = &plan.environment
        && (environment.len() != task_ids.len()
            || task_ids.iter().any(|id| !environment.contains_key(id))
            || environment.values().any(|label| !label.is_valid()))
    {
        return Err(ReportError::Corrupt {
            path: path.display().to_string(),
            reason: "environment disclosure is malformed or does not cover the planned tasks"
                .to_owned(),
        });
    }
    if plan.schema == crate::capture::run_config::EVAL_SCHEMA_V2_ID {
        if config["schema"].as_str() != Some(plan.schema.as_str())
            || plan
                .environment
                .as_ref()
                .is_none_or(|environment| environment.values().any(|entry| entry.runtime.is_none()))
        {
            return Err(ReportError::Corrupt {
                path: path.display().to_string(),
                reason: "new-schema eval run requires matching config schema and complete resolved runtime/budget identity".to_owned(),
            });
        }
        let runtimes: BTreeMap<_, _> = plan
            .environment
            .iter()
            .flat_map(|environment| environment.iter())
            .map(|(task, entry)| (task, &entry.runtime))
            .collect();
        let value = serde_json::to_value(runtimes).map_err(|_| ReportError::Corrupt {
            path: path.display().to_string(),
            reason: "invalid eval run runtime identity".to_owned(),
        })?;
        comparability.insert("schema".to_owned(), plan.schema.clone());
        comparability.insert("runtime".to_owned(), canonical_string(&value));
    } else if plan
        .environment
        .as_ref()
        .is_some_and(|environment| environment.values().any(|entry| entry.runtime.is_some()))
    {
        return Err(ReportError::Corrupt {
            path: path.display().to_string(),
            reason: "this suite schema does not carry runtime identity".to_owned(),
        });
    }
    // Advisory environment fields remain excluded. This new role-specific
    // execution-state guard is present only when recorded; plans without it
    // keep their exact comparability document. Prepared rows also bind it via
    // the complete image-ledger digest above.
    if let Some(environment) = &plan.environment {
        let verifier_states: BTreeMap<_, _> = environment
            .iter()
            .filter_map(|(task, disclosure)| {
                disclosure
                    .verifier_emulation
                    .as_ref()
                    .map(|state| (task, state))
            })
            .collect();
        if !verifier_states.is_empty() {
            let value =
                serde_json::to_value(verifier_states).map_err(|_| ReportError::Corrupt {
                    path: path.display().to_string(),
                    reason: "invalid verifier platform disclosure".into(),
                })?;
            comparability.insert("verifier_emulation".into(), canonical_string(&value));
        }
        let cache_states: BTreeMap<_, _> = environment
            .iter()
            .filter_map(|(task, disclosure)| {
                disclosure
                    .verifier_compose_cache_observation
                    .map(|state| (task, state))
            })
            .collect();
        if !cache_states.is_empty() {
            let value = serde_json::to_value(cache_states).map_err(|_| ReportError::Corrupt {
                path: path.display().to_string(),
                reason: "invalid verifier Compose cache observation".into(),
            })?;
            comparability.insert(
                "verifier_compose_cache_observation".into(),
                canonical_string(&value),
            );
        }
    }
    let profile_ids = config["endpoint_profiles"]
        .as_object()
        .map(|profiles| profiles.keys().cloned().collect())
        .unwrap_or_default();
    Ok(PlanView {
        is_suite: true,
        hash_key,
        configured_repetitions,
        task_ids,
        task_names,
        profile_ids,
        comparability,
        comparability_key: Some(plan.comparability_key),
        visibility_public: public,
        public_tasks,
        private_tasks,
        task_checksums,
        eligibility_key,
        environment: plan.environment,
        seed_emulation: None,
        seed_verifier_emulation: None,
        seed_compose_cache_observation: None,
        seed_platform_unrecorded: false,
        seed_runtime: None,
        has_archival_dataset_projection,
        terminal_runtime: None,
        terminal_policy: None,
    })
}

/// Reads `eligibility.json` when present. Every plan task must be covered
/// exactly once (fail closed; a task the writer left `pending` carries no
/// verdict row and fails the same rule).
fn read_eligibility(
    run_dir: &Path,
    plan: &PlanView,
) -> Result<Option<BTreeMap<String, EligibilityReading>>, ReportError> {
    use crate::runs::trial::eligibility::{EligibilityError, EligibilityVerdict, ExclusionReason};
    let path = run_dir.join("eligibility.json");
    match std::fs::symlink_metadata(&path) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(_) => {
            return Err(ReportError::Corrupt {
                path: path.display().to_string(),
                reason: "original eligibility metadata unavailable".into(),
            });
        }
        Ok(_) => {}
    }
    let expected = plan
        .eligibility_key
        .as_ref()
        .ok_or_else(|| ReportError::Corrupt {
            path: path.display().to_string(),
            reason: "eligibility requires recorded, recognized suite posture".into(),
        })?;
    // The owning reader joins metadata and every input/program companion under
    // one held parent, checks the independently recorded plan key, and validates
    // original witnesses, reports, journal, aggregation and row qualification.
    let document = crate::runs::trial::eligibility::read_existing(&path, expected).map_err(
        |error| match error {
            EligibilityError::KeyMismatch { .. } => ReportError::EligibilityMismatch {
                path: path.display().to_string(),
            },
            _ => ReportError::Corrupt {
                path: path.display().to_string(),
                reason: error.to_string(),
            },
        },
    )?;
    let Some(document) = document else {
        return Ok(None);
    };
    let mut verdicts = BTreeMap::new();
    for task in document.tasks {
        let reading = match task.verdict {
            EligibilityVerdict::Eligible { .. } => EligibilityReading {
                eligible: true,
                reason: None,
            },
            EligibilityVerdict::Excluded { reason, .. } => EligibilityReading {
                eligible: false,
                reason: Some(
                    match reason {
                        ExclusionReason::NoSolution => "no_solution",
                        ExclusionReason::OracleFailed => "oracle_failed",
                        ExclusionReason::PatchApplyFailed => "patch_apply_failed",
                        ExclusionReason::PatchTooLarge => "patch_too_large",
                    }
                    .into(),
                ),
            },
            EligibilityVerdict::InfrastructureFailed { .. } => EligibilityReading {
                eligible: false,
                reason: Some("infrastructure_failed".into()),
            },
        };
        if verdicts.insert(task.task, reading).is_some() {
            return Err(ReportError::Corrupt {
                path: path.display().to_string(),
                reason: "a task appears twice".into(),
            });
        }
    }
    if verdicts.keys().any(|task| !plan.task_ids.contains(task)) {
        return Err(ReportError::Corrupt {
            path: path.display().to_string(),
            reason: "an eligibility verdict names a task outside the plan".into(),
        });
    }
    if plan
        .task_ids
        .iter()
        .any(|task| !verdicts.contains_key(task))
    {
        return Err(ReportError::Corrupt {
            path: path.display().to_string(),
            reason: "a plan task has no eligibility verdict".into(),
        });
    }
    Ok(Some(verdicts))
}

/// A protected dataset-reward snapshot bound to its journal history.
pub struct DatasetRewards {
    /// Complete selected reward objects in observed completion order per profile.
    pub profiles: BTreeMap<String, Vec<Option<crate::model::report::dataset_metrics::Reward>>>,
    /// Whether the latest journal generation ends at a complete record boundary.
    /// Older generations must be intact and closed.
    pub latest_tail_intact: bool,
    /// Domain-tagged digest of all validated journal records, including generations.
    pub journal_sha256: String,
}

/// Read complete selected reward objects in observed completion order.
/// A torn newline-less final record in the latest generation is excluded without
/// repair and marks the journal incomplete. Older generations must be intact and
/// closed; complete malformed or oversized lines still fail closed. The journal's
/// record path selects each verification; orphaned newer folders cannot replace
/// it. Unscored terminals contribute null, not diagnostic grades.
pub fn read_dataset_rewards(run_dir: &Path) -> Result<DatasetRewards, ReportError> {
    use crate::model::wire::journal::EvalJournalEvent;
    use sha2::{Digest, Sha256};
    let started = std::time::Instant::now();
    let mut journal_hash = Sha256::new();
    journal_hash.update(b"aiperf:dataset-metric-journals-v1\0");
    let plan_path = run_dir.join("plan.json");
    let bytes = read_artifact_bytes(&plan_path, MAX_JSON_ARTIFACT_BYTES)?;
    let value: Value = serde_json::from_slice(&bytes).map_err(|error| ReportError::Corrupt {
        path: plan_path.display().to_string(),
        reason: error.to_string(),
    })?;
    let eval_run_plan: crate::runs::scheduler::plan::EvalRunPlanDocument =
        serde_json::from_slice(&bytes).map_err(|error| ReportError::Corrupt {
            path: plan_path.display().to_string(),
            reason: error.to_string(),
        })?;
    let digest = eval_run_plan
        .digest()
        .map_err(|error| ReportError::Corrupt {
            path: plan_path.display().to_string(),
            reason: error.to_string(),
        })?;
    let plan = read_scheduled_plan(&plan_path, &bytes, value)?;
    // Membership is tested once per journal record; the sets keep that a
    // lookup instead of a linear scan over every plan id.
    let plan_task_ids: BTreeSet<&str> = plan.task_ids.iter().map(String::as_str).collect();
    let plan_profile_ids: BTreeSet<&str> = plan.profile_ids.iter().map(String::as_str).collect();
    let mut selected = BTreeMap::new();
    let mut ordinal = 0usize;
    let mut latest_tail_intact = true;
    let paths =
        crate::runs::scheduler::journal_paths(run_dir).map_err(|error| ReportError::Corrupt {
            path: run_dir.display().to_string(),
            reason: error.to_string(),
        })?;
    let latest_generation = paths.len().checked_sub(1);
    for (generation, path) in paths.into_iter().enumerate() {
        let (records, complete_len) =
            crate::runs::journal::read_records(&path).map_err(|error| ReportError::Corrupt {
                path: path.display().to_string(),
                reason: error.to_string(),
            })?;
        let file_len = std::fs::symlink_metadata(&path)
            .map_err(|error| ReportError::Corrupt {
                path: path.display().to_string(),
                reason: error.to_string(),
            })?
            .len();
        let torn_tail = file_len != complete_len;
        if Some(generation) != latest_generation {
            if torn_tail {
                return Err(ReportError::Corrupt {
                    path: path.display().to_string(),
                    reason: "non-latest journal has a torn final line".into(),
                });
            }
            if !matches!(
                records.last().map(|record| &record.event),
                Some(EvalJournalEvent::Closed { .. })
            ) {
                return Err(ReportError::Corrupt {
                    path: path.display().to_string(),
                    reason: "non-latest journal is not closed".into(),
                });
            }
        }
        latest_tail_intact &= !torn_tail;
        let generation = u32::try_from(generation).map_err(|_| ReportError::Corrupt {
            path: path.display().to_string(),
            reason: "journal generation overflow".into(),
        })?;
        crate::runs::scheduler::check_opened(&records, &digest, generation).map_err(|error| {
            ReportError::Corrupt {
                path: path.display().to_string(),
                reason: error.to_string(),
            }
        })?;
        journal_hash.update(generation.to_le_bytes());
        journal_hash.update(serde_json::to_vec(&records).map_err(|error| {
            ReportError::Corrupt {
                path: path.display().to_string(),
                reason: error.to_string(),
            }
        })?);
        for record in records {
            if let EvalJournalEvent::TrialFinished {
                key,
                record,
                classification,
                ..
            } = record.event
            {
                if !plan_profile_ids.contains(key.repetition.endpoint_profile_id.as_str())
                    || !plan_task_ids.contains(key.repetition.task_id.as_str())
                    || key.repetition.repetition_index >= plan.configured_repetitions
                {
                    return Err(ReportError::Corrupt {
                        path: path.display().to_string(),
                        reason: "dataset metric trial is absent from the plan".into(),
                    });
                }
                selected.insert(
                    key.repetition.clone(),
                    (ordinal, key, record, classification),
                );
                ordinal = ordinal.checked_add(1).ok_or_else(|| ReportError::Corrupt {
                    path: path.display().to_string(),
                    reason: "dataset metric completion order overflow".into(),
                })?;
            }
        }
    }
    let mut selected = selected.into_iter().collect::<Vec<_>>();
    selected.sort_by_key(|(_, (ordinal, _, _, _))| *ordinal);
    let mut rewards = plan
        .profile_ids
        .iter()
        .cloned()
        .map(|profile| (profile, Vec::new()))
        .collect::<BTreeMap<String, Vec<Option<crate::model::report::dataset_metrics::Reward>>>>();
    for (repetition, (_, key, record, classification)) in selected {
        let is_scored = matches!(
            classification,
            TrialClassification::Scored {
                authority: Authority::AiperfVerified,
                ..
            }
        );
        // Harbor parity (`aggregate_reward_dicts`): a trial
        // whose verifier ran but produced no usable scalar reward — an empty
        // or multi-key reward document settles natively as
        // `excluded/invalid_verifier` — still feeds its complete verified
        // reward object to the dataset reducers, which aggregate every key;
        // a trial with no verified evidence at all (timeout, absent or
        // malformed reward) contributes `None`, Harbor's 0 in the means.
        let opens_evidence = is_scored
            || matches!(
                classification,
                TrialClassification::Excluded {
                    reason: ExclusionReason::InvalidVerifier
                }
            );
        let reward = if opens_evidence {
            use aiperf_workloads::agent::blobs::{BlobResolver, FileBlobResolver};
            let path = run_dir.join(record.as_str());
            let value = read_json_artifact(&path, MAX_TRIAL_JSON_BYTES)?;
            let corrupt = || ReportError::Corrupt {
                path: path.display().to_string(),
                reason: "dataset reward evidence disagrees with its selected journal terminal"
                    .into(),
            };
            let directory = path.parent().ok_or_else(corrupt)?;
            let generation = value["generation"].as_u64().ok_or_else(corrupt)?;
            // Verification generations are u32 on disk; an out-of-range
            // recorded generation cannot correspond to a retained directory.
            let generation = u32::try_from(generation).map_err(|_| corrupt())?;
            if value["key"] != serde_json::to_value(&key).map_err(|_| corrupt())?
                || value["classification"]
                    != serde_json::to_value(classification).map_err(|_| corrupt())?
                || directory.file_name().and_then(|name| name.to_str())
                    != Some(
                        crate::model::wire::verification_pass::generation_directory_name(
                            generation,
                        )
                        .as_str(),
                    )
            {
                return Err(corrupt());
            }
            if value.get("program").is_some() {
                read_program_evidence(run_dir, &path, &key)?
                    .reward
                    .map(|document| document.metrics)
            } else if value["verification"]["kind"] == "verified" {
                let reference =
                    serde_json::from_value(value["report"].clone()).map_err(|_| corrupt())?;
                let payload = FileBlobResolver::open(directory)
                    .map_err(|_| corrupt())?
                    .resolve(&reference)
                    .map_err(|_| corrupt())?;
                let sealed: Value = serde_json::from_slice(&payload).map_err(|_| corrupt())?;
                if sealed != value["verification"] {
                    return Err(corrupt());
                }
                let reward: crate::model::report::dataset_metrics::Reward = serde_json::from_value(
                    value["verification"]["metrics"].clone(),
                )
                .map_err(|error| ReportError::Corrupt {
                    path: path.display().to_string(),
                    reason: format!("invalid complete reward object: {error}"),
                })?;
                if reward.values().any(|value| !value.is_finite()) {
                    return Err(ReportError::Corrupt {
                        path: path.display().to_string(),
                        reason: "nonfinite dataset reward".into(),
                    });
                }
                Some(reward)
            } else if is_scored {
                // A scored terminal without verified reward evidence is
                // journal/document disagreement, never a 0.
                return Err(corrupt());
            } else {
                None
            }
        } else {
            None
        };
        rewards
            .entry(repetition.endpoint_profile_id)
            .or_default()
            .push(reward);
    }
    let reward_rows: usize = rewards.values().map(Vec::len).sum();
    tracing::info!(
        run_dir = %run_dir.display(),
        rewards = reward_rows,
        elapsed_ms = started.elapsed().as_millis(),
        "eval report: dataset rewards read"
    );
    Ok(DatasetRewards {
        profiles: rewards,
        latest_tail_intact,
        journal_sha256: format!("{:x}", journal_hash.finalize()),
    })
}

// Only program publishers with the single-report-store covenant use this path.
// The expected bytes establish report correspondence, not journal or grading authority.
fn verify_program_report(
    directory: &Path,
    reference: &aiperf_core::model::agent::trajectory::BlobRef,
    expected: &[u8],
) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use sha2::{Digest, Sha256};
        let held = aiperf_core::fsio::artifact_file::open_directory_no_follow(directory)
            .map_err(std::io::Error::other)?;
        let digest = format!("{:x}", Sha256::digest(expected));
        aiperf_engine::kernel::agent::trajectory::verify_single_blob_store_at(
            &held, reference, &digest,
        )
    }
    #[cfg(not(unix))]
    {
        let _ = (directory, reference, expected);
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "held program report verification is unavailable on this host",
        ))
    }
}

struct ProgramReadback {
    program: crate::model::wire::step::result::ProgramAggregate,
    report: Option<aiperf_core::model::agent::trajectory::BlobRef>,
    reward: Option<crate::model::wire::verifier::RewardDocument>,
    witnesses: Vec<(
        crate::model::wire::step::result::ProgramStepWitness,
        crate::model::wire::step::result::StepVerificationWitness,
    )>,
}

fn read_program_evidence(
    run_dir: &Path,
    path: &Path,
    key: &crate::model::wire::trial::identity::TrialKey,
) -> Result<ProgramReadback, ReportError> {
    let bytes = read_artifact_bytes(path, MAX_TRIAL_JSON_BYTES)?;
    read_program_evidence_bytes(run_dir, path, key, &bytes)
}

fn read_program_evidence_bytes(
    run_dir: &Path,
    path: &Path,
    key: &crate::model::wire::trial::identity::TrialKey,
    bytes: &[u8],
) -> Result<ProgramReadback, ReportError> {
    use crate::model::wire::step::result::{ProgramAggregate, StepVerificationWitness};
    use crate::model::wire::trial::record::VerifyRecord;
    use sha2::{Digest, Sha256};
    #[derive(Deserialize)]
    struct Projection {
        program: ProgramAggregate,
        report: Option<aiperf_core::model::agent::trajectory::BlobRef>,
    }
    let corrupt = || ReportError::Corrupt {
        path: path.display().to_string(),
        reason: "program strategy evidence differs from its original step witnesses".to_owned(),
    };
    let projection: Projection = serde_json::from_slice(bytes).map_err(|_| corrupt())?;
    let program = projection.program;
    program.validate().map_err(|_| corrupt())?;
    if &program.trial != key {
        return Err(corrupt());
    }
    if let Some(reference) = projection.report {
        verify_program_report(
            path.parent().ok_or_else(corrupt)?,
            &reference,
            &serde_json::to_vec(&program).map_err(|_| corrupt())?,
        )
        .map_err(|_| corrupt())?;
    } else if program.reward.is_some() || program.diagnostic_reward.is_some() {
        return Err(corrupt());
    }
    let mut rewards = Vec::with_capacity(program.steps.len());
    let mut witnesses = Vec::with_capacity(program.steps.len());
    for original in &program.steps {
        let witness_path = run_dir.join(original.record.as_str());
        let payload = read_artifact_bytes(&witness_path, MAX_TRIAL_JSON_BYTES)?;
        let digest = format!("{:x}", Sha256::digest(&payload));
        if digest != original.sha256 {
            return Err(corrupt());
        }
        let witness: StepVerificationWitness =
            serde_json::from_slice(&payload).map_err(|_| corrupt())?;
        let canonical = key
            .directory()
            .join(
                &crate::model::wire::verification_pass::generation_directory_name(
                    witness.generation,
                ),
            )
            .and_then(|path| path.join("verification.json"))
            .map_err(|_| corrupt())?;
        if witness.schema != "aiperf.eval.step-verification/1"
            || witness.step != original.step
            || original.record != canonical
            || witness.stop != witness.agent.as_ref().map(|agent| agent.stop)
        {
            return Err(corrupt());
        }
        let reward = match &witness.verification {
            VerifyRecord::Verified { metrics, .. } => {
                let reference = witness.report.ok_or_else(corrupt)?;
                verify_program_report(
                    witness_path.parent().ok_or_else(corrupt)?,
                    &reference,
                    &serde_json::to_vec(&witness.verification).map_err(|_| corrupt())?,
                )
                .map_err(|_| corrupt())?;
                Some(
                    crate::model::wire::verifier::RewardDocument::new(metrics.clone())
                        .map_err(|_| corrupt())?,
                )
            }
            _ => None,
        };
        rewards.push(reward);
        witnesses.push((original.clone(), witness));
    }
    let selected = program.select(&rewards).map_err(|_| corrupt())?;
    if selected != program.reward
        || (program.diagnostic_reward.is_some()
            && program.select_diagnostic(&rewards).map_err(|_| corrupt())?
                != program.diagnostic_reward)
    {
        return Err(corrupt());
    }
    Ok(ProgramReadback {
        program,
        report: projection.report,
        reward: selected,
        witnesses,
    })
}

/// Reads the newest journal generation's `Closed.complete` through the
/// observational journal reader (`crate::runs::journal::read_records`):
/// the complete prefix is read without repairing the file. A generation
/// without a `Closed` record, or with a torn newline-less final line (a crash
/// artifact; only resume's reopen truncates it), never closed cleanly and
/// reports `Some(false)`. Complete malformed lines, sequence breaks, oversized
/// records or torn suffixes, and oversize journals still fail closed.
fn read_journal_complete(run_dir: &Path) -> Result<Option<bool>, ReportError> {
    let generations = match crate::runs::scheduler::journal_paths(run_dir) {
        Ok(paths) => paths,
        Err(crate::runs::scheduler::EvalRunError::Journal(
            crate::runs::journal::JournalError::Io { path, source },
        )) if path == run_dir.join("journal.jsonl")
            && source.kind() == std::io::ErrorKind::NotFound =>
        {
            return Ok(None);
        }
        Err(error) => {
            return Err(ReportError::Corrupt {
                path: run_dir.display().to_string(),
                reason: error.to_string(),
            });
        }
    };
    let Some(latest) = generations.last() else {
        return Ok(None);
    };
    // A torn, newline-less final line is a crash artifact, not corruption:
    // observe the complete prefix without repairing it (as the step-capture
    // reader does) and report the run as not cleanly closed. Complete
    // malformed lines still fail closed in the bounded parser.
    let (records, complete_len) =
        crate::runs::journal::read_records(latest).map_err(|error| ReportError::Corrupt {
            path: latest.display().to_string(),
            reason: error.to_string(),
        })?;
    let file_len = std::fs::metadata(latest)
        .map_err(|error| ReportError::Corrupt {
            path: latest.display().to_string(),
            reason: error.to_string(),
        })?
        .len();
    let torn_tail = file_len > complete_len;
    let mut complete = None;
    for record in &records {
        if let crate::model::wire::journal::EvalJournalEvent::Closed { complete: c } = &record.event
        {
            complete = Some(*c);
        }
    }
    Ok(Some(!torn_tail && complete.unwrap_or(false)))
}

/// The seed/single-trial route's run-level completion, derived from its
/// recorded trial lifecycle.
///
/// Writers record an explicit command disposition. Markerless seed
/// documents can also prove completion through a settled verification terminal:
/// an operator cancellation always replaces that terminal with `not_run`. A
/// markerless `not_run`, missing verification, or identity-only document proves
/// neither completion nor interruption and remains unknown, not affirmatively
/// incomplete. A recorded cancellation stop is read as an affirmative incomplete
/// close whatever its source — `operator` or an agent-internal `phase_end` /
/// `stop_condition` — because the trial classifier excludes every cancellation
/// as cancelled regardless of the verification axis. An explicit cancellation
/// takes precedence over positive evidence.
///
/// A multi-step program records a `program_reference` for its parent evidence.
/// Its interrupted projection is not a completion marker: it is retained as an
/// excluded/cancelled `program_result`, including before any journal was opened.
fn seed_completion(finals: &BTreeMap<(String, String, u32), TrialJsonWire>) -> Option<bool> {
    if finals.is_empty() {
        return Some(false);
    }
    // A plain loop, not `Iterator::fold` on an `Option`: `try_fold` would
    // short-circuit on an unknown accumulator and drop a later affirmative
    // incomplete close (`None` then `Some(false)` must stay `Some(false)`).
    let mut complete = Some(true);
    for trial in finals.values() {
        let trial_complete = if matches!(trial.stop, Some(AgentStopReason::Cancelled { .. }))
            || matches!(
                trial.external_termination,
                Some(crate::model::wire::external_agent::ExternalTermination::Cancelled { .. })
            )
            || matches!(
                trial.program_result,
                Some((
                    TrialClassification::Excluded {
                        reason: ExclusionReason::Cancelled,
                    },
                    _
                ))
            ) {
            Some(false)
        } else if let Some(disposition) = trial.completion_disposition {
            Some(disposition == TerminalCommandDisposition::Completed)
        } else if trial.program_reference.is_some() {
            Some(true)
        } else {
            match trial.verification {
                Some(
                    VerifyRecordWire::Verified { .. }
                    | VerifyRecordWire::PatchTooLarge { .. }
                    | VerifyRecordWire::PatchApplyFailed
                    | VerifyRecordWire::NoReward { .. },
                ) => Some(true),
                Some(VerifyRecordWire::Failed { .. }) => Some(false),
                Some(VerifyRecordWire::NotRun) | None => None,
            }
        };
        complete = combine_completion(complete, trial_complete);
    }
    complete
}

/// Both available lifecycle records must affirm completion. An incomplete
/// record dominates uncertainty; missing evidence never manufactures a close.
fn combine_completion(left: Option<bool>, right: Option<bool>) -> Option<bool> {
    match (left, right) {
        (Some(false), _) | (_, Some(false)) => Some(false),
        (Some(true), Some(true)) => Some(true),
        _ => None,
    }
}

/// Classifies one derive-path trial from its `trial.json` fields,
/// mirroring the suite scheduler's execution classification on the seed
/// artifacts (the seed trial carries no sealed verifier report blob).
///
/// `disposition` is the route's recorded command disposition. An `interrupted`
/// closure is the operator-cancellation fact: the writer records it beside
/// `verification: not_run`, so the verification terminal alone cannot
/// distinguish it from a finished-but-unverifiable trial. The trial is excluded
/// as cancelled — never "valid evidence without a score", whose contract
/// requires a finished agent — and the run cannot read as complete. A settled
/// `sandbox_lost`/`harness_fault` stop (or a persisted delegated child fault)
/// retains the classifier's fault attribution: interruption observed after that
/// stop settled does not erase its cause.
fn classify_derived(
    stop: Option<AgentStopReason>,
    child_fault: Option<ChildFault>,
    verification: Option<&VerifyRecordWire>,
    has_external_terminal: bool,
    disposition: Option<TerminalCommandDisposition>,
) -> (TrialClassification, Option<f64>) {
    if disposition == Some(TerminalCommandDisposition::Interrupted)
        && !matches!(
            stop,
            Some(AgentStopReason::SandboxLost | AgentStopReason::HarnessFault { .. })
        )
        && child_fault.is_none()
    {
        return (
            TrialClassification::Excluded {
                reason: ExclusionReason::Cancelled,
            },
            None,
        );
    }
    let outcome = match verification {
        None => VerificationOutcome::NotRun {
            reason: NotRunReason::VerifierNotApplicable,
        },
        Some(VerifyRecordWire::Verified { metrics }) => {
            match metrics
                .get("reward")
                .copied()
                .and_then(|reward| FiniteScore::try_from(reward).ok())
            {
                Some(reward) => VerificationOutcome::Verified {
                    reward,
                    authority: Authority::AiperfVerified,
                    report: None,
                },
                // A verifier that wrote no scalar `reward` established no
                // score: untrustworthy verifier evidence, never a 0.
                None => VerificationOutcome::Verified {
                    reward: FiniteScore::ZERO,
                    authority: Authority::Unverified,
                    report: None,
                },
            }
        }
        // A patch that cannot be verified scores 0 without running the
        // verifier. `PatchTooLarge` is the earlier arm:
        // never produced since, kept so pre-sweep records keep their
        // recorded meaning.
        Some(VerifyRecordWire::PatchTooLarge { .. } | VerifyRecordWire::PatchApplyFailed) => {
            VerificationOutcome::Verified {
                reward: FiniteScore::ZERO,
                authority: Authority::AiperfVerified,
                report: None,
            }
        }
        Some(VerifyRecordWire::NoReward { .. }) => VerificationOutcome::NoReward,
        Some(VerifyRecordWire::NotRun) => VerificationOutcome::NotRun {
            reason: NotRunReason::NoVerifierInput,
        },
        Some(VerifyRecordWire::Failed {
            stage,
            admission: Some(cause),
        }) if stage == "provision" || stage == "verify" => VerificationOutcome::NotRun {
            reason: (*cause).into(),
        },
        Some(VerifyRecordWire::Failed { stage, .. })
            if (stage == "provision" || stage == "agent")
                && stop.is_none()
                && !has_external_terminal =>
        {
            VerificationOutcome::NotRun {
                reason: NotRunReason::EnvironmentOpen,
            }
        }
        // A freeze-stage failure is the freeze/evidence fault it is: exact
        // task custody is unproven, but no container loss is claimed. The
        // stage label match is the wire record's own typed stage, never the
        // free-text reason.
        Some(VerifyRecordWire::Failed { stage, .. }) => VerificationOutcome::VerifierFailed {
            failure: if stage == "freeze" {
                VerifierFailure::FreezeFailed
            } else {
                VerifierFailure::ContainerLost
            },
        },
    };
    let agent = stop.map(|stop| AgentOutcome {
        stop,
        ledger: Default::default(),
        counters: AgentCounters::default(),
        trajectory: None,
        submit_call: None,
        child_fault,
    });
    let classification = if has_external_terminal {
        crate::model::report::classification::classify_verification(true, &outcome)
    } else {
        classify_trial(agent.as_ref(), &outcome)
    };
    let reward = match (&classification, &outcome) {
        (TrialClassification::Scored { .. }, VerificationOutcome::Verified { reward, .. }) => {
            Some(reward.get())
        }
        _ => None,
    };
    (classification, reward)
}

/// One trial directory: `(profile, task, repetition, trial, path)`.
type TrialDirEntry = (String, String, u32, u32, PathBuf);

/// Lists the trial directories under `trials/`, all segments validated
/// as safe single path segments.
fn trial_dirs(run_dir: &Path) -> Result<Vec<TrialDirEntry>, ReportError> {
    let mut out: Vec<PathBuf> = Vec::new();
    let trials = run_dir.join("trials");
    match std::fs::symlink_metadata(&trials) {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            return Err(ReportError::Corrupt {
                path: trials.display().to_string(),
                reason: "the trials directory is a symlink".to_owned(),
            });
        }
        Ok(metadata) if !metadata.is_dir() => {
            return Err(ReportError::Corrupt {
                path: trials.display().to_string(),
                reason: "the trials path is not a directory".to_owned(),
            });
        }
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(source) => return Err(ReportError::io("stating", &trials, source)),
    }
    let mut walk = vec![(trials, 0_u8)];
    while let Some((dir, depth)) = walk.pop() {
        let entries =
            std::fs::read_dir(&dir).map_err(|source| ReportError::io("listing", &dir, source))?;
        for entry in entries {
            let entry = entry.map_err(|source| ReportError::io("listing", &dir, source))?;
            let path = entry.path();
            // No-follow at every level, not only the leaf open: a symlinked
            // intermediate directory would otherwise redirect the walk
            // outside the run directory.
            let file_type = entry
                .file_type()
                .map_err(|source| ReportError::io("typing", &dir, source))?;
            if file_type.is_symlink() {
                return Err(ReportError::Corrupt {
                    path: path.display().to_string(),
                    reason: "a symlink inside the trials tree is refused".to_owned(),
                });
            }
            if !file_type.is_dir() {
                continue;
            }
            let name = entry
                .file_name()
                .into_string()
                .map_err(|_| ReportError::Corrupt {
                    path: path.display().to_string(),
                    reason: "non-UTF-8 trial path segment".to_owned(),
                })?;
            let is_safe = if depth == 1 {
                crate::model::wire::task::identity::is_safe_task_name(&name)
            } else {
                crate::model::wire::trial::identity::is_safe_path_segment(&name)
            };
            if !is_safe {
                return Err(ReportError::Corrupt {
                    path: path.display().to_string(),
                    reason: format!("unsafe path segment {name:?}"),
                });
            }
            if depth == 3 {
                out.push(path);
            } else {
                walk.push((path, depth + 1));
            }
        }
    }
    let mut parsed = Vec::with_capacity(out.len());
    for path in out {
        let segments: Vec<String> = path
            .strip_prefix(run_dir)
            .map_err(|_| ReportError::Corrupt {
                path: path.display().to_string(),
                reason: "escapes the run directory".to_owned(),
            })?
            .components()
            .map(|component| component.as_os_str().to_string_lossy().into_owned())
            .collect();
        let [trials, profile, task, rep, trial] =
            <[String; 5]>::try_from(segments).map_err(|segments| ReportError::Corrupt {
                path: path.display().to_string(),
                reason: format!("unexpected trial path shape ({} segments)", segments.len()),
            })?;
        debug_assert_eq!(trials, "trials");
        let repetition = rep
            .strip_prefix("rep-")
            .and_then(|rest| rest.parse().ok())
            .ok_or_else(|| ReportError::Corrupt {
                path: path.display().to_string(),
                reason: format!("malformed repetition segment {rep:?}"),
            })?;
        let trial_index = trial
            .strip_prefix("trial-")
            .and_then(|rest| rest.parse().ok())
            .ok_or_else(|| ReportError::Corrupt {
                path: path.display().to_string(),
                reason: format!("malformed trial segment {trial:?}"),
            })?;
        parsed.push((profile, task, repetition, trial_index, path));
    }
    parsed.sort();
    Ok(parsed)
}

/// Applies the live reader's completion/verification consistency rule
/// (`TerminalTrialRecord::validate`, `terminal_result.rs`) to the report
/// reader's projection of the same closure.
///
/// A recorded disposition must agree with the verification terminal it was
/// written beside, and an `interrupted` disposition requires
/// `verification: not_run`. Validating only the schema tag and the enum would
/// let a self-consistent-but-inaccurate closure (`interrupted` + `verified`)
/// become `excluded/cancelled` here while the live reader refuses it — and a
/// `completed`/`not_run` closure cannot establish that interruption occurred.
///
/// The unscored instruction route never runs a verifier and records no
/// verification terminal, so its document carries a disposition without one.
/// `completed` and `interrupted` remain meaningful there; an
/// `infrastructure_failed` disposition would claim a verifier failure that
/// never happened and is still refused.
fn validate_completion_consistency(
    disposition: TerminalCommandDisposition,
    verification: Option<&VerifyRecordWire>,
) -> Result<(), &'static str> {
    let Some(verification) = verification else {
        return if disposition == TerminalCommandDisposition::InfrastructureFailed {
            Err("an infrastructure_failed completion requires a verification record")
        } else {
            Ok(())
        };
    };
    let interrupted = disposition == TerminalCommandDisposition::Interrupted;
    let expected = if interrupted {
        TerminalCommandDisposition::Interrupted
    } else if matches!(verification, VerifyRecordWire::Failed { .. }) {
        TerminalCommandDisposition::InfrastructureFailed
    } else {
        TerminalCommandDisposition::Completed
    };
    if disposition != expected {
        return Err("the terminal completion disposition contradicts the verification record");
    }
    if interrupted && !matches!(verification, VerifyRecordWire::NotRun) {
        return Err("an interrupted terminal completion requires a not_run verification");
    }
    Ok(())
}

/// Reads one trial directory's `trial.json` when present, in whichever
/// of the two landed shapes it carries (distinguished by the suite
/// document's schema tag).
fn read_trial_json(
    path: &Path,
    direct_terminal: bool,
) -> Result<Option<TrialJsonWire>, ReportError> {
    let trial_json = path.join("trial.json");
    match std::fs::symlink_metadata(&trial_json) {
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(ReportError::io("inspecting", &trial_json, error)),
    }
    let bytes = read_artifact_bytes(&trial_json, MAX_TRIAL_JSON_BYTES)?;
    if direct_terminal {
        terminal::validate_trial_bytes(&trial_json, &bytes)?;
    }
    let value: Value = serde_json::from_slice(&bytes).map_err(|source| ReportError::Corrupt {
        path: trial_json.display().to_string(),
        reason: format!("invalid JSON: {source}"),
    })?;
    let corrupt = |source: serde_json::Error| ReportError::Corrupt {
        path: trial_json.display().to_string(),
        reason: format!("invalid trial.json: {source}"),
    };
    let has_terminal_field = value.get("external_terminal").is_some();
    let has_external_terminal = value
        .get("external_terminal")
        .is_some_and(|field| !field.is_null());
    // Two shapes exist: the seed document, which carries no schema tag, and
    // the suite document, which is exactly `TRIAL_SCHEMA`. A present tag that
    // is neither is a document this release does not read; refusing it is the
    // only honest answer, because the fall-through below would otherwise
    // reinterpret an unrecognized document as the untagged seed shape and
    // publish a report from bytes it does not understand.
    if let Some(tag) = value.get("schema") {
        match tag.as_str() {
            Some(crate::model::core::TRIAL_SCHEMA) => {}
            Some(schema) => {
                return Err(ReportError::Corrupt {
                    path: trial_json.display().to_string(),
                    reason: format!(
                        "trial.json carries schema {schema}, not {}",
                        crate::model::core::TRIAL_SCHEMA
                    ),
                });
            }
            None => {
                return Err(ReportError::Corrupt {
                    path: trial_json.display().to_string(),
                    reason: "trial.json carries a non-string schema tag".to_owned(),
                });
            }
        }
    }
    if value.get("schema").and_then(Value::as_str) == Some(crate::model::core::TRIAL_SCHEMA) {
        let document = crate::runs::scheduler::trial_worker::decode_trial_document(&bytes)
            .map_err(|error| ReportError::Corrupt {
                path: trial_json.display().to_string(),
                reason: error.to_string(),
            })?;
        let agent = document.agent;
        return Ok(Some(TrialJsonWire {
            task_id: document.key.repetition.task_id,
            repetition_index: document.key.repetition.repetition_index,
            trial_index: Some(document.key.trial_index),
            stop: agent.as_ref().map(|agent| agent.stop),
            child_fault: agent.as_ref().and_then(|agent| agent.child_fault),
            counters: agent.as_ref().map(|agent| agent.counters),
            verification: None,
            // The suite document keeps its verification and lifecycle in the
            // journal and `verify-<n>/`, never a terminal closure here.
            completion_disposition: None,
            external_termination: None,
            external_terminal: None,
            has_terminal_field: false,
            program_reference: None,
            program_result: None,
        }));
    }
    if has_external_terminal && !direct_terminal {
        terminal::validate_trial_bytes(&trial_json, &bytes)?;
    }
    let is_program_interrupted = match value.get("program_interrupted") {
        None => false,
        Some(Value::Bool(true)) if value["reward"].is_null() => true,
        Some(_) => {
            return Err(ReportError::Corrupt {
                path: trial_json.display().to_string(),
                reason: "invalid interrupted program reward state".into(),
            });
        }
    };
    let program_reference = match value.get("program_reference") {
        Some(reference) => Some(serde_json::from_value(reference.clone()).map_err(corrupt)?),
        None if value.get("steps").is_some() && !is_program_interrupted => {
            return Err(ReportError::Corrupt {
                path: trial_json.display().to_string(),
                reason: "authored program has no separate parent evidence".into(),
            });
        }
        None => None,
    };
    let seed: SeedTrialJsonWire = if direct_terminal || has_terminal_field {
        serde_json::from_slice(&bytes)
    } else {
        serde_json::from_value(value)
    }
    .map_err(|source| {
        if direct_terminal || has_terminal_field {
            ReportError::Corrupt {
                path: trial_json.display().to_string(),
                reason: "invalid terminal-bearing trial.json".into(),
            }
        } else {
            corrupt(source)
        }
    })?;
    if let Some(VerifyRecordWire::Failed {
        stage,
        admission: Some(_),
    }) = &seed.verification
        && stage != "provision"
        && stage != "verify"
    {
        return Err(ReportError::Corrupt {
            path: trial_json.display().to_string(),
            reason: "admission cause is not valid for the recorded stage".into(),
        });
    }
    let completion_disposition = match seed.completion.as_ref() {
        None => None,
        Some(completion) if completion.schema == "aiperf.eval.terminal-completion/1" => {
            // The live reader validates the disposition against the
            // verification terminal it was written beside; the report reader
            // must apply the same rule, or a self-consistent-but-inaccurate
            // closure (`interrupted` + `verified`) becomes `cancelled` here
            // while the live view refuses it.
            validate_completion_consistency(completion.disposition, seed.verification.as_ref())
                .map_err(|reason| ReportError::Corrupt {
                    path: trial_json.display().to_string(),
                    reason: reason.to_owned(),
                })?;
            Some(completion.disposition)
        }
        Some(_) => {
            return Err(ReportError::Corrupt {
                path: trial_json.display().to_string(),
                reason: "trial.json carries an unknown terminal completion schema".to_owned(),
            });
        }
    };
    Ok(Some(TrialJsonWire {
        task_id: seed.task_id,
        repetition_index: seed.repetition_index,
        trial_index: seed.trial_index,
        stop: seed.stop,
        child_fault: None,
        counters: seed.counters,
        verification: seed.verification,
        completion_disposition,
        external_termination: seed.external_agent.and_then(|agent| agent.termination),
        external_terminal: seed.external_terminal,
        has_terminal_field,
        program_reference,
        program_result: is_program_interrupted.then_some((
            // `program_interrupted` is the writer's cancellation fact, even
            // when it retained a submitted constituent stop and no journal.
            TrialClassification::Excluded {
                reason: ExclusionReason::Cancelled,
            },
            None,
        )),
    }))
}

/// The trial tree's read result.
struct FinalTrials {
    /// The highest-ordinal `trial.json` per `(profile, task, repetition)`.
    finals: BTreeMap<(String, String, u32), TrialJsonWire>,
    /// The profile ids that own at least one trial directory.
    recorded_profiles: BTreeSet<String>,
}

/// The final `trial.json` per `(profile, task, repetition)`, plus the profile
/// ids that own at least one trial directory.
///
/// A trial directory is the evidence that the run attempted a trial: it counts
/// even when the directory carries no `trial.json` (the trial started but never
/// recorded), which is what lets the report name the profile and read the
/// attempt as an infrastructure failure instead of dropping it.
fn final_trials(
    run_dir: &Path,
    accepted: Option<
        &BTreeMap<
            crate::model::wire::trial::identity::RepetitionKey,
            crate::runs::scheduler::assembly::FinalOutcome,
        >,
    >,
    direct_terminal_key: Option<&crate::model::wire::trial::identity::TrialKey>,
) -> Result<FinalTrials, ReportError> {
    let read_started = std::time::Instant::now();
    let dirs = trial_dirs(run_dir)?;
    let trial_dirs_total = dirs.len();
    let mut finals: BTreeMap<(String, String, u32), (u32, TrialJsonWire)> = BTreeMap::new();
    let mut recorded_profiles = BTreeSet::new();
    let mut trial_dirs_read = 0_usize;
    for (profile, task, repetition, trial_index, path) in dirs {
        trial_dirs_read += 1;
        // Per-trial reads are fast: batch the progress line instead of
        // logging every directory.
        if trial_dirs_read.is_multiple_of(100) {
            tracing::debug!(
                run_dir = %run_dir.display(),
                trial_dirs_read,
                trial_dirs_total,
                "eval report: reading trial directories"
            );
        }
        if let Some(accepted) = accepted {
            let trial = crate::model::wire::trial::identity::RepetitionKey {
                endpoint_profile_id: profile.clone(),
                task_id: task.clone(),
                repetition_index: repetition,
            };
            if accepted
                .get(&trial)
                .is_none_or(|outcome| outcome.key.trial_index != trial_index)
            {
                continue;
            }
        }
        recorded_profiles.insert(profile.clone());
        let Some(mut wire) = read_trial_json(&path, direct_terminal_key.is_some())? else {
            continue;
        };
        if let Some(expected) = direct_terminal_key
            && (profile != expected.repetition.endpoint_profile_id
                || task != expected.repetition.task_id
                || repetition != expected.repetition.repetition_index
                || trial_index != expected.trial_index)
        {
            return Err(ReportError::Corrupt {
                path: path.display().to_string(),
                reason: "trial coordinates differ from the direct terminal plan".into(),
            });
        }
        // Fail closed on an identity mismatch between the document and its
        // directory.
        if wire.task_id != task || wire.repetition_index != repetition {
            return Err(ReportError::Corrupt {
                path: path.display().to_string(),
                reason: "trial.json's identity differs from its directory".to_owned(),
            });
        }
        // The execution ordinal is part of the identity too. A document whose
        // top-level `trial_index` contradicts the directory it sits in must not
        // be silently associated with that directory's trial.
        if wire.trial_index.is_some_and(|index| index != trial_index) {
            return Err(ReportError::Corrupt {
                path: path.display().to_string(),
                reason: "trial.json's trial_index differs from its directory".to_owned(),
            });
        }
        let trial_key = crate::model::wire::trial::identity::TrialKey {
            repetition: crate::model::wire::trial::identity::RepetitionKey {
                endpoint_profile_id: profile.clone(),
                task_id: task.clone(),
                repetition_index: repetition,
            },
            trial_index,
        };
        if let Some(reference) = &wire.program_reference
            && wire.program_result.is_none()
        {
            wire.program_result =
                Some(direct_program::read(run_dir, &path, &trial_key, reference)?);
        } else if wire.program_result.is_none()
            && wire.verification.is_some()
            && direct_program::requires_reference(run_dir, &trial_key)?
        {
            return Err(ReportError::Corrupt {
                path: path.display().to_string(),
                reason: "original program journal requires separate parent evidence".into(),
            });
        }
        let key = (profile, task, repetition);
        match finals.get(&key) {
            Some((existing, _)) if *existing >= trial_index => {}
            _ => {
                finals.insert(key, (trial_index, wire));
            }
        }
    }
    let finals_len = finals.len();
    tracing::info!(
        run_dir = %run_dir.display(),
        trial_dirs = trial_dirs_total,
        final_trials = finals_len,
        elapsed_ms = read_started.elapsed().as_millis(),
        "eval report: trial directories read"
    );
    Ok(FinalTrials {
        finals: finals
            .into_iter()
            .map(|(key, (_, wire))| (key, wire))
            .collect(),
        recorded_profiles,
    })
}

/// Reads a run directory.
pub fn read_run_dir(run_dir: &Path) -> Result<RunData, ReportError> {
    read_run_dir_inner(run_dir, None)
}

pub(crate) fn read_run_dir_accepted(
    run_dir: &Path,
    accepted: &BTreeMap<
        crate::model::wire::trial::identity::RepetitionKey,
        crate::runs::scheduler::assembly::FinalOutcome,
    >,
    complete: Option<bool>,
) -> Result<RunData, ReportError> {
    read_run_dir_inner(run_dir, Some((accepted, complete)))
}

fn read_run_dir_inner(
    run_dir: &Path,
    accepted: Option<(
        &BTreeMap<
            crate::model::wire::trial::identity::RepetitionKey,
            crate::runs::scheduler::assembly::FinalOutcome,
        >,
        Option<bool>,
    )>,
) -> Result<RunData, ReportError> {
    if !run_dir.is_dir() {
        return Err(ReportError::NotFound(run_dir.display().to_string()));
    }
    let plan_started = std::time::Instant::now();
    let mut plan = read_plan(run_dir)?;
    // Membership is tested once per `results.jsonl` row; the sets keep that a
    // lookup instead of a linear scan over every plan id.
    let plan_task_ids: BTreeSet<&str> = plan.task_ids.iter().map(String::as_str).collect();
    let plan_profile_ids: BTreeSet<&str> = plan.profile_ids.iter().map(String::as_str).collect();
    tracing::debug!(
        run_dir = %run_dir.display(),
        tasks = plan.task_ids.len(),
        profiles = plan.profile_ids.len(),
        elapsed_ms = plan_started.elapsed().as_millis(),
        "eval report: plan parsed"
    );
    if plan.terminal_runtime.is_some() {
        terminal::reject_suite_inputs(run_dir, accepted.is_some())?;
    }
    let eligibility = read_eligibility(run_dir, &plan)?;
    let journal_complete = match accepted {
        Some((_, complete)) => Some(complete.unwrap_or(false)),
        None => {
            let journal_started = std::time::Instant::now();
            let complete = read_journal_complete(run_dir)?;
            tracing::info!(
                run_dir = %run_dir.display(),
                complete = ?complete,
                elapsed_ms = journal_started.elapsed().as_millis(),
                "eval report: journal parsed"
            );
            // A suite plan's `journal.jsonl` is written after `plan.json`, so
            // a suite run directory with no journal at all never closed — it
            // is not a run whose completeness is unknown. Returning `None`
            // here would leave a suite that never reached its `Opened` record
            // unestablished rather than affirmatively incomplete; the
            // three-state aggregate reads that as unknown, which understates
            // what the missing journal proves.
            //
            // The archival shape is the exception, and it is why this is
            // keyed on the archival projection rather than on `is_suite`
            // alone: an archival plan is a run directory imported from an
            // external Harbor run, so it has no AIPerf journal *by
            // construction*. A missing journal there is expected, and its
            // completeness stays `None` (inapplicable), which is what
            // `dataset_metrics`' archival fixture asserts. The seed route's
            // `None` is replaced below by its recorded trial lifecycle.
            match complete {
                None if plan.is_suite && !plan.has_archival_dataset_projection => Some(false),
                other => other,
            }
        }
    };
    let results_path = run_dir.join("results.jsonl");
    let terminal_key = plan.terminal_policy.as_ref().map(|policy| {
        crate::execution::contracts::terminal_identity::association::direct_trial_key(
            policy,
            &policy.fields().task,
        )
    });
    let FinalTrials {
        finals,
        recorded_profiles,
    } = final_trials(
        run_dir,
        accepted.map(|(outcomes, _)| outcomes),
        terminal_key.as_ref(),
    )?;
    // The direct-terminal route keeps no journal: its durable lifecycle is the
    // validated closure's recorded command disposition (`trial.json`), so the
    // run-level completeness input comes from that closure. Only `completed`
    // closes a run complete; `interrupted`, `infrastructure_failed` and a
    // a missing disposition stay not-complete, agreeing with the live view's
    // "interrupted or unresolved, never complete" at the boolean level. The
    // three-state does differ on `interrupted`: the live view publishes no
    // `GenerationClosed` for it (`web.rs`'s `terminal_closure_drafts`) and so
    // leaves the run unresolved, while the report records the affirmative
    // `Some(false)` close below. That is deliberate — a durable closure record
    // proves the run ended, so `Incomplete` is the honest state — and both
    // presentations still read `complete: false`. Without this the run's
    // `complete` defaulted to `true` (the seed shape's `None`), so an
    // operator-interrupted external run reported a complete, final-looking
    // report beside an exit code of 130 and an unresolved live view.
    //
    // The seed/single-trial route (including ordinary external runs) has no
    // suite journal either, but its `trial.json` *is* a lifecycle record: it
    // is written at the run's terminal step and carries an explicit
    // `aiperf.eval.terminal-completion/1` disposition. A settled
    // verification also proves completion, since cancellation rewrites it to
    // `not_run`. Ambiguous markerless records stay unknown; explicit
    // interruptions stay incomplete even with a retained `submitted` stop.
    // Program completion requires parent evidence, not merely a derived
    // classification. The previous absent-journal default completed them all.
    //
    // The archival scheduled plan is the remaining shape: a run directory
    // imported from an external Harbor run has no AIPerf journal *by
    // construction* and no AIPerf lifecycle record, so its completeness stays
    // `None` here — inapplicable, not unknown. The report bridge
    // projects that to an affirmative close, so an archival run reads
    // complete; a genuinely unknown run (no record establishes either
    // outcome) still aggregates to `Unknown` and never completes.
    let journal_complete = if plan.terminal_policy.is_some() {
        Some(
            finals
                .values()
                .next()
                .and_then(|trial| trial.completion_disposition)
                == Some(TerminalCommandDisposition::Completed),
        )
    } else if plan.is_suite || results_path.exists() {
        // The scheduled/archival shapes: the journal (or its archival
        // absence) is the completeness input.
        journal_complete
    } else {
        // The seed route: its recorded trial lifecycle is the run's only
        // lifecycle record when no journal exists. A journal, when present, is
        // also authoritative, so both must agree — a torn journal still reads
        // incomplete over a finished trial.
        let trial_complete = seed_completion(&finals);
        match journal_complete {
            Some(journal) => combine_completion(Some(journal), trial_complete),
            None => trial_complete,
        }
    };

    // (profile, task) -> repetition -> RepData.
    let mut profiles: BTreeMap<String, BTreeMap<String, Vec<(u32, RepData)>>> = BTreeMap::new();
    if (plan.is_suite || results_path.exists())
        && finals.values().any(|trial| trial.has_terminal_field)
    {
        return Err(ReportError::Corrupt {
            path: run_dir.display().to_string(),
            reason: "external terminal suite records are unsupported".into(),
        });
    }
    if results_path.exists() {
        // The suite path: the journaled final classifications are the
        // outcomes; trial.json supplies the counters. One row per planned
        // trial: a duplicated trial key is corruption (fail closed, as the
        // eligibility reader does).
        let mut seen_trials = std::collections::BTreeSet::new();
        for row in read_jsonl_lines(&results_path)? {
            let wire: ResultRowWire =
                serde_json::from_value(row).map_err(|_| ReportError::Corrupt {
                    path: results_path.display().to_string(),
                    reason: "invalid result row".to_owned(),
                })?;
            if wire.schema != "aiperf.eval.result/1" {
                return Err(ReportError::Corrupt {
                    path: results_path.display().to_string(),
                    reason: format!("unexpected result schema {:?}", wire.schema),
                });
            }
            if !plan_task_ids.contains(wire.task_id.as_str()) {
                return Err(ReportError::Corrupt {
                    path: results_path.display().to_string(),
                    // The reason omits the raw task id, like the eligibility
                    // exactness errors.
                    reason: "a result row names a task outside the plan".to_owned(),
                });
            }
            if wire.environment.as_ref()
                != plan
                    .environment
                    .as_ref()
                    .and_then(|labels| labels.get(&wire.task_id))
            {
                return Err(ReportError::Corrupt {
                    path: results_path.display().to_string(),
                    reason: "result environment disclosure disagrees with the plan".to_owned(),
                });
            }
            if !plan_profile_ids.contains(wire.endpoint_profile_id.as_str()) {
                return Err(ReportError::Corrupt {
                    path: results_path.display().to_string(),
                    reason: format!(
                        "a result row names a profile outside the plan: {:?}",
                        wire.endpoint_profile_id
                    ),
                });
            }
            // The plan's configured repetitions bound the planned matrix; a
            // row outside it is corruption, refused rather than dropped (the
            // journal path's own check).
            if wire.repetition_index >= plan.configured_repetitions {
                return Err(ReportError::Corrupt {
                    path: results_path.display().to_string(),
                    reason: "a result row names a repetition outside the plan".to_owned(),
                });
            }
            let key = (
                wire.endpoint_profile_id.clone(),
                wire.task_id.clone(),
                wire.repetition_index,
            );
            if !seen_trials.insert(key.clone()) {
                return Err(ReportError::Corrupt {
                    path: results_path.display().to_string(),
                    reason: "a trial appears twice in results.jsonl".to_owned(),
                });
            }
            let counters = finals.get(&key).and_then(|wire| wire.counters);
            let (classification, reward, recorded) = match (
                wire.status.as_str(),
                wire.classification,
            ) {
                ("finished", Some(classification)) => (classification, wire.reward, true),
                // A planned repetition with no finished terminal reads as
                // not_run (an infrastructure-level non-outcome, never
                // scored).
                _ => (
                    TrialClassification::InfrastructureFailed {
                        cause:
                            aiperf_core::model::agent::stop::InfrastructureCause::EnvironmentOpen,
                        trials: 1,
                    },
                    None,
                    false,
                ),
            };
            profiles
                .entry(wire.endpoint_profile_id)
                .or_default()
                .entry(wire.task_id)
                .or_default()
                .push((
                    wire.repetition_index,
                    RepData {
                        repetition: wire.repetition_index,
                        classification,
                        reward,
                        stop: wire
                            .stop
                            .or_else(|| finals.get(&key).and_then(|trial| trial.stop)),
                        counters,
                        recorded,
                        external_terminal: None,
                    },
                ));
        }
    } else {
        // The derive path (the single-worker run): classify each
        // final trial from its trial.json.
        for ((profile, task, repetition), wire) in &finals {
            let (classification, reward) = match wire.program_result {
                Some(result) => result,
                _ => classify_derived(
                    wire.stop,
                    wire.child_fault,
                    wire.verification.as_ref(),
                    wire.external_terminal.is_some(),
                    wire.completion_disposition,
                ),
            };
            profiles
                .entry(profile.clone())
                .or_default()
                .entry(task.clone())
                .or_default()
                .push((
                    *repetition,
                    RepData {
                        repetition: *repetition,
                        classification,
                        reward,
                        stop: wire.stop,
                        counters: wire.counters,
                        recorded: true,
                        external_terminal: wire.external_terminal.clone(),
                    },
                ));
        }
    }

    // A command-only external agent has no endpoint profile by design, so its
    // trial lives under the fixed `command` run-directory segment
    // (`external_agent::run`). Name that segment as a profile key only when the
    // run recorded a trial under it: plan metadata alone must not manufacture a
    // profile, or an empty run would report a synthetic infrastructure failure
    // for a trial that never existed.
    if plan.profile_ids.is_empty()
        && recorded_profiles.contains(crate::runs::external_agent::COMMAND_PROFILE_ID)
    {
        plan.profile_ids
            .push(crate::runs::external_agent::COMMAND_PROFILE_ID.to_owned());
    }

    // Assemble the reader output: every plan task appears even when no
    // repetition was recorded (a never-run task reads as not_run).
    let mut profile_data = BTreeMap::new();
    for profile_id in &plan.profile_ids {
        let mut tasks = Vec::new();
        for task_id in &plan.task_ids {
            let verdict = eligibility
                .as_ref()
                .and_then(|verdicts| verdicts.get(task_id));
            let mut repetitions: Vec<(u32, RepData)> = profiles
                .get(profile_id)
                .and_then(|tasks| tasks.get(task_id))
                .cloned()
                .unwrap_or_default();
            repetitions.sort_by_key(|(repetition, _)| *repetition);
            // A plan task with no recorded repetition never ran; an
            // ineligible task carries no repetition rows at all.
            if repetitions.is_empty() && verdict.is_none_or(|verdict| verdict.eligible) {
                repetitions.push((
                    0,
                    RepData {
                        repetition: 0,
                        classification: TrialClassification::InfrastructureFailed {
                            cause: aiperf_core::model::agent::stop::InfrastructureCause::EnvironmentOpen,
                            trials: 1,
                        },
                        reward: None,
                        stop: None,
                        counters: None,
                        recorded: false,
                        external_terminal: None,
                    },
                ));
            }
            let repetitions = repetitions
                .into_iter()
                .map(|(_, data)| data)
                .collect::<Vec<_>>();
            tasks.push(TaskData {
                raw_id: task_id.clone(),
                eligible: verdict.map(|verdict| verdict.eligible),
                ineligible_reason: verdict.and_then(|verdict| verdict.reason.clone()),
                repetitions,
            });
        }
        profile_data.insert(profile_id.clone(), ProfileData { tasks });
    }
    let step_capture = if plan.is_suite {
        step_capture::read(run_dir)?
    } else {
        Vec::new()
    };
    Ok(RunData {
        plan,
        profiles: profile_data,
        journal_complete,
        step_capture,
    })
}

/// Hex decoding for the report hash key.
mod hex {
    /// Decodes ASCII hex without slicing untrusted UTF-8 at byte offsets.
    pub fn decode(text: &str) -> Result<Vec<u8>, ()> {
        if !text.len().is_multiple_of(2) {
            return Err(());
        }
        text.as_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| {
                let pair = std::str::from_utf8(pair).map_err(|_| ())?;
                u8::from_str_radix(pair, 16).map_err(|_| ())
            })
            .collect()
    }

    #[test]
    fn report_hash_key_refuses_non_ascii_without_panicking() {
        assert!(decode("€x").is_err());
        assert!(decode("🦀").is_err());
        assert!(decode("a").is_err());
        assert!(decode("gg").is_err());
        assert_eq!(decode("00aAFF").unwrap(), vec![0, 170, 255]);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    #[path = "terminal_readback.rs"]
    mod terminal_readback;
    use super::*;

    mod raw_capture_identity;
    mod schema_versions;

    /// `Value` equality compares finite floats with `f64::eq`, under which
    /// `-0.0 == 0.0`, but the JSON writer renders them "-0.0" and "0.0". The
    /// canonical field string must respect the value's equality class, so
    /// equal values do not invent a field mismatch. Recorded comparability
    /// keys remain an independent gate for scheduled plans.
    #[test]
    fn canonical_string_folds_negative_zero_and_keeps_distinct_values_distinct() {
        assert_eq!(
            canonical_string(&serde_json::json!(-0.0)),
            canonical_string(&serde_json::json!(0.0))
        );
        assert_eq!(canonical_string(&serde_json::json!(-0.0)), "0.0");
        assert_eq!(
            canonical_string(&serde_json::json!({"sampling": {"temperature": -0.0}})),
            canonical_string(&serde_json::json!({"sampling": {"temperature": 0.0}}))
        );
        // Genuinely distinct values still differ: the fold must not become a
        // numeric normalizer that erases a real difference.
        assert_ne!(
            canonical_string(&serde_json::json!(-1.0)),
            canonical_string(&serde_json::json!(1.0))
        );
        assert_ne!(
            canonical_string(&serde_json::json!(0.0)),
            canonical_string(&serde_json::json!(0))
        );
        // An integer above 2^53 stays exact rather than folding through f64.
        let big = u64::MAX;
        assert_ne!(
            canonical_string(&serde_json::json!(big)),
            canonical_string(&serde_json::json!(big as f64))
        );
        assert_eq!(canonical_string(&serde_json::json!(big)), big.to_string());
    }

    #[test]
    fn result_rows_require_repetition_index_without_a_key_alias() {
        let mut value = serde_json::json!({
            "schema": "aiperf.eval.result/1",
            "endpoint_profile_id": "p",
            "task_id": "t",
            "repetition_index": 2,
            "status": "not_run",
        });
        let row: ResultRowWire = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(row.repetition_index, 2);
        let object = value.as_object_mut().unwrap();
        let index = object.remove("repetition_index").unwrap();
        object.insert("repetition".to_owned(), index);
        assert!(serde_json::from_value::<ResultRowWire>(value).is_err());
    }

    #[test]
    fn program_rewards_authenticate_original_witnesses_and_keep_result_presence() {
        use crate::model::wire::step::identity::StepKey;
        use crate::model::wire::step::result::{
            ProgramAggregate, ProgramStepWitness, StepVerificationWitness,
        };
        use crate::model::wire::trial::identity::RepetitionKey;
        use crate::model::wire::trial::identity::TrialKey;
        use crate::model::wire::trial::record::{NoRewardCause, PatchApply, VerifyRecord};
        use crate::model::wire::verifier::RewardDocument;
        use sha2::{Digest, Sha256};
        let verified = |reward: Option<f64>| VerifyRecord::Verified {
            metrics: reward
                .map(|value| BTreeMap::from([("reward".to_owned(), value)]))
                .unwrap_or_default(),
            exit_status: 0,
            apply: PatchApply::InPlace,
            reward_digest: "final-original".to_owned(),
            is_reward_json: true,
        };
        let absent = VerifyRecord::NoReward {
            cause: NoRewardCause::RewardAbsent,
            exit_status: Some(0),
        };
        for (strategy, records, expected, is_present) in [
            (
                "mean",
                vec![verified(Some(2.0)), absent.clone()],
                Some(2.0),
                true,
            ),
            ("final", vec![verified(Some(2.0)), absent], None, false),
            ("mean", vec![verified(None), verified(None)], None, false),
            ("final", vec![verified(None), verified(None)], None, true),
            (
                "mean",
                vec![verified(Some(1.0)), verified(Some(3.0))],
                Some(2.0),
                true,
            ),
        ] {
            let root = tempfile::tempdir().unwrap();
            let key = TrialKey {
                repetition: RepetitionKey {
                    endpoint_profile_id: "p".into(),
                    task_id: "t".into(),
                    repetition_index: 0,
                },
                trial_index: 0,
            };
            let mut program = ProgramAggregate {
                schema: "aiperf.eval.program-aggregate/1".into(),
                trial: key.clone(),
                plan_digest: "a".repeat(64),
                strategy: strategy.into(),
                required_steps: 2,
                settled: true,
                steps: Vec::new(),
                reward: None,
                diagnostic_reward: None,
            };
            let mut rewards = Vec::new();
            for (ordinal, verification) in records.into_iter().enumerate() {
                let relative = key
                    .directory()
                    .join(&format!("verify-{ordinal}"))
                    .unwrap()
                    .join("verification.json")
                    .unwrap();
                let path = root.path().join(relative.as_str());
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                let report = if let VerifyRecord::Verified { metrics, .. } = &verification {
                    rewards.push(Some(RewardDocument::new(metrics.clone()).unwrap()));
                    Some(
                        aiperf_engine::kernel::agent::trajectory::seal_single_blob_store(
                            path.parent().unwrap(),
                            &serde_json::to_vec(&verification).unwrap(),
                        )
                        .unwrap(),
                    )
                } else {
                    rewards.push(None);
                    None
                };
                let step = StepKey {
                    attempt: key.clone(),
                    plan_digest: program.plan_digest.clone(),
                    ordinal: ordinal as u32,
                };
                let witness = StepVerificationWitness {
                    schema: "aiperf.eval.step-verification/1".into(),
                    step: step.clone(),
                    generation: ordinal as u32,
                    stop: None,
                    agent: None,
                    agent_failure: None,
                    reference_solution: None,
                    verification,
                    report,
                    secondary_stage_failures: None,
                    capture: None,
                    teardown_errors: Vec::new(),
                };
                let bytes = serde_json::to_vec(&witness).unwrap();
                std::fs::write(&path, &bytes).unwrap();
                program.steps.push(ProgramStepWitness {
                    step,
                    record: relative,
                    sha256: format!("{:x}", Sha256::digest(&bytes)),
                });
            }
            program.reward = program.select(&rewards).unwrap();
            assert_eq!(
                program.reward.is_some(),
                is_present,
                "empty result presence differs by strategy"
            );
            assert_eq!(
                program
                    .reward
                    .as_ref()
                    .and_then(|reward| reward.metrics.get("reward").copied()),
                expected
            );
            let parent = root.path().join(key.directory().as_str()).join("verify-2");
            std::fs::create_dir(&parent).unwrap();
            let report = aiperf_engine::kernel::agent::trajectory::seal_single_blob_store(
                &parent,
                &serde_json::to_vec(&program).unwrap(),
            )
            .unwrap();
            let path = parent.join("verification.json");
            std::fs::write(
                &path,
                serde_json::to_vec(&serde_json::json!({ "program": program, "report": report }))
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(
                read_program_evidence(root.path(), &path, &key)
                    .unwrap()
                    .reward,
                program.reward
            );
            let first = root.path().join(program.steps[0].record.as_str());
            std::fs::write(&first, b"{}").unwrap();
            assert!(
                read_program_evidence(root.path(), &path, &key).is_err(),
                "a changed constituent cannot authenticate a parent"
            );
        }
    }

    /// A minimal seed-shape run directory on disk: one Harbor task, one
    /// profile, 32 zero bytes of report hash key.
    pub(super) fn write_minimal_plan(run_dir: &Path) {
        let plan = serde_json::json!({
            "schema": crate::capture::run_config::EVAL_SCHEMA_ID,
            "dataset": { "kind": "harbor", "task": "org__repo-1" },
            "endpoint_profiles": { "p": { "type": "chat", "urls": ["http://localhost/v1"], "model": "org/model", "streaming": true, "api_key_env": null } },
            "agent": {},
            "run": { "repetitions": 1 },
            "report_hash_key": "00".repeat(32),
        });
        std::fs::write(
            run_dir.join("plan.json"),
            serde_json::to_vec(&plan).unwrap(),
        )
        .unwrap();
    }

    /// Writes the seed shape's one trial document at its conventional path.
    fn write_seed_trial(run_dir: &Path, document: Value) {
        let trial = run_dir.join("trials/p/org__repo-1/rep-0/trial-0");
        std::fs::create_dir_all(&trial).unwrap();
        std::fs::write(
            trial.join("trial.json"),
            serde_json::to_vec(&document).unwrap(),
        )
        .unwrap();
    }

    /// Runs the real report writer over a fixture and returns profile `p`'s
    /// aggregate, so completeness is asserted on the emitted artifact.
    fn report_profile(run_dir: &Path) -> Value {
        crate::runs::reporting::write_report(run_dir).unwrap();
        let report: Value =
            serde_json::from_slice(&std::fs::read(run_dir.join("report.json")).unwrap()).unwrap();
        report["profiles"]["p"].clone()
    }

    pub(super) fn write_dataset_eval_run_plan(
        run_dir: &Path,
    ) -> crate::runs::scheduler::plan::EvalRunPlanDocument {
        let plan: crate::runs::scheduler::plan::EvalRunPlanDocument = serde_json::from_value(serde_json::json!({
            "schema": "aiperf.eval/1", "kind": "scheduled",
            "config": {
                "schema": "aiperf.eval/1", "dataset": {"kind": "instruction", "instruction": "echo"},
                "endpoint_profiles": {"p": {"urls": ["http://127.0.0.1:1/v1"], "model": "mock", "streaming": true}},
                "agent": {"kind": "native", "preset": "echo", "limits": {"model_calls": 1}},
            },
            "lock_sha256": "aa".repeat(32), "selection_sha256": "bb".repeat(32),
            "tasks": [{"name": "org__repo-1", "ordinal": 0, "harbor_sha256": "cc".repeat(32), "source_digest": "dd".repeat(32), "normalized_package_digest": "ee".repeat(32)}],
            "agent_definition_digest": "ff".repeat(32), "aiperf": "test", "comparability_key": "11".repeat(32), "report_hash_key": "00".repeat(32)
        })).unwrap();
        std::fs::write(
            run_dir.join("plan.json"),
            serde_json::to_vec(&plan).unwrap(),
        )
        .unwrap();
        plan
    }

    /// A scheduled plan carrying the **archival** dataset projection: a
    /// `harbor` dataset that records only its lock and visibility, with no
    /// source bounds and no task list. That is the shape a run directory
    /// imported from an external Harbor run has, and it has no AIPerf journal
    /// by construction.
    ///
    /// Written as raw JSON on purpose: this shape does **not** decode as a
    /// typed `EvalRunPlanDocument` (its `dataset` omits the acquisition
    /// fields), which is exactly why `dataset_metrics` carries an archival
    /// fallback for it. `read_plan` accepts it through
    /// `read_scheduled_plan`'s loose `Value` path.
    pub(crate) fn write_archival_eval_run_plan(run_dir: &Path) {
        let plan = serde_json::json!({
            "schema": "aiperf.eval/1", "kind": "scheduled",
            "config": {
                "schema": "aiperf.eval/1",
                "dataset": {"kind": "harbor", "lock": "fixtures.lock.json", "visibility": "public"},
                "endpoint_profiles": {"p": {"urls": ["http://127.0.0.1:1/v1"], "model": "mock", "streaming": true}},
                "agent": {"kind": "native", "preset": "echo", "limits": {"model_calls": 1}},
                "sandbox": {"verify": "fresh"},
            },
            "lock_sha256": "aa".repeat(32), "selection_sha256": "bb".repeat(32),
            "tasks": [{"name": "org__repo-1", "ordinal": 0, "harbor_sha256": "cc".repeat(32), "source_digest": "dd".repeat(32), "normalized_package_digest": "ee".repeat(32)}],
            "agent_definition_digest": "ff".repeat(32), "aiperf": "test", "comparability_key": "11".repeat(32), "report_hash_key": "00".repeat(32)
        });
        std::fs::write(
            run_dir.join("plan.json"),
            serde_json::to_vec(&plan).unwrap(),
        )
        .unwrap();
    }

    /// The archival plan's one scored trial, shared by reader and aggregate
    /// tests so both exercise the same recorded evidence projection.
    pub(crate) fn write_archival_scored_trial(run_dir: &Path) {
        let trial = run_dir.join("trials/p/org__repo-1/rep-0/trial-0");
        std::fs::create_dir_all(&trial).unwrap();
        std::fs::write(
            trial.join("trial.json"),
            serde_json::to_vec(&serde_json::json!({
                "task_id": "org__repo-1",
                "repetition_index": 0,
                "stop": "submitted",
                "verification": { "kind": "verified", "metrics": { "reward": 1.0 } },
            }))
            .unwrap(),
        )
        .unwrap();
    }

    /// A **current** Harbor suite plan, written through the scheduler's own
    /// typed serializer: its `dataset` carries the three acquisition fields
    /// (`max_source_bytes`, `max_source_entries`, `tasks`) that the archival
    /// projection omits. This is the control the archival detection must not
    /// swallow: a run AIPerf itself scheduled with no journal never opened it
    /// and is incomplete, not "unknown".
    pub(super) fn write_harbor_eval_run_plan(run_dir: &Path) {
        let plan: crate::runs::scheduler::plan::EvalRunPlanDocument = serde_json::from_value(serde_json::json!({
            "schema": "aiperf.eval/1", "kind": "scheduled",
            "config": {
                "schema": "aiperf.eval/1",
                "dataset": {"kind": "harbor", "lock": "fixtures.lock.json", "tasks": ["org__repo-1"]},
                "endpoint_profiles": {"p": {"urls": ["http://127.0.0.1:1/v1"], "model": "mock", "streaming": true}},
                "agent": {"kind": "native", "preset": "echo", "limits": {"model_calls": 1}},
                "sandbox": {"verify": "fresh"},
            },
            "lock_sha256": "aa".repeat(32), "selection_sha256": "bb".repeat(32),
            "tasks": [{"name": "org__repo-1", "ordinal": 0, "harbor_sha256": "cc".repeat(32), "source_digest": "dd".repeat(32), "normalized_package_digest": "ee".repeat(32)}],
            "agent_definition_digest": "ff".repeat(32), "aiperf": "test", "comparability_key": "11".repeat(32), "report_hash_key": "00".repeat(32)
        }))
        .unwrap();
        // Exercise the scheduler's typed field projection, not byte identity:
        // production also records run metadata and uses pretty JSON.
        std::fs::write(
            run_dir.join("plan.json"),
            serde_json::to_vec(&plan).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn no_reward_wire_preserves_null_and_dominant_faults() {
        use crate::model::report::classification::ExclusionReason;
        for cause in ["verifier_timeout", "reward_absent", "reward_invalid"] {
            for exit_status in [None, Some(1)] {
                let wire: VerifyRecordWire = serde_json::from_value(serde_json::json!({
                    "kind": "no_reward", "cause": cause, "exit_status": exit_status,
                }))
                .unwrap();
                assert_eq!(
                    classify_derived(
                        Some(AgentStopReason::Submitted),
                        None,
                        Some(&wire),
                        false,
                        None
                    ),
                    (
                        TrialClassification::Excluded {
                            reason: ExclusionReason::InvalidVerifier
                        },
                        None
                    )
                );
                assert!(matches!(
                    classify_derived(
                        Some(AgentStopReason::SandboxLost),
                        None,
                        Some(&wire),
                        false,
                        None
                    ),
                    (TrialClassification::InfrastructureFailed { .. }, None)
                ));
            }
        }
    }

    #[test]
    fn native_completeness_rejects_missing_middle_journals() {
        use crate::model::wire::journal::{EvalJournalEvent, JOURNAL_SCHEMA};
        use crate::runs::journal::EvalJournalRecord;
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(read_journal_complete(dir.path()).unwrap(), None);
        let plan = write_dataset_eval_run_plan(dir.path());
        for generation in 0..=2 {
            let events = [
                EvalJournalEvent::Opened {
                    schema: JOURNAL_SCHEMA.into(),
                    generation,
                    plan_digest: plan.digest().unwrap(),
                    comparability_key: plan.comparability_key.clone(),
                    aiperf: "test".into(),
                },
                EvalJournalEvent::Closed { complete: true },
            ];
            let bytes = events
                .into_iter()
                .enumerate()
                .flat_map(|(seq, event)| {
                    let mut bytes = serde_json::to_vec(&EvalJournalRecord {
                        seq: seq as u64,
                        at_ns: 0,
                        event,
                    })
                    .unwrap();
                    bytes.push(b'\n');
                    bytes
                })
                .collect::<Vec<_>>();
            let name = if generation == 0 {
                "journal.jsonl".into()
            } else {
                format!("journal.{generation}.jsonl")
            };
            std::fs::write(dir.path().join(name), bytes).unwrap();
        }
        assert_eq!(read_journal_complete(dir.path()).unwrap(), Some(true));
        assert!(read_dataset_rewards(dir.path()).is_ok());
        std::fs::remove_file(dir.path().join("journal.1.jsonl")).unwrap();
        assert!(read_journal_complete(dir.path()).is_err());
        assert!(read_dataset_rewards(dir.path()).is_err());
        std::fs::remove_file(dir.path().join("journal.jsonl")).unwrap();
        assert!(read_journal_complete(dir.path()).is_err());
    }

    #[test]
    fn journal_complete_tolerates_a_torn_final_line_as_incomplete() {
        use crate::model::wire::journal::{EvalJournalEvent, JOURNAL_SCHEMA};
        use crate::runs::journal::EvalJournalRecord;
        let dir = tempfile::tempdir().unwrap();
        let plan = write_dataset_eval_run_plan(dir.path());
        let line = |seq: u64, event| {
            let mut bytes = serde_json::to_vec(&EvalJournalRecord {
                seq,
                at_ns: 0,
                event,
            })
            .unwrap();
            bytes.push(b'\n');
            bytes
        };
        let opened = line(
            0,
            EvalJournalEvent::Opened {
                schema: JOURNAL_SCHEMA.into(),
                generation: 0,
                plan_digest: plan.digest().unwrap(),
                comparability_key: plan.comparability_key.clone(),
                aiperf: "test".into(),
            },
        );
        let closed = line(1, EvalJournalEvent::Closed { complete: true });
        let path = dir.path().join("journal.jsonl");

        // Well-formed: still complete.
        let mut bytes = opened.clone();
        bytes.extend_from_slice(&closed);
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(read_journal_complete(dir.path()).unwrap(), Some(true));

        // Torn final Closed record: the prefix is read, the run is honestly
        // incomplete (not an error, and not "never ran": a journal exists).
        let mut torn = opened.clone();
        torn.extend_from_slice(&closed[..closed.len() / 2]);
        std::fs::write(&path, &torn).unwrap();
        assert_eq!(read_journal_complete(dir.path()).unwrap(), Some(false));

        // Torn bytes after a complete Closed(true) still cannot claim a
        // clean close.
        let mut after = opened;
        after.extend_from_slice(&closed);
        after.extend_from_slice(b"{\"seq\":2,\"at_");
        std::fs::write(&path, &after).unwrap();
        assert_eq!(read_journal_complete(dir.path()).unwrap(), Some(false));

        // A complete malformed line still fails closed.
        let mut bad = line(0, EvalJournalEvent::Closed { complete: true });
        bad.truncate(bad.len() - 2);
        bad.extend_from_slice(b"\n");
        std::fs::write(&path, &bad).unwrap();
        assert!(read_journal_complete(dir.path()).is_err());
    }

    #[test]
    fn read_run_dir_reports_a_torn_journal_tail_as_incomplete() {
        use crate::model::wire::journal::{EvalJournalEvent, JOURNAL_SCHEMA};
        use crate::runs::journal::EvalJournalRecord;
        let line = |seq: u64, event| {
            let mut bytes = serde_json::to_vec(&EvalJournalRecord {
                seq,
                at_ns: 0,
                event,
            })
            .unwrap();
            bytes.push(b'\n');
            bytes
        };
        let opened = line(
            0,
            EvalJournalEvent::Opened {
                schema: JOURNAL_SCHEMA.into(),
                generation: 0,
                plan_digest: "0".repeat(64),
                comparability_key: "key".into(),
                aiperf: "test".into(),
            },
        );
        let closed = line(1, EvalJournalEvent::Closed { complete: true });
        let build = |journal: &[u8]| {
            let dir = tempfile::tempdir().unwrap();
            write_minimal_plan(dir.path());
            let trial = dir.path().join("trials/p/org__repo-1/rep-0/trial-0");
            std::fs::create_dir_all(&trial).unwrap();
            let document = serde_json::json!({
                "task_id": "org__repo-1",
                "repetition_index": 0,
                "stop": "submitted",
                "verification": { "kind": "verified", "metrics": { "reward": 1.0 } },
                "completion": {
                    "schema": "aiperf.eval.terminal-completion/1",
                    "disposition": "completed",
                },
            });
            std::fs::write(
                trial.join("trial.json"),
                serde_json::to_vec(&document).unwrap(),
            )
            .unwrap();
            std::fs::write(dir.path().join("journal.jsonl"), journal).unwrap();
            dir
        };

        let mut whole = opened.clone();
        whole.extend_from_slice(&closed);
        let dir = build(&whole);
        let run = read_run_dir(dir.path()).unwrap();
        assert_eq!(run.journal_complete, Some(true));

        let mut torn = opened;
        torn.extend_from_slice(&closed[..closed.len() / 2]);
        let dir = build(&torn);
        let run = read_run_dir(dir.path()).unwrap();
        assert_eq!(run.journal_complete, Some(false));
        // The affected trial is neither dropped nor reclassified.
        let data = &run.profiles["p"].tasks[0].repetitions[0];
        assert_eq!(data.reward, Some(1.0));
    }

    /// A suite plan writes `plan.json` before it opens `journal.jsonl`, so a
    /// suite run directory carrying a scheduled plan and no journal at all
    /// never reached its `Opened` record: it must report incomplete, never
    /// `unknown` (which is distinct from a recorded incomplete close). The seed
    /// (single-trial) shape has no suite journal by construction, so it uses
    /// its recorded `trial.json` lifecycle instead; this refuses nothing
    /// that runs today.
    #[test]
    fn a_suite_plan_without_a_journal_reports_incomplete() {
        let dir = tempfile::tempdir().unwrap();
        write_dataset_eval_run_plan(dir.path());
        let trial = dir.path().join("trials/p/org__repo-1/rep-0/trial-0");
        std::fs::create_dir_all(&trial).unwrap();
        std::fs::write(
            trial.join("trial.json"),
            serde_json::to_vec(&serde_json::json!({
                "task_id": "org__repo-1",
                "repetition_index": 0,
                "stop": "submitted",
                "verification": { "kind": "verified", "metrics": { "reward": 1.0 } },
            }))
            .unwrap(),
        )
        .unwrap();
        assert!(!dir.path().join("journal.jsonl").exists());
        // A stray seed-shaped record cannot supply the suite's missing close.
        let path = trial.join("trial.json");
        let mut document = read_json_artifact(&path, MAX_TRIAL_JSON_BYTES).unwrap();
        document["completion"] = serde_json::json!({
            "schema": "aiperf.eval.terminal-completion/1", "disposition": "completed"
        });
        std::fs::write(path, serde_json::to_vec(&document).unwrap()).unwrap();

        let run = read_run_dir(dir.path()).unwrap();
        assert!(run.plan.is_suite, "the fixture is a scheduled suite plan");
        assert!(
            !run.plan.has_archival_dataset_projection,
            "a current-Harbor suite is never archival"
        );
        assert_eq!(
            run.journal_complete,
            Some(false),
            "a suite that never opened its journal is not complete"
        );
        // The scoping control for the archival projection: a current suite
        // with no journal is `Some(false)`, never archival, so it can never be
        // misread as complete.
        let profile = report_profile(dir.path());
        assert_eq!(profile["complete"], serde_json::json!(false));
        assert_eq!(profile["completion"], serde_json::json!("incomplete"));
        // The trial it did record is still read, not discarded.
        assert_eq!(run.profiles["p"].tasks[0].repetitions[0].reward, Some(1.0));
    }

    /// The seed (single-trial) route has no suite journal, but its
    /// `trial.json` is a lifecycle record written at the run's terminal step.
    /// A run with no recorded trial never reached that step and did not close:
    /// it must not default to complete.
    #[test]
    fn a_seed_plan_without_a_recorded_trial_never_reads_complete() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_plan(dir.path());
        let run = read_run_dir(dir.path()).unwrap();
        assert!(!run.plan.is_suite);
        assert_eq!(
            run.journal_complete,
            Some(false),
            "a seed run with no recorded trial never reached its terminal write"
        );
        assert!(
            !report_profile(dir.path())["complete"].as_bool().unwrap(),
            "a seed run with no lifecycle evidence must not read complete"
        );
    }

    /// The companion half: a seed run that *did* record a finished trial must
    /// still read complete. Flipping the default to `false` without recording
    /// the disposition would turn every ordinary `aiperf eval run` report red.
    /// The writer records the explicit `completed` disposition, which is the
    /// positive completion marker.
    #[test]
    fn a_finished_seed_run_reads_complete() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_plan(dir.path());
        write_seed_trial(
            dir.path(),
            serde_json::json!({
                "task_id": "org__repo-1",
                "repetition_index": 0,
                "stop": "submitted",
                "verification": { "kind": "verified", "metrics": { "reward": 1.0 } },
                "completion": {
                    "schema": "aiperf.eval.terminal-completion/1",
                    "disposition": "completed",
                },
            }),
        );
        let run = read_run_dir(dir.path()).unwrap();
        assert_eq!(run.journal_complete, Some(true));
        let profile = report_profile(dir.path());
        assert_eq!(profile["complete"], serde_json::json!(true));
        assert_eq!(profile["completion"], serde_json::json!("complete"));
    }

    /// Cancellation always records `not_run`, so on a markerless record a settled
    /// verification terminal is positive completion evidence, not a guess based
    /// on the agent stop. Re-reporting must preserve those verdicts.
    #[test]
    fn markerless_seed_verification_terminals_preserve_completion() {
        for verification in [
            serde_json::json!({ "kind": "verified", "metrics": { "reward": 1.0 } }),
            serde_json::json!({ "kind": "patch_apply_failed" }),
            serde_json::json!({ "kind": "patch_too_large", "bytes": 100 }),
            serde_json::json!({ "kind": "no_reward", "cause": "reward_absent", "exit_status": 0 }),
        ] {
            let dir = tempfile::tempdir().unwrap();
            write_minimal_plan(dir.path());
            write_seed_trial(
                dir.path(),
                serde_json::json!({
                    "task_id": "org__repo-1",
                    "repetition_index": 0,
                    "stop": "submitted",
                    "verification": verification,
                }),
            );
            assert_eq!(
                read_run_dir(dir.path()).unwrap().journal_complete,
                Some(true)
            );
            let profile = report_profile(dir.path());
            assert_eq!(profile["complete"], serde_json::json!(true));
            assert_eq!(profile["completion"], serde_json::json!("complete"));
        }
    }

    #[test]
    fn interrupted_program_without_a_journal_is_excluded_and_incomplete() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_plan(dir.path());
        write_seed_trial(
            dir.path(),
            serde_json::json!({
                "task_id": "org__repo-1",
                "repetition_index": 0,
                "stop": "submitted",
                "verification": { "kind": "not_run" },
                "program_interrupted": true,
                "reward": null,
            }),
        );
        assert!(!dir.path().join("journal.jsonl").exists());
        let run = read_run_dir(dir.path()).unwrap();
        assert_eq!(run.journal_complete, Some(false));
        assert_eq!(
            run.profiles["p"].tasks[0].repetitions[0].classification,
            TrialClassification::Excluded {
                reason: ExclusionReason::Cancelled,
            },
        );
        let profile = report_profile(dir.path());
        assert_eq!(profile["complete"], serde_json::json!(false));
        assert_eq!(profile["completion"], serde_json::json!("incomplete"));
        assert_eq!(profile["excluded"], serde_json::json!(1));
        assert_eq!(profile["unscored"], serde_json::json!(0));
    }

    #[test]
    fn lifecycle_combination_preserves_unknown_and_incomplete() {
        for (left, right, expected) in [
            (None, None, None),
            (None, Some(true), None),
            (Some(true), None, None),
            (None, Some(false), Some(false)),
            (Some(false), None, Some(false)),
            (Some(true), Some(true), Some(true)),
            (Some(true), Some(false), Some(false)),
            (Some(false), Some(true), Some(false)),
            (Some(false), Some(false), Some(false)),
        ] {
            assert_eq!(combine_completion(left, right), expected);
        }
    }

    /// An ordinary Agent whose allowance expires before activation records
    /// `verification: not_run` with no native stop. That is not an
    /// interruption: the writer records `completed`, so the run stays
    /// complete. This is the case the rejected heuristic
    /// (`not_run` without a native stop implies cancellation) would have
    /// broken.
    #[test]
    fn an_expired_allowance_seed_run_stays_complete() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_plan(dir.path());
        write_seed_trial(
            dir.path(),
            serde_json::json!({
                "task_id": "org__repo-1",
                "repetition_index": 0,
                "verification": { "kind": "not_run" },
                "completion": {
                    "schema": "aiperf.eval.terminal-completion/1",
                    "disposition": "completed",
                },
            }),
        );
        let run = read_run_dir(dir.path()).unwrap();
        assert_eq!(
            run.journal_complete,
            Some(true),
            "an expired allowance is not an operator interruption"
        );
    }

    /// Cancellation during native singleton verification retains the earlier
    /// agent stop (`submitted`) and rewrites the verification terminal to
    /// `not_run`. The writer records the interruption as an explicit
    /// `interrupted` disposition; the run must not read complete. This is the
    /// third cancellation path (seed/single-trial and archival were the
    /// first two).
    #[test]
    fn a_verification_cancellation_with_an_interrupted_disposition_reads_incomplete() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_plan(dir.path());
        write_seed_trial(
            dir.path(),
            serde_json::json!({
                "task_id": "org__repo-1",
                "repetition_index": 0,
                "stop": "submitted",
                "verification": { "kind": "not_run" },
                "completion": {
                    "schema": "aiperf.eval.terminal-completion/1",
                    "disposition": "interrupted",
                },
            }),
        );
        let run = read_run_dir(dir.path()).unwrap();
        assert_eq!(
            run.journal_complete,
            Some(false),
            "a verification cancellation did not close cleanly"
        );
        let profile = report_profile(dir.path());
        assert_eq!(profile["complete"], serde_json::json!(false));
        assert_eq!(profile["completion"], serde_json::json!("incomplete"));
    }

    /// An artifact with `stop: submitted` beside
    /// `verification: not_run` with no recorded disposition. It is
    /// indistinguishable from a finished-but-unverifiable trial, so it
    /// carries no positive completion marker and must remain unknown.
    #[test]
    fn a_markerless_not_run_seed_reads_unknown() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_plan(dir.path());
        write_seed_trial(
            dir.path(),
            serde_json::json!({
                "task_id": "org__repo-1",
                "repetition_index": 0,
                "stop": "submitted",
                "verification": { "kind": "not_run" },
            }),
        );
        let run = read_run_dir(dir.path()).unwrap();
        assert_eq!(
            run.journal_complete, None,
            "markerless not_run proves neither completion nor interruption"
        );
        let profile = report_profile(dir.path());
        assert_eq!(profile["complete"], serde_json::json!(false));
        assert_eq!(profile["completion"], serde_json::json!("unknown"));
        let markdown = std::fs::read_to_string(dir.path().join("report.md")).unwrap();
        assert!(markdown.contains("complete: false (completion unknown)"));
    }

    /// An identity-only document records no terminal fact at all. It is not
    /// evidence that the trial finished, so it must not read complete.
    #[test]
    fn an_identity_only_seed_trial_never_reads_complete() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_plan(dir.path());
        write_seed_trial(
            dir.path(),
            serde_json::json!({
                "task_id": "org__repo-1",
                "repetition_index": 0,
            }),
        );
        let run = read_run_dir(dir.path()).unwrap();
        assert_eq!(
            run.journal_complete, None,
            "an identity-only trial establishes neither lifecycle outcome"
        );
        assert_eq!(
            report_profile(dir.path())["complete"],
            serde_json::json!(false)
        );
    }

    /// A cancelled seed run records `stop: cancelled`; the run did not close
    /// cleanly, so it must not report complete.
    #[test]
    fn a_cancelled_seed_run_reads_incomplete() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_plan(dir.path());
        write_seed_trial(
            dir.path(),
            serde_json::json!({
                "task_id": "org__repo-1",
                "repetition_index": 0,
                "stop": { "cancelled": { "source": "operator" } },
                "verification": { "kind": "not_run" },
                "completion": {
                    "schema": "aiperf.eval.terminal-completion/1",
                    "disposition": "interrupted",
                },
            }),
        );
        let run = read_run_dir(dir.path()).unwrap();
        assert_eq!(
            run.journal_complete,
            Some(false),
            "an operator-cancelled seed trial did not close cleanly"
        );
        let profile = report_profile(dir.path());
        assert_eq!(profile["complete"], serde_json::json!(false));
        assert_eq!(profile["completion"], serde_json::json!("incomplete"));
    }

    /// An external seed run records no agent stop on cancellation; a
    /// markerless document carries the interruption only in
    /// `external_agent.termination` (current writers also record a
    /// `completion` disposition). The run must still read incomplete.
    #[test]
    fn a_cancelled_external_seed_run_reads_incomplete() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_plan(dir.path());
        write_seed_trial(
            dir.path(),
            serde_json::json!({
                "task_id": "org__repo-1",
                "repetition_index": 0,
                "verification": { "kind": "not_run" },
                "external_agent": {
                    "termination": { "kind": "cancelled", "source": "operator" }
                },
                "completion": {
                    "schema": "aiperf.eval.terminal-completion/1",
                    "disposition": "interrupted",
                },
            }),
        );
        let run = read_run_dir(dir.path()).unwrap();
        assert_eq!(run.journal_complete, Some(false));
        assert_eq!(
            report_profile(dir.path())["complete"],
            serde_json::json!(false)
        );
    }

    /// A markerless pre-completion document records only the
    /// native `stop: cancelled` limb. With `verification: not_run` and no
    /// completion marker, only that limb can prove interruption; removing it
    /// would leave the trial `unknown`, not `incomplete`.
    #[test]
    fn a_markerless_cancelled_seed_run_reads_incomplete() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_plan(dir.path());
        write_seed_trial(
            dir.path(),
            serde_json::json!({
                "task_id": "org__repo-1",
                "repetition_index": 0,
                "stop": { "cancelled": { "source": "operator" } },
                "verification": { "kind": "not_run" },
            }),
        );
        let run = read_run_dir(dir.path()).unwrap();
        assert_eq!(
            run.journal_complete,
            Some(false),
            "the markerless native cancellation limb must prove interruption"
        );
        let profile = report_profile(dir.path());
        assert_eq!(profile["complete"], serde_json::json!(false));
        assert_eq!(profile["completion"], serde_json::json!("incomplete"));
    }

    /// A markerless pre-completion document records only the
    /// external-agent `termination: cancelled` limb. With `verification:
    /// not_run` and no completion marker, only that limb can prove
    /// interruption; removing it would leave the trial `unknown`, not
    /// `incomplete`.
    #[test]
    fn a_markerless_cancelled_external_seed_run_reads_incomplete() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_plan(dir.path());
        write_seed_trial(
            dir.path(),
            serde_json::json!({
                "task_id": "org__repo-1",
                "repetition_index": 0,
                "verification": { "kind": "not_run" },
                "external_agent": {
                    "termination": { "kind": "cancelled", "source": "operator" }
                },
            }),
        );
        let run = read_run_dir(dir.path()).unwrap();
        assert_eq!(
            run.journal_complete,
            Some(false),
            "the markerless external termination limb must prove interruption"
        );
        let profile = report_profile(dir.path());
        assert_eq!(profile["complete"], serde_json::json!(false));
        assert_eq!(profile["completion"], serde_json::json!("incomplete"));
    }

    /// The report reader must apply the live reader's completion/verification
    /// consistency rule: a self-consistent-but-inaccurate closure that the
    /// live view refuses must not be read as a cancellation here.
    #[test]
    fn a_terminal_closure_contradicting_its_verification_is_refused() {
        for (disposition, verification) in [
            (
                "interrupted",
                serde_json::json!({ "kind": "verified", "metrics": { "reward": 1.0 } }),
            ),
            (
                "completed",
                serde_json::json!({ "kind": "failed", "stage": "verify" }),
            ),
            (
                "infrastructure_failed",
                serde_json::json!({ "kind": "verified", "metrics": { "reward": 1.0 } }),
            ),
        ] {
            let dir = tempfile::tempdir().unwrap();
            write_minimal_plan(dir.path());
            write_seed_trial(
                dir.path(),
                serde_json::json!({
                    "task_id": "org__repo-1",
                    "repetition_index": 0,
                    "verification": verification,
                    "completion": {
                        "schema": "aiperf.eval.terminal-completion/1",
                        "disposition": disposition,
                    },
                }),
            );
            assert!(
                read_run_dir(dir.path()).is_err(),
                "a `{disposition}` disposition contradicting its verification must be refused"
            );
        }

        // The consistent closures the live reader accepts stay accepted.
        for (disposition, verification) in [
            (
                "completed",
                serde_json::json!({ "kind": "verified", "metrics": { "reward": 1.0 } }),
            ),
            ("interrupted", serde_json::json!({ "kind": "not_run" })),
            (
                "infrastructure_failed",
                serde_json::json!({ "kind": "failed", "stage": "verify" }),
            ),
        ] {
            let dir = tempfile::tempdir().unwrap();
            write_minimal_plan(dir.path());
            write_seed_trial(
                dir.path(),
                serde_json::json!({
                    "task_id": "org__repo-1",
                    "repetition_index": 0,
                    "verification": verification,
                    "completion": {
                        "schema": "aiperf.eval.terminal-completion/1",
                        "disposition": disposition,
                    },
                }),
            );
            assert!(
                read_run_dir(dir.path()).is_ok(),
                "a consistent `{disposition}` closure must be accepted"
            );
        }
    }

    /// The seed/single-trial writer records its closure disposition in
    /// `trial.json` (`aiperf.eval.terminal-completion/1`). An
    /// operator-interrupted seed run also records `verification: not_run`, so
    /// without reading the disposition the trial read as valid-but-unscored
    /// evidence (whose contract requires a finished agent) and the run-level
    /// `complete` defaulted to `true`. The disposition is the cancellation
    /// fact the verification terminal cannot express.
    #[test]
    fn interrupted_seed_closure_is_excluded_and_incomplete() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_plan(dir.path());
        let trial = dir.path().join("trials/p/org__repo-1/rep-0/trial-0");
        std::fs::create_dir_all(&trial).unwrap();
        std::fs::write(
            trial.join("trial.json"),
            serde_json::to_vec(&serde_json::json!({
                "task_id": "org__repo-1",
                "repetition_index": 0,
                // No agent outcome: the cancellation landed before the agent
                // stage settled, which must not read
                // as `unscored/no_verifier_input`.
                "verification": { "kind": "not_run" },
                "completion": {
                    "schema": "aiperf.eval.terminal-completion/1",
                    "disposition": "interrupted"
                }
            }))
            .unwrap(),
        )
        .unwrap();
        let run = read_run_dir(dir.path()).unwrap();
        assert_eq!(
            run.journal_complete,
            Some(false),
            "an interrupted seed run is not complete"
        );
        assert_eq!(
            run.profiles["p"].tasks[0].repetitions[0].classification,
            TrialClassification::Excluded {
                reason: ExclusionReason::Cancelled,
            },
            "an interrupted closure is the operator cancellation it records"
        );

        crate::runs::reporting::write_report(dir.path()).unwrap();
        let report: Value =
            serde_json::from_slice(&std::fs::read(dir.path().join("report.json")).unwrap())
                .unwrap();
        let profile = &report["profiles"]["p"];
        assert_eq!(
            profile["complete"],
            serde_json::json!(false),
            "an interrupted run is not complete: {profile}"
        );
        assert_eq!(profile["excluded"], serde_json::json!(1));
        assert_eq!(profile["unscored"], serde_json::json!(0));
    }

    /// A post-settlement interruption must not erase a fault already recorded
    /// by the agent. A retained submitted stop still becomes cancellation.
    #[test]
    fn interrupted_seed_writer_preserves_stop_fault_attribution() {
        use crate::model::wire::trial::clock::{TrialClock, TrialClockDomain};
        use aiperf_core::model::agent::stop::{HarnessFaultCode, InfrastructureCause};

        for (stop, expected, infrastructure, harness) in [
            (
                AgentStopReason::Submitted,
                TrialClassification::Excluded {
                    reason: ExclusionReason::Cancelled,
                },
                0,
                0,
            ),
            (
                AgentStopReason::SandboxLost,
                TrialClassification::InfrastructureFailed {
                    cause: InfrastructureCause::ContainerLost,
                    trials: 1,
                },
                1,
                0,
            ),
            (
                AgentStopReason::HarnessFault {
                    code: HarnessFaultCode::RetireAccounting,
                },
                TrialClassification::HarnessFault {
                    code: HarnessFaultCode::RetireAccounting,
                },
                0,
                1,
            ),
            (
                AgentStopReason::HarnessFault {
                    code: HarnessFaultCode::TrajectoryWrite,
                },
                TrialClassification::InfrastructureFailed {
                    cause: InfrastructureCause::TrajectoryStorage,
                    trials: 1,
                },
                1,
                0,
            ),
        ] {
            let dir = tempfile::tempdir().unwrap();
            write_minimal_plan(dir.path());
            let trial = dir.path().join("trials/p/org__repo-1/rep-0/trial-0");
            std::fs::create_dir_all(&trial).unwrap();
            let outcome = AgentOutcome {
                stop,
                ledger: Default::default(),
                counters: AgentCounters::default(),
                trajectory: None,
                submit_call: None,
                child_fault: None,
            };
            let fields = serde_json::Map::from_iter([
                (
                    "verification".into(),
                    serde_json::json!({"kind": "not_run"}),
                ),
                (
                    "completion".into(),
                    serde_json::json!({
                        "schema": "aiperf.eval.terminal-completion/1",
                        "disposition": "interrupted",
                    }),
                ),
            ]);
            crate::runs::run_plan::write_trial_json(
                &trial,
                "org__repo-1",
                Some(&outcome),
                &TrialClock {
                    domain: TrialClockDomain::Virtual,
                    utc_anchor: None,
                },
                fields,
            )
            .unwrap();
            let run = read_run_dir(dir.path()).unwrap();
            assert_eq!(
                run.profiles["p"].tasks[0].repetitions[0].classification,
                expected
            );
            assert_eq!(run.journal_complete, Some(false));
            crate::runs::reporting::write_report(dir.path()).unwrap();
            let report: Value =
                serde_json::from_slice(&std::fs::read(dir.path().join("report.json")).unwrap())
                    .unwrap();
            let profile = &report["profiles"]["p"];
            assert_eq!(profile["complete"], false);
            assert_eq!(profile["infrastructure_failed"], infrastructure);
            assert_eq!(profile["harness_faults"], harness);
            assert_eq!(
                profile["excluded"],
                if infrastructure == 0 && harness == 0 {
                    1
                } else {
                    0
                }
            );
        }
    }

    /// The other direction: a genuinely completed seed run still reports
    /// complete. The new verdict must not turn every ordinary run red.
    #[test]
    fn completed_seed_closure_still_reports_complete() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_plan(dir.path());
        let trial = dir.path().join("trials/p/org__repo-1/rep-0/trial-0");
        std::fs::create_dir_all(&trial).unwrap();
        std::fs::write(
            trial.join("trial.json"),
            serde_json::to_vec(&serde_json::json!({
                "task_id": "org__repo-1",
                "repetition_index": 0,
                "stop": "submitted",
                "verification": { "kind": "verified", "metrics": { "reward": 1.0 } },
                "completion": {
                    "schema": "aiperf.eval.terminal-completion/1",
                    "disposition": "completed"
                }
            }))
            .unwrap(),
        )
        .unwrap();
        let run = read_run_dir(dir.path()).unwrap();
        assert_eq!(run.journal_complete, Some(true));
        crate::runs::reporting::write_report(dir.path()).unwrap();
        let report: Value =
            serde_json::from_slice(&std::fs::read(dir.path().join("report.json")).unwrap())
                .unwrap();
        let profile = &report["profiles"]["p"];
        assert_eq!(
            profile["complete"],
            serde_json::json!(true),
            "a completed run stays complete: {profile}"
        );
        assert_eq!(profile["passed"], serde_json::json!(1));
    }

    /// An unknown completion schema is refused, never read as a disposition.
    #[test]
    fn an_unknown_completion_schema_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_plan(dir.path());
        let trial = dir.path().join("trials/p/org__repo-1/rep-0/trial-0");
        std::fs::create_dir_all(&trial).unwrap();
        std::fs::write(
            trial.join("trial.json"),
            serde_json::to_vec(&serde_json::json!({
                "task_id": "org__repo-1",
                "repetition_index": 0,
                "verification": { "kind": "not_run" },
                "completion": {
                    "schema": "aiperf.eval.terminal-completion/9",
                    "disposition": "completed"
                }
            }))
            .unwrap(),
        )
        .unwrap();
        assert!(read_run_dir(dir.path()).is_err());
    }

    /// The third shape: an **archival** scheduled plan. Its configuration
    /// carries only the lock and visibility — no source bounds and no task
    /// list — which is how a run directory imported from an external Harbor
    /// run records itself. Such a plan has no AIPerf journal by construction,
    /// so a missing journal is expected there and is *inapplicable*, not
    /// unknown: the reader keeps `None`, and the report bridge
    /// projects it to an affirmative close so the archival run reads
    /// complete. `dataset_metrics`' own archival fixture asserts the same
    /// reader contract (the aiperf crate's dataset-metrics tests,
    /// `archival_reporting_does_not_require_or_publish_dataset_aggregates`).
    ///
    /// The scoping control is `a_suite_plan_without_a_journal_reports_incomplete`:
    /// a current-Harbor suite with no journal is `Some(false)`, never
    /// archival, so it can never be misread as complete.
    #[test]
    fn an_archival_plan_without_a_journal_reads_complete() {
        let dir = tempfile::tempdir().unwrap();
        write_archival_eval_run_plan(dir.path());
        write_archival_scored_trial(dir.path());
        assert!(!dir.path().join("journal.jsonl").exists());

        let run = read_run_dir(dir.path()).unwrap();
        assert!(
            run.plan.is_suite,
            "the archival fixture is a scheduled plan"
        );
        assert!(
            run.plan.has_archival_dataset_projection,
            "the fixture carries the archival dataset projection"
        );
        assert_eq!(
            run.journal_complete, None,
            "an imported archival run has no journal by construction, so its \
             completeness is inapplicable at the reader, not false"
        );
        let profile = report_profile(dir.path());
        assert_eq!(
            profile["complete"],
            serde_json::json!(true),
            "an archival plan's missing journal is inapplicable, not unknown"
        );
        assert_eq!(
            profile["completion"],
            serde_json::json!("complete"),
            "archival completeness is inapplicable, so it reads complete"
        );
    }

    /// The archival decision is scoped to the archival projection, not
    /// to "a suite plan with a Harbor dataset". A **current** Harbor suite plan
    /// — written through the scheduler's typed serializer, so its `dataset`
    /// carries `max_source_bytes`, `max_source_entries` and `tasks` — that
    /// never opened a journal is incomplete, exactly like any other suite. If
    /// the detection ever widened to `dataset.kind == "harbor"`, every crashed
    /// current Harbor suite would silently report `complete: true` again.
    #[test]
    fn a_current_harbor_suite_plan_without_a_journal_is_not_archival() {
        let dir = tempfile::tempdir().unwrap();
        write_harbor_eval_run_plan(dir.path());
        assert!(!dir.path().join("journal.jsonl").exists());

        let run = read_run_dir(dir.path()).unwrap();
        assert!(run.plan.is_suite, "the fixture is a scheduled plan");
        assert!(
            !run.plan.has_archival_dataset_projection,
            "a plan carrying the acquisition fields is not the archival shape"
        );
        assert_eq!(
            run.journal_complete,
            Some(false),
            "a current suite that never opened its journal is incomplete, not unknown"
        );
    }

    /// A command-only external agent has no endpoint profile, so its trial
    /// lives under the fixed `command` segment. The report must still account
    /// for that trial: `seed_task_ids` must return the task for a local/Git
    /// package, so a run whose `trial.json` records `reward: 1.0` reports it
    /// under a profile rather than as `profiles: {}`.
    #[test]
    fn command_only_local_run_reports_its_trial_under_the_command_profile() {
        let dir = tempfile::tempdir().unwrap();
        let plan = serde_json::json!({
            "schema": crate::capture::run_config::EVAL_SCHEMA_ID,
            "dataset": { "kind": "local", "path": "./task", "task": "write-result" },
            "endpoint_profiles": {},
            "agent": {
                "kind": "external",
                "command": ["/bin/sh", "-c", "true"],
                "model_binding": null,
            },
            "run": { "repetitions": 1 },
            "report_hash_key": "00".repeat(32),
        });
        std::fs::write(
            dir.path().join("plan.json"),
            serde_json::to_vec(&plan).unwrap(),
        )
        .unwrap();
        let trial = dir.path().join("trials/command/write-result/rep-0/trial-0");
        std::fs::create_dir_all(&trial).unwrap();
        std::fs::write(
            trial.join("trial.json"),
            serde_json::to_vec(&serde_json::json!({
                "task_id": "write-result",
                "repetition_index": 0,
                "stop": "submitted",
                "verification": { "kind": "verified", "metrics": { "reward": 1.0 } },
            }))
            .unwrap(),
        )
        .unwrap();

        let run = read_run_dir(dir.path()).unwrap();
        let profile = run
            .profiles
            .get(crate::runs::external_agent::COMMAND_PROFILE_ID)
            .expect("a command-only run's report must name its trial");
        assert_eq!(profile.tasks.len(), 1);
        assert_eq!(profile.tasks[0].raw_id, "write-result");
        assert_eq!(profile.tasks[0].repetitions.len(), 1);
        assert_eq!(profile.tasks[0].repetitions[0].reward, Some(1.0));
    }

    /// The empty-run invariant: a run that recorded no trial reports no
    /// profile. The same command-only plan as the positive test, but without
    /// its `trials/` tree, must not acquire a synthetic `command` profile from
    /// plan metadata alone — that profile would assert an infrastructure
    /// failure for a trial the run never attempted.
    #[test]
    fn empty_command_only_run_reports_no_profile() {
        let dir = tempfile::tempdir().unwrap();
        let plan = serde_json::json!({
            "schema": crate::capture::run_config::EVAL_SCHEMA_ID,
            "dataset": { "kind": "local", "path": "./task", "task": "write-result" },
            "endpoint_profiles": {},
            "agent": {
                "kind": "external",
                "command": ["/bin/sh", "-c", "true"],
                "model_binding": null,
            },
            "run": { "repetitions": 1 },
            "report_hash_key": "00".repeat(32),
        });
        std::fs::write(
            dir.path().join("plan.json"),
            serde_json::to_vec(&plan).unwrap(),
        )
        .unwrap();

        let run = read_run_dir(dir.path()).unwrap();
        assert!(
            run.plan.profile_ids.is_empty(),
            "an empty run must not infer a profile from plan metadata: {:?}",
            run.plan.profile_ids
        );
        assert!(
            run.profiles.is_empty(),
            "an empty run must report no profile, got: {:?}",
            run.profiles.keys().collect::<Vec<_>>()
        );
    }

    #[test]
    fn dataset_rewards_keep_profiles_without_finished_repetitions() {
        use crate::model::wire::journal::EvalJournalEvent;
        use crate::runs::journal::EvalJournalRecord;
        let dir = tempfile::tempdir().unwrap();
        let plan = write_dataset_eval_run_plan(dir.path());
        assert!(
            read_dataset_rewards(dir.path()).is_err(),
            "missing suite journal must fail"
        );
        let opened = EvalJournalRecord {
            seq: 0,
            at_ns: 0,
            event: EvalJournalEvent::Opened {
                schema: crate::model::wire::journal::JOURNAL_SCHEMA.into(),
                generation: 0,
                plan_digest: plan.digest().unwrap(),
                comparability_key: plan.comparability_key,
                aiperf: "test".into(),
            },
        };
        let mut bytes = serde_json::to_vec(&opened).unwrap();
        bytes.push(b'\n');
        std::fs::write(dir.path().join("journal.jsonl"), bytes).unwrap();
        assert_eq!(
            read_dataset_rewards(dir.path()).unwrap().profiles,
            BTreeMap::from([("p".to_owned(), Vec::new())])
        );
        for (field, bad) in [
            ("plan_digest", serde_json::json!("wrong")),
            ("generation", serde_json::json!(1)),
        ] {
            let mut value = serde_json::to_value(&opened).unwrap();
            value["event"][field] = bad;
            let mut bytes = serde_json::to_vec(&value).unwrap();
            bytes.push(b'\n');
            std::fs::write(dir.path().join("journal.jsonl"), bytes).unwrap();
            assert!(
                read_dataset_rewards(dir.path()).is_err(),
                "wrong {field} must fail"
            );
        }
        std::fs::write(dir.path().join("journal.jsonl"), []).unwrap();
        assert!(
            read_dataset_rewards(dir.path()).is_err(),
            "empty suite journal must fail"
        );
    }

    #[test]
    fn dataset_rewards_follow_selected_journal_records_and_completion_order() {
        use crate::model::wire::journal::EvalJournalEvent;
        use crate::model::wire::trial::identity::RepetitionKey;
        use crate::model::wire::trial::identity::RunRelativePath;
        use crate::model::wire::trial::identity::TrialKey;
        use crate::runs::journal::EvalJournalRecord;

        let dir = tempfile::tempdir().unwrap();
        let plan = write_dataset_eval_run_plan(dir.path());
        let plan_path = dir.path().join("plan.json");
        let mut value = serde_json::to_value(&plan).unwrap();
        value["config"]["run"] = serde_json::json!({"repetitions": 2});
        value["config"]["endpoint_profiles"]["q"] =
            value["config"]["endpoint_profiles"]["p"].clone();
        let plan: crate::runs::scheduler::plan::EvalRunPlanDocument =
            serde_json::from_value(value).unwrap();
        std::fs::write(plan_path, serde_json::to_vec(&plan).unwrap()).unwrap();
        let finished = |repetition, record: &str, classification| EvalJournalEvent::TrialFinished {
            key: TrialKey {
                repetition: RepetitionKey {
                    endpoint_profile_id: "p".into(),
                    task_id: "org__repo-1".into(),
                    repetition_index: repetition,
                },
                trial_index: 0,
            },
            classification,
            reward: None,
            record: RunRelativePath::new(record).unwrap(),
            trajectory_sha256: None,
            stop: None,
            frozen_patch: false,
            session_retire_errors: 0,
        };
        let scored = TrialClassification::Scored {
            passed: false,
            authority: Authority::AiperfVerified,
        };
        let first = "trials/first/verify-0/verification.json";
        let second = "trials/second/verify-0/verification.json";
        let orphan = "trials/first/verify-99/verification.json";
        for (path, reward, repetition, generation) in [
            (first, 3.0, 0, 0),
            (second, 7.0, 1, 0),
            (orphan, 99.0, 0, 99),
        ] {
            let path = dir.path().join(path);
            let directory = path.parent().unwrap();
            std::fs::create_dir_all(directory).unwrap();
            let verification = serde_json::json!({"kind": "verified", "metrics": {"reward": reward, "auxiliary": reward + 1.0}});
            let report = aiperf_engine::kernel::agent::trajectory::seal_single_blob_store(
                directory,
                &serde_json::to_vec(&verification).unwrap(),
            )
            .unwrap();
            std::fs::write(path, serde_json::to_vec(&serde_json::json!({
                "key": {"repetition": {"endpoint_profile_id": "p", "task_id": "org__repo-1", "repetition_index": repetition}, "trial_index": 0},
                "generation": generation, "classification": scored, "report": report, "verification": verification,
            })).unwrap()).unwrap();
        }
        let events = [
            EvalJournalEvent::Opened {
                schema: crate::model::wire::journal::JOURNAL_SCHEMA.into(),
                generation: 0,
                plan_digest: plan.digest().unwrap(),
                comparability_key: plan.comparability_key.clone(),
                aiperf: "test".into(),
            },
            finished(1, second, scored),
            finished(0, first, scored),
            EvalJournalEvent::Closed { complete: true },
        ];
        let bytes = events
            .into_iter()
            .enumerate()
            .flat_map(|(seq, event)| {
                let mut bytes = serde_json::to_vec(&EvalJournalRecord {
                    seq: seq as u64,
                    at_ns: 0,
                    event,
                })
                .unwrap();
                bytes.push(b'\n');
                bytes
            })
            .collect::<Vec<_>>();
        std::fs::write(dir.path().join("journal.jsonl"), bytes).unwrap();
        let rewards = read_dataset_rewards(dir.path()).unwrap().profiles;
        assert!(
            rewards["q"].is_empty(),
            "unobserved profiles remain explicit"
        );
        assert_eq!(
            rewards["p"]
                .iter()
                .map(|reward| reward.as_ref().unwrap()["reward"])
                .collect::<Vec<_>>(),
            [7.0, 3.0]
        );
        assert_eq!(rewards["p"][1].as_ref().unwrap()["auxiliary"], 4.0);

        let path = dir.path().join(first);
        let mut document: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        document["verification"]["metrics"]["reward"] = serde_json::json!(999.0);
        std::fs::write(&path, serde_json::to_vec(&document).unwrap()).unwrap();
        assert!(
            read_dataset_rewards(dir.path()).is_err(),
            "unsealed reward changes must fail"
        );

        let mut journal = std::fs::read_to_string(dir.path().join("journal.jsonl"))
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .collect::<Vec<_>>();
        journal[2]["event"]["classification"] =
            serde_json::json!({"kind": "excluded", "reason": "invalid_verifier"});
        let bytes = journal
            .into_iter()
            .flat_map(|event| {
                let mut bytes = serde_json::to_vec(&event).unwrap();
                bytes.push(b'\n');
                bytes
            })
            .collect::<Vec<_>>();
        std::fs::write(dir.path().join("journal.jsonl"), bytes).unwrap();
        // A journal that downgrades a scored terminal while the document still
        // claims the score disagrees with its selected record: the read fails
        // closed rather than silently keeping or dropping the grade.
        assert!(read_dataset_rewards(dir.path()).is_err());
    }

    /// Harbor parity (`aggregate_reward_dicts`): a trial
    /// whose verifier ran but wrote no usable scalar reward — a multi-key
    /// document without `reward`, or an empty `{}` — still feeds its complete
    /// verified reward object to the dataset reducers; a verifier failure
    /// (timeout, absent or malformed reward) contributes Harbor's 0; and a
    /// diagnostic grade under an infrastructure classification never enters.
    #[test]
    fn dataset_rewards_feed_harbor_parity_dispositions() {
        use crate::model::wire::journal::EvalJournalEvent;
        use crate::model::wire::trial::identity::RepetitionKey;
        use crate::model::wire::trial::identity::RunRelativePath;
        use crate::model::wire::trial::identity::TrialKey;
        use crate::runs::journal::EvalJournalRecord;

        let dir = tempfile::tempdir().unwrap();
        let plan = write_dataset_eval_run_plan(dir.path());
        let mut value = serde_json::to_value(&plan).unwrap();
        value["config"]["run"] = serde_json::json!({"repetitions": 5});
        let plan: crate::runs::scheduler::plan::EvalRunPlanDocument =
            serde_json::from_value(value).unwrap();
        std::fs::write(
            dir.path().join("plan.json"),
            serde_json::to_vec(&plan).unwrap(),
        )
        .unwrap();

        let excluded = TrialClassification::Excluded {
            reason: ExclusionReason::InvalidVerifier,
        };
        let trials = [
            // Scored with the scalar reward.
            (
                0,
                serde_json::json!({"kind": "verified", "metrics": {"reward": 1.0}}),
                TrialClassification::Scored {
                    passed: true,
                    authority: Authority::AiperfVerified,
                },
            ),
            // Multi-key document without a scalar `reward`: Harbor scores
            // every numeric key, so the complete object feeds the reducers.
            (
                1,
                serde_json::json!({"kind": "verified", "metrics": {"accuracy": 0.5, "fluency": 1.0}}),
                excluded,
            ),
            // An empty reward document counts as 0 in the means.
            (
                2,
                serde_json::json!({"kind": "verified", "metrics": {}}),
                excluded,
            ),
            // A verifier timeout produces no reward evidence: Harbor's 0.
            (
                3,
                serde_json::json!({"kind": "no_reward", "cause": "verifier_timeout", "exit_status": null}),
                excluded,
            ),
            // A diagnostic verification under an infrastructure classification
            // never enters dataset metrics.
            (
                4,
                serde_json::json!({"kind": "verified", "metrics": {"reward": 1.0}}),
                TrialClassification::InfrastructureFailed {
                    cause: aiperf_core::model::agent::stop::InfrastructureCause::ContainerLost,
                    trials: 1,
                },
            ),
        ];
        let mut events = vec![EvalJournalEvent::Opened {
            schema: crate::model::wire::journal::JOURNAL_SCHEMA.into(),
            generation: 0,
            plan_digest: plan.digest().unwrap(),
            comparability_key: plan.comparability_key.clone(),
            aiperf: "test".into(),
        }];
        for (repetition, verification, classification) in &trials {
            let record = format!("trials/a{repetition}/verify-0/verification.json");
            let path = dir.path().join(&record);
            let directory = path.parent().unwrap();
            std::fs::create_dir_all(directory).unwrap();
            let report = if verification["kind"] == "verified" {
                serde_json::to_value(
                    aiperf_engine::kernel::agent::trajectory::seal_single_blob_store(
                        directory,
                        &serde_json::to_vec(verification).unwrap(),
                    )
                    .unwrap(),
                )
                .unwrap()
            } else {
                Value::Null
            };
            std::fs::write(
                path,
                serde_json::to_vec(&serde_json::json!({
                    "key": {"repetition": {"endpoint_profile_id": "p", "task_id": "org__repo-1", "repetition_index": repetition}, "trial_index": 0},
                    "generation": 0, "classification": classification, "report": report, "verification": verification,
                }))
                .unwrap(),
            )
            .unwrap();
            events.push(EvalJournalEvent::TrialFinished {
                key: TrialKey {
                    repetition: RepetitionKey {
                        endpoint_profile_id: "p".into(),
                        task_id: "org__repo-1".into(),
                        repetition_index: *repetition,
                    },
                    trial_index: 0,
                },
                classification: *classification,
                reward: None,
                record: RunRelativePath::new(&record).unwrap(),
                trajectory_sha256: None,
                stop: None,
                frozen_patch: false,
                session_retire_errors: 0,
            });
        }
        events.push(EvalJournalEvent::Closed { complete: true });
        let bytes = events
            .into_iter()
            .enumerate()
            .flat_map(|(seq, event)| {
                let mut bytes = serde_json::to_vec(&EvalJournalRecord {
                    seq: seq as u64,
                    at_ns: 0,
                    event,
                })
                .unwrap();
                bytes.push(b'\n');
                bytes
            })
            .collect::<Vec<_>>();
        std::fs::write(dir.path().join("journal.jsonl"), bytes).unwrap();

        let rewards = read_dataset_rewards(dir.path()).unwrap().profiles;
        let rewards = rewards["p"].clone();
        assert_eq!(rewards[0].as_ref().unwrap()["reward"], 1.0);
        assert_eq!(
            rewards[1].as_ref().unwrap(),
            &BTreeMap::from([("accuracy".to_owned(), 0.5), ("fluency".to_owned(), 1.0)]),
            "a multi-key document feeds every key"
        );
        assert_eq!(
            rewards[2].as_ref().unwrap(),
            &BTreeMap::new(),
            "an empty document is present, not absent"
        );
        assert_eq!(rewards[3], None, "a verifier timeout contributes no reward");
        assert_eq!(rewards[4], None, "a diagnostic grade never enters");

        // The Harbor mean over the finished trials: every key aggregates with
        // absent observations as 0.
        let means = crate::model::report::dataset_metrics::Reducer::Mean
            .aggregate(&rewards)
            .unwrap();
        assert_eq!(
            means,
            BTreeMap::from([
                ("accuracy".to_owned(), 0.1),
                ("fluency".to_owned(), 0.2),
                ("reward".to_owned(), 0.2),
            ])
        );
    }

    #[test]
    fn seed_plan_optional_capture_and_provenance_preserve_score_comparability() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_plan(dir.path());
        let path = dir.path().join("plan.json");
        let old: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let baseline = read_plan(dir.path()).unwrap();
        for capture in [Value::Null, serde_json::json!({"raw": true})] {
            let mut value = old.clone();
            value["capture"] = capture;
            value["token_source"] = serde_json::json!("server_reported");
            std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
            let current = read_plan(dir.path()).unwrap();
            assert_eq!(current.comparability, baseline.comparability);
            assert_eq!(current.comparability_key, baseline.comparability_key);
            value["unexpected"] = serde_json::json!(true);
            std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
            assert!(
                read_plan(dir.path()).is_err(),
                "unknown fields still refuse"
            );
        }
        for (field, bad) in [
            ("capture", serde_json::json!(false)),
            ("token_source", serde_json::json!(7)),
        ] {
            let mut value = old.clone();
            value[field] = bad;
            std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
            assert!(read_plan(dir.path()).is_err(), "malformed {field} refuses");
        }
    }

    #[test]
    fn seed_plan_emulation_is_read_strictly_and_separates_comparability() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_plan(dir.path());
        let path = dir.path().join("plan.json");
        let native = read_plan(dir.path()).unwrap();
        assert_eq!(native.seed_emulation, None);
        let mut value: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        value["dataset"]["sandbox"] = serde_json::json!({ "emulation": "amd64_on_arm64" });
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let emulated = read_plan(dir.path()).unwrap();
        assert!(
            emulated
                .seed_emulation
                .as_deref()
                .is_some_and(|disclosure| disclosure
                    .starts_with("linux/amd64 image emulated by a linux/arm64 Docker daemon")),
            "{:?}",
            emulated.seed_emulation
        );
        assert_ne!(
            emulated.comparability, native.comparability,
            "an emulated single-task run never compares as native"
        );
        value["dataset"]["sandbox"]["emulation"] = serde_json::json!("linux/arm64_on_linux/amd64");
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        assert!(
            read_plan(dir.path())
                .unwrap()
                .seed_emulation
                .is_some_and(|disclosure| disclosure
                    .starts_with("linux/arm64 image run by a linux/amd64 Docker daemon")),
            "an image override of any other platform is read with both platforms"
        );
        value["dataset"]["sandbox"]["emulation"] = serde_json::json!("arm64_on_amd64");
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        assert!(
            read_plan(dir.path()).is_err(),
            "an unknown label is corrupt"
        );
    }

    #[test]
    fn seed_verifier_unrecorded_is_distinct_from_native_and_redacts_unknown_labels() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_plan(dir.path());
        let path = dir.path().join("plan.json");
        let baseline = read_plan(dir.path()).unwrap();
        assert!(baseline.seed_verifier_emulation.is_none());
        assert!(!baseline.seed_platform_unrecorded);
        let mut value: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        value["dataset"]["sandbox"] = serde_json::json!({"verifier_emulation": "unrecorded"});
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let unrecorded = read_plan(dir.path()).unwrap();
        assert!(
            unrecorded.seed_emulation.is_none(),
            "agent status is untouched"
        );
        assert!(
            unrecorded
                .seed_verifier_emulation
                .as_deref()
                .unwrap()
                .contains("UNRECORDED")
        );
        assert!(unrecorded.seed_platform_unrecorded);
        assert_ne!(unrecorded.comparability, baseline.comparability);
        value["dataset"]["sandbox"]["verifier_emulation"] =
            "VERIFIER_PLATFORM_SECRET_CANARY".into();
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let error = read_plan(dir.path()).unwrap_err();
        assert!(
            !error
                .to_string()
                .contains("VERIFIER_PLATFORM_SECRET_CANARY")
        );
    }

    #[test]
    fn seed_cache_observation_is_strict_independent_and_redacts_private_labels() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_plan(dir.path());
        let path = dir.path().join("plan.json");
        let baseline = read_plan(dir.path()).unwrap();
        assert!(baseline.seed_compose_cache_observation.is_none());
        let mut value: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        for state in [
            "host_invalidation_observed",
            "physical_existence_fallback_unproven",
        ] {
            value["dataset"]["sandbox"] =
                serde_json::json!({"verifier_compose_cache_observation":state});
            std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
            let current = read_plan(dir.path()).unwrap();
            assert!(current.seed_compose_cache_observation.is_some());
            assert!(!current.seed_platform_unrecorded);
            assert!(current.seed_emulation.is_none());
            assert!(current.seed_verifier_emulation.is_none());
            assert_ne!(current.comparability, baseline.comparability);
        }
        value["dataset"]["sandbox"]["verifier_compose_cache_observation"] =
            "CACHE_SECRET_CANARY".into();
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let error = read_plan(dir.path()).unwrap_err().to_string();
        assert!(error.contains("invalid verifier Compose cache observation"));
        assert!(!error.contains("CACHE_SECRET_CANARY"));
    }

    #[test]
    fn suite_plan_optional_provenance_preserves_score_comparability() {
        let old = serde_json::json!({
            "schema": crate::capture::run_config::EVAL_SCHEMA_ID, "kind": "scheduled",
            "config": {"dataset": {"kind": "harbor"}, "endpoint_profiles": {"p": {}}, "agent": {}, "run": {"repetitions": 1}},
            "lock_sha256": "aa", "selection_sha256": "bb", "tasks": [],
            "agent_definition_digest": "cc", "aiperf": "0.0.0",
            "comparability_key": "dd".repeat(32), "report_hash_key": "00".repeat(32),
        });
        let path = Path::new("plan.json");
        let baseline = read_suite_fixture(path, old.clone()).unwrap();
        for source in [
            Value::Null,
            serde_json::json!("server_reported"),
            serde_json::json!("unknown"),
        ] {
            let mut value = old.clone();
            value["token_source"] = source;
            value["timing_comparability_key"] = serde_json::json!("recorded-only-not-a-score-key");
            let current = read_suite_fixture(path, value.clone()).unwrap();
            assert_eq!(current.comparability, baseline.comparability);
            assert_eq!(current.comparability_key, baseline.comparability_key);
            value["unexpected"] = serde_json::json!(true);
            assert!(
                read_suite_fixture(path, value).is_err(),
                "unknown fields still refuse"
            );
        }
        let mut nulls = old.clone();
        nulls["token_source"] = Value::Null;
        nulls["timing_comparability_key"] = Value::Null;
        assert!(read_suite_fixture(path, nulls).is_ok());
        for field in ["token_source", "timing_comparability_key"] {
            let mut value = old.clone();
            value[field] = serde_json::json!(7);
            assert!(
                read_suite_fixture(path, value).is_err(),
                "malformed {field} refuses"
            );
        }
    }

    /// Only typed provision/verify admission causes exclude a trial;
    /// diagnostic strings cannot manufacture exclusion authority.
    #[test]
    fn admission_causes_round_trip_strictly_without_diagnostic_string_authority() {
        use crate::model::report::classification::ExclusionReason;
        let root = tempfile::tempdir().unwrap();
        for (cause, reason) in [
            ("exhausted", ExclusionReason::AdmissionExhausted),
            ("refused", ExclusionReason::AdmissionRefused),
        ] {
            for stage in ["provision", "verify"] {
                let document = serde_json::json!({"task_id":"task", "repetition_index":0,
                    "verification":{"kind":"failed", "stage":stage, "reason":"arbitrary diagnostic", "admission":cause}});
                std::fs::write(
                    root.path().join("trial.json"),
                    serde_json::to_vec(&document).unwrap(),
                )
                .unwrap();
                let wire = read_trial_json(root.path(), false).unwrap().unwrap();
                assert_eq!(
                    classify_derived(None, None, wire.verification.as_ref(), false, None),
                    (TrialClassification::Excluded { reason }, None)
                );
            }
        }
        for (stage, cause) in [
            ("agent", serde_json::json!("exhausted")),
            ("teardown", serde_json::json!("refused")),
            ("provision", serde_json::json!({"exhausted":null})),
            ("provision", serde_json::json!("quota diagnostic")),
        ] {
            let document = serde_json::json!({"task_id":"task", "repetition_index":0,
                "verification":{"kind":"failed", "stage":stage, "reason":"admission exhausted", "admission":cause}});
            std::fs::write(
                root.path().join("trial.json"),
                serde_json::to_vec(&document).unwrap(),
            )
            .unwrap();
            assert!(read_trial_json(root.path(), false).is_err());
        }
        let diagnostic_only = serde_json::json!({"task_id":"task", "repetition_index":0,
            "verification":{"kind":"failed", "stage":"provision", "reason":"admission wait exhausted; quota forbidden"}});
        std::fs::write(
            root.path().join("trial.json"),
            serde_json::to_vec(&diagnostic_only).unwrap(),
        )
        .unwrap();
        let wire = read_trial_json(root.path(), false).unwrap().unwrap();
        assert!(matches!(
            classify_derived(None, None, wire.verification.as_ref(), false, None).0,
            TrialClassification::InfrastructureFailed { .. }
        ));
    }

    /// A freeze-stage failure classifies as the typed freeze/evidence fault,
    /// never as container loss: exact task custody is unproven but no missing
    /// container is claimed. Other stages keep the existing mapping.
    #[test]
    fn freeze_stage_failure_classifies_as_freeze_failed_not_container_lost() {
        let root = tempfile::tempdir().unwrap();
        let freeze_document = serde_json::json!({"task_id":"task", "repetition_index":0,
            "verification":{"kind":"failed", "stage":"freeze", "reason":"arbitrary diagnostic"}});
        std::fs::write(
            root.path().join("trial.json"),
            serde_json::to_vec(&freeze_document).unwrap(),
        )
        .unwrap();
        let wire = read_trial_json(root.path(), false).unwrap().unwrap();
        assert_eq!(
            classify_derived(None, None, wire.verification.as_ref(), false, None),
            (
                TrialClassification::InfrastructureFailed {
                    cause: aiperf_core::model::agent::stop::InfrastructureCause::FreezeFailed,
                    trials: 1,
                },
                None
            )
        );
        let verify_document = serde_json::json!({"task_id":"task", "repetition_index":0,
            "verification":{"kind":"failed", "stage":"verify", "reason":"arbitrary diagnostic"}});
        std::fs::write(
            root.path().join("trial.json"),
            serde_json::to_vec(&verify_document).unwrap(),
        )
        .unwrap();
        let wire = read_trial_json(root.path(), false).unwrap().unwrap();
        assert_eq!(
            classify_derived(None, None, wire.verification.as_ref(), false, None),
            (
                TrialClassification::InfrastructureFailed {
                    cause: aiperf_core::model::agent::stop::InfrastructureCause::ContainerLost,
                    trials: 1,
                },
                None
            )
        );
    }

    /// The derive path retains persisted child faults;
    /// documents without `child_fault` retain their recorded classification.
    #[test]
    fn the_derive_path_honors_a_persisted_child_fault() {
        use aiperf_core::model::agent::stop::ProviderFailureClass;
        let key = crate::model::wire::trial::identity::TrialKey {
            repetition: crate::model::wire::trial::identity::RepetitionKey {
                endpoint_profile_id: "p".to_owned(),
                task_id: "org__repo-1".to_owned(),
                repetition_index: 0,
            },
            trial_index: 0,
        };
        let document =
            |child_fault: Option<ChildFault>| crate::runs::scheduler::trial_worker::TrialDocument {
                verification_authority: None,
                schema: crate::model::core::TRIAL_SCHEMA.to_owned(),
                key: key.clone(),
                image_id: None,
                image_emulation: None,
                effective_workdir: None,
                selected_verifier_image_id: None,
                verifier_image_id: None,
                artifacts: None,
                base_commit: None,
                base_tree: None,
                agent: Some(
                    crate::model::wire::trial::record::agent::AgentOutcomeDocument {
                        stop: AgentStopReason::Submitted,
                        counters: AgentCounters::default(),
                        ledger: Default::default(),
                        trajectory: None,
                        submit_call: None,
                        child_fault,
                    },
                ),
                external_agent: None,
                provider_setup: None,
                patch: None,
                client_capture: None,
                token_source: None,
                clock: None,
            };
        let fault = ChildFault::ProviderFailed {
            class: ProviderFailureClass::Unavailable,
        };
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("trial.json"),
            serde_json::to_vec(&document(Some(fault))).unwrap(),
        )
        .unwrap();
        let wire = read_trial_json(dir.path(), false)
            .unwrap()
            .expect("the document reads");
        assert_eq!(wire.child_fault, Some(fault));
        let (classification, reward) = classify_derived(
            wire.stop,
            wire.child_fault,
            wire.verification.as_ref(),
            false,
            wire.completion_disposition,
        );
        assert_eq!(
            classification,
            TrialClassification::Excluded {
                reason: crate::model::report::classification::ExclusionReason::InvalidMeasurement,
            },
            "a persisted child fault excludes the derived trial"
        );
        assert_eq!(reward, None);

        let (interrupted_classification, interrupted_reward) = classify_derived(
            wire.stop,
            wire.child_fault,
            wire.verification.as_ref(),
            false,
            Some(TerminalCommandDisposition::Interrupted),
        );
        assert_eq!(
            interrupted_classification, classification,
            "interruption does not displace a persisted provider child fault"
        );
        assert_eq!(interrupted_reward, None);

        // The pre-propagation shape (no `child_fault` member) reads back with
        // no fault and derives the ordinary classification.
        std::fs::write(
            dir.path().join("trial.json"),
            serde_json::to_vec(&document(None)).unwrap(),
        )
        .unwrap();
        let wire = read_trial_json(dir.path(), false)
            .unwrap()
            .expect("the document reads");
        assert_eq!(wire.child_fault, None);
        let (classification, _) = classify_derived(
            wire.stop,
            wire.child_fault,
            wire.verification.as_ref(),
            false,
            wire.completion_disposition,
        );
        assert_eq!(
            classification,
            TrialClassification::Unscored {
                reason: crate::model::report::classification::UnscoredReason::VerifierNotApplicable,
            },
        );
    }

    #[test]
    fn trial_tree_preserves_authored_task_names_and_identifier_boundaries() {
        for task in ["vue.$destroy-任务 +@=", "trial-authored-task"] {
            let dir = tempfile::tempdir().unwrap();
            let trial = dir
                .path()
                .join("trials/default")
                .join(task)
                .join("rep-0/trial-0");
            std::fs::create_dir_all(&trial).unwrap();
            assert_eq!(
                trial_dirs(dir.path()).unwrap(),
                vec![("default".into(), task.into(), 0, 0, trial)]
            );
        }
        for (profile, task) in [("profile space", "task"), ("default", " task")] {
            let dir = tempfile::tempdir().unwrap();
            std::fs::create_dir_all(
                dir.path()
                    .join("trials")
                    .join(profile)
                    .join(task)
                    .join("rep-0/trial-0"),
            )
            .unwrap();
            assert!(matches!(
                trial_dirs(dir.path()),
                Err(ReportError::Corrupt { reason, .. }) if reason.contains("unsafe path segment")
            ));
        }
    }

    #[cfg(unix)]
    #[test]
    fn trial_tree_refuses_non_utf8_task_names() {
        use std::os::unix::ffi::OsStringExt;

        let dir = tempfile::tempdir().unwrap();
        let task = std::ffi::OsString::from_vec(b"task-\xff".to_vec());
        std::fs::create_dir_all(
            dir.path()
                .join("trials/default")
                .join(task)
                .join("rep-0/trial-0"),
        )
        .unwrap();
        assert!(matches!(
            trial_dirs(dir.path()),
            Err(ReportError::Corrupt { reason, .. }) if reason == "non-UTF-8 trial path segment"
        ));
    }

    /// L1: a regular file or a symlink at the trials root is refused
    /// fail-closed (never silently treated as "no trials").
    #[test]
    fn trials_root_non_directory_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("trials"), b"not a directory").unwrap();
        let error = trial_dirs(dir.path()).unwrap_err();
        assert!(
            matches!(error, ReportError::Corrupt { ref reason, .. } if reason.contains("not a directory")),
            "{error}"
        );

        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().join("real");
        std::fs::create_dir(&real).unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&real, dir.path().join("trials")).unwrap();
            let error = trial_dirs(dir.path()).unwrap_err();
            assert!(
                matches!(error, ReportError::Corrupt { ref reason, .. } if reason.contains("symlink")),
                "{error}"
            );
        }
    }

    /// The eligibility writer's real `aiperf.eval.eligibility/3` document, as JSON
    /// with the given task rows appended.
    fn eligibility_json(rows: serde_json::Value) -> serde_json::Value {
        let key = eligibility_test_key();
        serde_json::json!({
            "schema": "aiperf.eval.eligibility/3",
            "key_sha256": key.digest().unwrap(),
            "key": key,
            "known_issues": { "version": 1, "sha256": "cc".repeat(32), "dataset": "swebench-verified", "applies": false },
            "tasks": rows,
            "counts": { "eligible": 0, "excluded": 0, "excluded_known": [], "excluded_unexplained": [], "eligible_known_issues": [], "infrastructure_failed": 0 },
            "uv_unproven": [],
            "pending": [],
            "complete": true,
        })
    }

    fn eligibility_test_key() -> crate::runs::trial::eligibility::EligibilityKey {
        crate::runs::trial::eligibility::EligibilityKey {
            lock_sha256: "aa".repeat(32),
            image_ledger_sha256: None,
            verify: VerifyMode::Fresh,
            verifier_egress: VerifierEgress::None,
            verifier_version: crate::runs::trial::eligibility::VERIFIER_VERSION.to_owned(),
            oracle_budget: crate::runs::trial::eligibility::OracleBudgetPolicy::TaskAuthored,
            task_timing: None,
            program_timing: None,
        }
    }

    fn eligibility_test_plan() -> PlanView {
        let mut plan = PlanView::empty_for_test();
        plan.eligibility_key = Some(eligibility_test_key());
        plan.comparability = BTreeMap::from([
            ("lock_sha256".to_owned(), "aa".repeat(32)),
            ("image_ledger_sha256".to_owned(), "none".to_owned()),
            ("verify".to_owned(), "fresh".to_owned()),
            ("verifier_egress".to_owned(), "none".to_owned()),
        ]);
        plan
    }

    #[test]
    fn eligibility_key_mismatch_is_refused_before_denominators() {
        for field in [
            "lock_sha256",
            "image_ledger_sha256",
            "verify",
            "verifier_egress",
            "verifier_version",
            "oracle_budget",
            "key_sha256",
        ] {
            let dir = tempfile::tempdir().unwrap();
            let mut plan = eligibility_test_plan();
            plan.task_ids = vec!["org__repo-1".to_owned()];
            let mut document = eligibility_json(serde_json::json!([eligibility_row(
                "org__repo-1",
                serde_json::json!({"verdict": "eligible", "reward": 1.0}),
            )]));
            if field == "key_sha256" {
                document[field] = serde_json::json!("00".repeat(32));
            } else {
                document["key"][field] = match field {
                    "verify" => serde_json::json!("in_place"),
                    "verifier_egress" => serde_json::json!("authored"),
                    "oracle_budget" => {
                        serde_json::json!({"override": {"seconds": 600, "nanoseconds": 0}})
                    }
                    _ => serde_json::json!("ff".repeat(32)),
                };
                let key: crate::runs::trial::eligibility::EligibilityKey =
                    serde_json::from_value(document["key"].clone()).unwrap();
                document["key_sha256"] = serde_json::json!(key.digest().unwrap());
            }
            std::fs::write(
                dir.path().join("eligibility.json"),
                serde_json::to_vec(&document).unwrap(),
            )
            .unwrap();
            let error = read_eligibility(dir.path(), &plan).unwrap_err();
            if field == "key_sha256" {
                assert!(
                    matches!(error, ReportError::Corrupt { .. }),
                    "{field}: {error}"
                );
            } else {
                assert!(
                    matches!(error, ReportError::EligibilityMismatch { .. }),
                    "{field}: {error}"
                );
                assert!(!error.to_string().contains("corrupt"));
            }
        }
    }

    #[test]
    fn suite_retry_comparability_preserves_unrecorded_retry() {
        let mut value = eligibility_suite_plan_json();
        value["config"]["agent"]["kind"] = serde_json::json!("native");
        let read = |value| read_suite_fixture(Path::new("plan.json"), value).unwrap();
        let unrecorded = read(value.clone());
        assert_eq!(
            unrecorded.comparability["model_call_max_attempts"],
            "unrecorded"
        );
        value["config"]["run"]["retry"] = serde_json::json!({"model_call_max_attempts": 3});
        let three = read(value.clone());
        assert_eq!(three.comparability["model_call_max_attempts"], "3");
        value["config"]["run"]["retry"]["model_call_max_attempts"] = serde_json::json!(1);
        let one = read(value.clone());
        assert_ne!(
            one.comparability["model_call_max_attempts"],
            three.comparability["model_call_max_attempts"]
        );
        assert_eq!(unrecorded.comparability_key, three.comparability_key);
        value["config"]["agent"]["kind"] = serde_json::json!("external");
        assert_eq!(read(value).comparability["model_call_max_attempts"], "none");
    }

    #[test]
    fn matching_fractional_budget_document_is_consumed_and_changed_budget_refuses() {
        let dir = tempfile::tempdir().unwrap();
        let mut value = eligibility_suite_plan_json();
        value["config"]["agent"]["limits"]["wall_time_seconds"] = serde_json::json!(60.25);
        let mut plan = read_suite_fixture(Path::new("plan.json"), value.clone()).unwrap();
        plan.task_ids = vec!["org__repo-1".to_owned()];
        let key = plan.eligibility_key.as_ref().unwrap();
        let mut document = eligibility_json(serde_json::json!([eligibility_row(
            "org__repo-1",
            serde_json::json!({"verdict": "eligible", "reward": 1.0})
        )]));
        document["key"] = serde_json::to_value(key).unwrap();
        document["key_sha256"] = serde_json::json!(key.digest().unwrap());
        std::fs::write(
            dir.path().join("eligibility.json"),
            serde_json::to_vec(&document).unwrap(),
        )
        .unwrap();
        let verdicts = read_eligibility(dir.path(), &plan).unwrap().unwrap();
        assert!(verdicts["org__repo-1"].eligible);
        value["config"]["agent"]["limits"]["wall_time_seconds"] = serde_json::json!(61.25);
        let changed = read_suite_fixture(Path::new("plan.json"), value).unwrap();
        assert!(matches!(
            read_eligibility(dir.path(), &changed),
            Err(ReportError::EligibilityMismatch { .. })
        ));
    }

    #[test]
    fn eligibility_budget_policy_binds_recorded_nullable_wall_override() {
        for seconds in [None, Some(60.25)] {
            let mut value = eligibility_suite_plan_json();
            value["config"]["agent"]["limits"]["wall_time_seconds"] = serde_json::json!(seconds);
            let plan = read_suite_fixture(Path::new("plan.json"), value).unwrap();
            assert_eq!(
                plan.eligibility_key.unwrap().oracle_budget,
                crate::runs::trial::eligibility::OracleBudgetPolicy::from_wall_time_seconds(
                    seconds
                )
                .unwrap()
            );
        }
        for bad in [
            serde_json::json!("60"),
            serde_json::json!(-1),
            serde_json::json!(0),
        ] {
            let mut value = eligibility_suite_plan_json();
            value["config"]["agent"]["limits"]["wall_time_seconds"] = bad;
            assert!(
                read_suite_fixture(Path::new("plan.json"), value)
                    .unwrap()
                    .eligibility_key
                    .is_none()
            );
        }
        for schema in ["aiperf.eval.eligibility/1", "aiperf.eval.eligibility/2"] {
            let dir = tempfile::tempdir().unwrap();
            let mut previous = eligibility_json(serde_json::json!([]));
            previous["schema"] = serde_json::json!(schema);
            if schema.ends_with("/1") {
                previous["key"]
                    .as_object_mut()
                    .unwrap()
                    .remove("oracle_budget");
            }
            let bytes = serde_json::to_vec(&previous).unwrap();
            std::fs::write(dir.path().join("eligibility.json"), &bytes).unwrap();
            let error = read_eligibility(dir.path(), &eligibility_test_plan()).unwrap_err();
            assert!(error.to_string().contains("recompute"));
            assert_eq!(
                std::fs::read(dir.path().join("eligibility.json")).unwrap(),
                bytes
            );
        }
    }

    #[test]
    fn eligibility_uses_recorded_verifier_version_without_relabelling_history() {
        for recorded in [
            None,
            Some("aiperf.eval.verify/0"),
            Some("aiperf.eval.verify/1"),
        ] {
            let mut value = eligibility_suite_plan_json();
            if let Some(version) = recorded {
                value["verifier_version"] = serde_json::json!(version);
            } else {
                value.as_object_mut().unwrap().remove("verifier_version");
            }
            let plan = read_suite_fixture(Path::new("plan.json"), value).unwrap();
            let expected = recorded.unwrap_or("aiperf.eval.verify/1");
            assert_eq!(plan.comparability["verifier_version"], expected);
            let key = plan.eligibility_key.as_ref().unwrap();
            assert_eq!(key.verifier_version, expected);
            let mut document = eligibility_json(serde_json::json!([]));
            document["key"] = serde_json::to_value(key).unwrap();
            document["key_sha256"] = serde_json::json!(key.digest().unwrap());
            let root = tempfile::tempdir().unwrap();
            let path = root.path().join("eligibility.json");
            std::fs::write(&path, serde_json::to_vec(&document).unwrap()).unwrap();
            assert!(read_eligibility(root.path(), &plan).unwrap().is_some());
            for other in [
                "aiperf.eval.verify/0",
                "aiperf.eval.verify/1",
                "aiperf.eval.verify/2",
                "aiperf.eval.verify/3",
                "aiperf.eval.verify/4",
            ] {
                if other == expected {
                    continue;
                }
                let mut changed = key.clone();
                changed.verifier_version = other.to_owned();
                document["key"] = serde_json::to_value(&changed).unwrap();
                document["key_sha256"] = serde_json::json!(changed.digest().unwrap());
                std::fs::write(&path, serde_json::to_vec(&document).unwrap()).unwrap();
                assert!(matches!(
                    read_eligibility(root.path(), &plan),
                    Err(ReportError::EligibilityMismatch { .. })
                ));
            }
        }
        for invalid in [
            Value::Null,
            serde_json::json!(2),
            serde_json::json!({}),
            serde_json::json!(""),
            serde_json::json!("aiperf.eval.verify/2"),
            serde_json::json!("aiperf.eval.verify/3"),
            serde_json::json!("aiperf.eval.verify/4"),
            serde_json::json!("aiperf.eval.verify/5"),
            serde_json::json!("unknown"),
        ] {
            let mut value = eligibility_suite_plan_json();
            value["verifier_version"] = invalid;
            assert!(matches!(
                read_suite_fixture(Path::new("plan.json"), value),
                Err(ReportError::Corrupt { .. })
            ));
        }
    }

    #[test]
    fn eligibility_program_key_comes_from_recorded_plan_not_root_only_verdict() {
        use crate::model::wire::budget::{ReferenceProgramTimingBinding, ReferenceTaskTiming};
        let mut value = same_name_suite_plan_json();
        let first = ReferenceTaskTiming {
            name: "org__repo-1".to_owned(),
            ordinal: 42,
            agent_allowance: Some(std::time::Duration::from_secs(10).into()),
            verifier_allowance: std::time::Duration::from_secs(600).into(),
        };
        let roots = [
            (42, "org__repo-1"),
            (7, "org__repo-1"),
            (901, "other__repo-2"),
        ]
        .map(|(ordinal, name)| ReferenceTaskTiming {
            ordinal,
            name: name.to_owned(),
            ..first.clone()
        });
        value["eligibility_task_timing"] = serde_json::to_value(roots).unwrap();
        let timing = ReferenceProgramTimingBinding {
            sha256: "a".repeat(64),
            encoded_sha256: "b".repeat(64),
            encoded_length: 1,
            programs: 1,
            agent_multiplier_bits: None,
        };
        value["eligibility_program_timing"] = serde_json::to_value(&timing).unwrap();
        let plan = read_suite_fixture(Path::new("plan.json"), value.clone()).unwrap();
        let expected = plan.eligibility_key.as_ref().unwrap();
        assert_eq!(expected.program_timing.as_ref(), Some(&timing));
        let rows = plan
            .task_ids
            .iter()
            .map(|id| eligibility_row(id, serde_json::json!({"verdict":"eligible", "reward":1.0})))
            .collect::<Vec<_>>();
        let mut document = eligibility_json(serde_json::json!(rows));
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("eligibility.json");
        document["key"] = serde_json::to_value(expected).unwrap();
        document["key_sha256"] = serde_json::json!(expected.digest().unwrap());
        std::fs::write(&path, serde_json::to_vec(&document).unwrap()).unwrap();
        // Matching program-key metadata is not executed-program evidence. The
        // independently bound input stream and actual program companions are absent.
        assert!(matches!(
            read_eligibility(root.path(), &plan),
            Err(ReportError::Corrupt { .. })
        ));
        let mut root_only = expected.clone();
        root_only.program_timing = None;
        document["key"] = serde_json::to_value(&root_only).unwrap();
        document["key_sha256"] = serde_json::json!(root_only.digest().unwrap());
        std::fs::write(&path, serde_json::to_vec(&document).unwrap()).unwrap();
        assert!(matches!(
            read_eligibility(root.path(), &plan),
            Err(ReportError::EligibilityMismatch { .. })
        ));
        for invalid in [
            serde_json::json!([]),
            serde_json::json!({"sha256":"bad", "programs":1, "agent_multiplier_bits":null}),
            serde_json::json!({"sha256":"a".repeat(64), "programs":99, "agent_multiplier_bits":null}),
        ] {
            value["eligibility_program_timing"] = invalid;
            assert!(read_suite_fixture(Path::new("plan.json"), value.clone()).is_err());
        }
    }

    #[test]
    fn eligibility_requires_independent_recorded_exact_reference_timing() {
        use crate::model::wire::budget::ReferenceTaskTiming;
        use std::time::Duration;
        let mut value = same_name_suite_plan_json();
        let timing = [
            (42, "org__repo-1"),
            (7, "org__repo-1"),
            (901, "other__repo-2"),
        ]
        .map(|(ordinal, name)| ReferenceTaskTiming {
            name: name.to_owned(),
            ordinal,
            agent_allowance: (ordinal == 7).then(|| Duration::ZERO.into()),
            verifier_allowance: Duration::new(1200, 7).into(),
        })
        .to_vec();
        value["eligibility_task_timing"] = serde_json::to_value(&timing).unwrap();
        let plan = read_suite_fixture(Path::new("plan.json"), value.clone()).unwrap();
        let expected = plan.eligibility_key.as_ref().unwrap();
        assert_eq!(expected.task_timing.as_ref(), Some(&timing));
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("eligibility.json");
        let rows = plan
            .task_ids
            .iter()
            .map(|id| {
                eligibility_row(
                    id,
                    serde_json::json!({
                        "verdict": "eligible", "reward": 1.0
                    }),
                )
            })
            .collect::<Vec<_>>();
        let mut document = eligibility_json(serde_json::json!(rows));
        let write = |document: &Value| {
            std::fs::write(&path, serde_json::to_vec(document).unwrap()).unwrap()
        };
        document["key"] = serde_json::to_value(expected).unwrap();
        document["key_sha256"] = serde_json::json!(expected.digest().unwrap());
        write(&document);
        assert!(read_eligibility(root.path(), &plan).unwrap().is_some());
        for case in 0..5 {
            let mut changed = expected.clone();
            match case {
                0 => changed.task_timing = None,
                1 => {
                    changed.task_timing.as_mut().unwrap()[0].agent_allowance =
                        Some(Duration::ZERO.into())
                }
                2 => {
                    changed.task_timing.as_mut().unwrap()[0].verifier_allowance =
                        Duration::from_secs(600).into()
                }
                3 => changed.task_timing.as_mut().unwrap().reverse(),
                4 => changed.task_timing.as_mut().unwrap()[0].ordinal = 0,
                _ => panic!("unexpected test case"),
            }
            document["key"] = serde_json::to_value(&changed).unwrap();
            document["key_sha256"] = serde_json::json!(changed.digest().unwrap());
            write(&document);
            assert!(
                matches!(
                    read_eligibility(root.path(), &plan),
                    Err(ReportError::EligibilityMismatch { .. })
                ),
                "case {case}"
            );
        }
        // Timing-bearing eligibility never upgrades unknown allowances of a plan without timing.
        value
            .as_object_mut()
            .unwrap()
            .remove("eligibility_task_timing");
        let without_timing = read_suite_fixture(Path::new("plan.json"), value.clone()).unwrap();
        assert_eq!(
            without_timing.eligibility_key.as_ref().unwrap().task_timing,
            None
        );
        document["key"] = serde_json::to_value(expected).unwrap();
        document["key_sha256"] = serde_json::json!(expected.digest().unwrap());
        write(&document);
        assert!(matches!(
            read_eligibility(root.path(), &without_timing),
            Err(ReportError::EligibilityMismatch { .. })
        ));
        for invalid in [
            vec![],
            vec![timing[0].clone()],
            vec![timing[2].clone(), timing[1].clone(), timing[0].clone()],
            vec![timing[0].clone(), timing[0].clone(), timing[2].clone()],
            vec![
                timing[0].clone(),
                timing[1].clone(),
                timing[2].clone(),
                timing[0].clone(),
            ],
        ] {
            value["eligibility_task_timing"] = serde_json::to_value(invalid).unwrap();
            assert!(read_suite_fixture(Path::new("plan.json"), value.clone()).is_err());
        }
    }

    #[test]
    fn original_timing_duplicate_plan_fields_are_rejected() {
        use crate::model::wire::budget::ReferenceTaskTiming;
        use std::time::Duration;
        let mut value = same_name_suite_plan_json();
        let timing = [
            (42, "org__repo-1"),
            (7, "org__repo-1"),
            (901, "other__repo-2"),
        ]
        .map(|(ordinal, name)| ReferenceTaskTiming {
            name: name.to_owned(),
            ordinal,
            agent_allowance: (ordinal == 7).then(|| Duration::ZERO.into()),
            verifier_allowance: Duration::new(1200, 7).into(),
        })
        .to_vec();
        value["eligibility_task_timing"] = serde_json::to_value(&timing).unwrap();
        let plan = read_suite_fixture(Path::new("plan.json"), value.clone()).unwrap();
        let expected = plan.eligibility_key.as_ref().unwrap();
        assert_eq!(expected.task_timing.as_ref(), Some(&timing));
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("plan.json");
        let canonical = serde_json::to_string(&value).unwrap();
        std::fs::write(&path, &canonical).unwrap();
        assert!(read_plan(root.path()).is_ok());
        let without_timing = {
            let mut omitted = value.clone();
            omitted
                .as_object_mut()
                .unwrap()
                .remove("eligibility_task_timing");
            serde_json::to_string(&omitted).unwrap()
        };
        let timing_json = serde_json::to_string(&timing).unwrap();
        let cases = [
            canonical.replacen(
                "\"eligibility_task_timing\":",
                "\"eligibility_task_timing\":null,\"eligibility_task_timing\":",
                1,
            ),
            without_timing.replacen(
                '{',
                &format!(
                    "{{\"eligibility_task_timing\":{timing_json},\"eligibility_task_timing\":null,"
                ),
                1,
            ),
            canonical.replacen("\"seconds\":1200", "\"seconds\":0,\"seconds\":1200", 1),
            canonical.replacen(
                "\"nanoseconds\":7",
                "\"nanoseconds\":0,\"nanoseconds\":7",
                1,
            ),
        ];
        let mut accepted = Vec::new();
        for (case, bytes) in cases.into_iter().enumerate() {
            assert_ne!(bytes, canonical);
            std::fs::write(&path, bytes).unwrap();
            if read_plan(root.path()).is_ok() {
                accepted.push(case);
            }
        }
        assert!(
            accepted.is_empty(),
            "original-byte duplicate timing accepted: {accepted:?}"
        );
    }

    #[test]
    fn original_timing_duplicate_eligibility_fields_are_rejected() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("eligibility.json");
        let plan = eligibility_test_plan();
        let rows = plan
            .task_ids
            .iter()
            .map(|id| {
                eligibility_row(
                    id,
                    serde_json::json!({
                        "verdict":"eligible", "reward":1.0
                    }),
                )
            })
            .collect::<Vec<_>>();
        let document = eligibility_json(serde_json::json!(rows));
        let canonical = serde_json::to_string(&document).unwrap();
        std::fs::write(&path, &canonical).unwrap();
        assert!(read_eligibility(root.path(), &plan).unwrap().is_some());
        let raw = canonical.replacen(
            "\"key\":{",
            "\"key\":{\"task_timing\":[],\"task_timing\":null,",
            1,
        );
        assert_ne!(raw, canonical);
        std::fs::write(&path, raw).unwrap();
        assert!(
            read_eligibility(root.path(), &plan).is_err(),
            "duplicate timing must not collapse into absence"
        );
    }

    #[test]
    fn eligibility_requires_recorded_plan_binding() {
        let dir = tempfile::tempdir().unwrap();
        let document = eligibility_json(serde_json::json!([]));
        std::fs::write(
            dir.path().join("eligibility.json"),
            serde_json::to_vec(&document).unwrap(),
        )
        .unwrap();
        assert!(read_eligibility(dir.path(), &PlanView::empty_for_test()).is_err());
    }

    #[test]
    fn duplicate_display_names_keep_separate_report_members_and_rewards() {
        let dir = tempfile::tempdir().unwrap();
        let mut value = eligibility_suite_plan_json();
        value["tasks"] = serde_json::json!([0, 1].map(|ordinal| serde_json::json!({
            "name": "shared", "ordinal": ordinal, "harbor_sha256": format!("{ordinal:064x}"),
            "source_digest": format!("source-{ordinal}"), "normalized_package_digest": format!("package-{ordinal}")
        })));
        std::fs::write(
            dir.path().join("plan.json"),
            serde_json::to_vec(&value).unwrap(),
        )
        .unwrap();
        let rows: Vec<_> = [0, 1].map(|ordinal| serde_json::json!({
            "schema": "aiperf.eval.result/1", "endpoint_profile_id": "p", "task_id": format!("shared.{ordinal:08}"),
            "repetition_index": 0, "status": "finished",
            "classification": {"kind": "scored", "passed": ordinal == 1, "authority": "aiperf_verified"},
            "reward": ordinal as f64, "stop": "submitted"
        })).into_iter().collect();
        let write_rows = |rows: &[Value]| {
            std::fs::write(
                dir.path().join("results.jsonl"),
                rows.iter()
                    .map(|row| format!("{}\n", serde_json::to_string(row).unwrap()))
                    .collect::<String>(),
            )
            .unwrap()
        };
        write_rows(&rows);
        let run = read_run_dir(dir.path()).unwrap();
        let tasks = &run.profiles["p"].tasks;
        assert_eq!(tasks.len(), 2);
        for (ordinal, task) in tasks.iter().enumerate() {
            assert_eq!(task.raw_id, format!("shared.{ordinal:08}"));
            assert_eq!(run.plan.task_names[&task.raw_id], "shared");
            assert_eq!(task.repetitions.len(), 1);
            assert_eq!(task.repetitions[0].reward, Some(ordinal as f64));
        }
        let mut ambiguous = rows.clone();
        ambiguous[0]["task_id"] = Value::String("shared".into());
        write_rows(&ambiguous);
        assert!(read_run_dir(dir.path()).is_err());
    }

    fn read_suite_fixture(path: &Path, value: Value) -> Result<PlanView, ReportError> {
        let bytes = serde_json::to_vec(&value).unwrap();
        super::read_scheduled_plan(path, &bytes, value)
    }

    fn eligibility_suite_plan_json() -> Value {
        serde_json::json!({
            "schema": crate::capture::run_config::EVAL_SCHEMA_ID, "kind": "scheduled",
            "config": {"dataset": {"kind": "harbor"}, "endpoint_profiles": {"p": {}},
                "agent": {}, "run": {"repetitions": 1},
                "sandbox": {"verify": "fresh", "verifier_egress": "none"}},
            "lock_sha256": "aa".repeat(32), "selection_sha256": "bb".repeat(32), "tasks": [],
            "agent_definition_digest": "cc".repeat(32), "aiperf": "0.0.0",
            "verifier_version": crate::runs::trial::eligibility::VERIFIER_VERSION,
            "comparability_key": "dd".repeat(32), "report_hash_key": "00".repeat(32),
        })
    }

    fn same_name_suite_plan_json() -> Value {
        let mut value = eligibility_suite_plan_json();
        value["tasks"] = serde_json::json!([
            {"name": "org__repo-1", "ordinal": 42, "harbor_sha256": "11".repeat(32),
                "source_digest": "aa".repeat(32), "normalized_package_digest": "bb".repeat(32)},
            {"name": "org__repo-1", "ordinal": 7, "harbor_sha256": "22".repeat(32),
                "source_digest": "aa".repeat(32), "normalized_package_digest": "bb".repeat(32)},
            {"name": "other__repo-2", "ordinal": 901, "harbor_sha256": "33".repeat(32),
                "source_digest": "aa".repeat(32), "normalized_package_digest": "bb".repeat(32)}
        ]);
        value["config"]["dataset"]["public_tasks"] = serde_json::json!(["org__repo-1"]);
        value["environment"] = serde_json::json!({
            "org__repo-1.00000042": {"network": "no-network", "unenforced_requests": {"storage_mb": 42}},
            "org__repo-1.00000007": {"network": "no-network", "unenforced_requests": {"storage_mb": 7}},
            "other__repo-2.00000901": {"network": "no-network", "unenforced_requests": {}}
        });
        value
    }

    #[test]
    fn suite_plan_same_name_members_keep_original_ordinals_and_authored_names() {
        let mut value = same_name_suite_plan_json();
        let plan = read_suite_fixture(Path::new("plan.json"), value.clone()).unwrap();
        assert_eq!(
            plan.task_ids,
            [
                "org__repo-1.00000007",
                "org__repo-1.00000042",
                "other__repo-2.00000901"
            ]
        );
        for (id, checksum, storage) in [
            ("org__repo-1.00000042", "11".repeat(32), 42.0),
            ("org__repo-1.00000007", "22".repeat(32), 7.0),
        ] {
            assert_eq!(plan.task_names[id], "org__repo-1");
            assert_eq!(plan.task_checksums[id], checksum);
            assert!(plan.is_public(id));
            assert_eq!(plan.display_repo(id), "org__repo");
            let environment =
                serde_json::to_value(&plan.environment.as_ref().unwrap()[id]).unwrap();
            assert_eq!(environment["unenforced_requests"]["storage_mb"], storage);
        }
        assert_eq!(plan.task_names["other__repo-2.00000901"], "other__repo-2");
        assert_eq!(
            plan.task_checksums["other__repo-2.00000901"],
            "33".repeat(32)
        );
        assert!(!plan.is_public("other__repo-2.00000901"));
        value["config"]["dataset"]["visibility"] = serde_json::json!("public");
        value["config"]["dataset"]["private_tasks"] = serde_json::json!(["org__repo-1"]);
        let private = read_suite_fixture(Path::new("plan.json"), value).unwrap();
        assert!(!private.is_public("org__repo-1.00000007"));
        assert!(!private.is_public("org__repo-1.00000042"));
        assert!(private.is_public("other__repo-2.00000901"));
    }

    #[test]
    fn suite_plan_same_name_environment_refuses_authored_or_renumbered_keys() {
        for wrong in ["org__repo-1", "org__repo-1.00000000"] {
            let mut value = same_name_suite_plan_json();
            let environment = value["environment"].as_object_mut().unwrap();
            let label = environment.remove("org__repo-1.00000042").unwrap();
            environment.insert(wrong.to_owned(), label);
            assert!(matches!(
                read_suite_fixture(Path::new("plan.json"), value),
                Err(ReportError::Corrupt { reason, .. })
                    if reason == "environment disclosure is malformed or does not cover the planned tasks"
            ));
        }
    }

    #[test]
    fn suite_plan_repeated_original_ordinal_is_refused_without_names() {
        let mut value = same_name_suite_plan_json();
        value["tasks"][1]["ordinal"] = serde_json::json!(42);
        let error = read_suite_fixture(Path::new("plan.json"), value).unwrap_err();
        assert!(matches!(&error, ReportError::Corrupt { reason, .. }
            if reason == "a plan task ordinal appears twice"));
        assert!(!error.to_string().contains("org__repo"));
    }

    #[test]
    fn suite_plan_unique_names_keep_bare_ids() {
        let mut value = same_name_suite_plan_json();
        value["tasks"][1]["name"] = serde_json::json!("third__repo-3");
        value.as_object_mut().unwrap().remove("environment");
        let plan = read_suite_fixture(Path::new("plan.json"), value).unwrap();
        assert_eq!(
            plan.task_ids,
            ["org__repo-1", "other__repo-2", "third__repo-3"]
        );
        assert!(plan.task_names.iter().all(|(id, name)| id == name));
        assert_eq!(plan.task_checksums["org__repo-1"], "11".repeat(32));
        assert_eq!(plan.task_checksums["third__repo-3"], "22".repeat(32));
        assert_eq!(plan.task_checksums["other__repo-2"], "33".repeat(32));
    }

    #[test]
    fn eligibility_missing_or_unknown_posture_is_refused() {
        for field in ["verify", "verifier_egress"] {
            for bad in [
                None,
                Some(Value::Null),
                Some(serde_json::json!("unrecorded")),
                // Serde's externally tagged object form decodes as the unit
                // variant but is not a recorded posture string.
                Some(serde_json::json!({"fresh": null})),
                Some(serde_json::json!({"none": null})),
            ] {
                let dir = tempfile::tempdir().unwrap();
                let mut value = eligibility_suite_plan_json();
                match &bad {
                    Some(bad) => value["config"]["sandbox"][field] = bad.clone(),
                    None => {
                        value["config"]["sandbox"]
                            .as_object_mut()
                            .unwrap()
                            .remove(field);
                    }
                }
                let plan = read_suite_fixture(Path::new("plan.json"), value).unwrap();
                // The plan's missing or unknown posture leaves no typed
                // eligibility key; a document posture outside the typed
                // labels fails closed at decode and cannot be written here.
                let document = eligibility_json(serde_json::json!([]));
                std::fs::write(
                    dir.path().join("eligibility.json"),
                    serde_json::to_vec(&document).unwrap(),
                )
                .unwrap();
                assert!(read_eligibility(dir.path(), &plan).is_err(), "{field}");
            }
        }
    }

    #[test]
    fn eligibility_ledger_sentinel_does_not_equal_absence() {
        let dir = tempfile::tempdir().unwrap();
        let plan =
            read_suite_fixture(Path::new("plan.json"), eligibility_suite_plan_json()).unwrap();
        let mut document = eligibility_json(serde_json::json!([]));
        document["key"]["image_ledger_sha256"] = serde_json::json!("none");
        let key: crate::runs::trial::eligibility::EligibilityKey =
            serde_json::from_value(document["key"].clone()).unwrap();
        document["key_sha256"] = serde_json::json!(key.digest().unwrap());
        std::fs::write(
            dir.path().join("eligibility.json"),
            serde_json::to_vec(&document).unwrap(),
        )
        .unwrap();
        assert!(read_eligibility(dir.path(), &plan).is_err());
    }

    #[test]
    fn eligibility_explicit_default_and_nondefault_postures_match() {
        for (verify, ledger, egress) in [
            ("fresh", None, "authored"),
            ("in_place", None, "none"),
            ("fresh", Some("cc".repeat(32)), "offline_prewarmed"),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let mut value = eligibility_suite_plan_json();
            value["config"]["sandbox"] = serde_json::json!({
                "verify": verify, "verifier_egress": egress,
            });
            value["image_ledger_sha256"] = serde_json::json!(ledger);
            let plan = read_suite_fixture(Path::new("plan.json"), value).unwrap();
            let key = crate::runs::trial::eligibility::EligibilityKey {
                lock_sha256: "aa".repeat(32),
                image_ledger_sha256: ledger,
                verify: serde_json::from_value(serde_json::json!(verify)).unwrap(),
                verifier_egress: serde_json::from_value(serde_json::json!(egress)).unwrap(),
                verifier_version: crate::runs::trial::eligibility::VERIFIER_VERSION.to_owned(),
                oracle_budget: crate::runs::trial::eligibility::OracleBudgetPolicy::TaskAuthored,
                task_timing: None,
                program_timing: None,
            };
            let mut document = eligibility_json(serde_json::json!([]));
            document["key_sha256"] = serde_json::json!(key.digest().unwrap());
            document["key"] = serde_json::to_value(key).unwrap();
            std::fs::write(
                dir.path().join("eligibility.json"),
                serde_json::to_vec(&document).unwrap(),
            )
            .unwrap();
            assert!(
                read_eligibility(dir.path(), &plan)
                    .unwrap()
                    .unwrap()
                    .is_empty()
            );
        }
    }

    /// One real-shape task row (the eligibility writer's per-task fields).
    fn eligibility_row(task: &str, verdict: serde_json::Value) -> serde_json::Value {
        serde_json::json!({
            "task": task,
            "ordinal": 0,
            "image_id": null,
            "solve": null,
            "verdict": verdict,
            "known_issue": null,
        })
    }

    /// L5: an eligibility verdict for a task outside the plan is corruption.
    #[test]
    fn eligibility_verdict_outside_the_plan_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let mut plan = eligibility_test_plan();
        plan.task_ids = vec!["org__repo-1".to_owned()];
        let eligibility = eligibility_json(serde_json::json!([
            eligibility_row(
                "org__repo-1",
                serde_json::json!({ "verdict": "eligible", "reward": 1.0 })
            ),
            eligibility_row(
                "org__repo-2",
                serde_json::json!({ "verdict": "excluded", "reason": "oracle_failed", "reward": 0.0 })
            ),
        ]));
        std::fs::write(
            dir.path().join("eligibility.json"),
            serde_json::to_vec(&eligibility).unwrap(),
        )
        .unwrap();
        let error = read_eligibility(dir.path(), &plan).unwrap_err();
        assert!(
            matches!(error, ReportError::Corrupt { ref reason, .. } if reason.contains("outside the plan")),
            "{error}"
        );
    }

    /// The reader consumes the eligibility writer's real
    /// `aiperf.eval.eligibility/3` document — object key with its digest,
    /// counts/complete/pending, tagged per-task verdicts — captured from the
    /// real writer (`eligibility::write_document`) in this test.
    #[test]
    fn eligibility_real_writer_document_reads() {
        use crate::runs::trial::eligibility::{
            EligibilityCounts, EligibilityDocument, EligibilityKey, EligibilityTask,
            EligibilityVerdict, ExclusionReason, KnownIssuesBinding, VERIFIER_VERSION,
            write_document,
        };
        let dir = tempfile::tempdir().unwrap();
        let key = EligibilityKey {
            lock_sha256: "aa".repeat(32),
            image_ledger_sha256: None,
            verify: VerifyMode::Fresh,
            verifier_egress: VerifierEgress::None,
            verifier_version: VERIFIER_VERSION.to_owned(),
            oracle_budget: crate::runs::trial::eligibility::OracleBudgetPolicy::TaskAuthored,
            task_timing: None,
            program_timing: None,
        };
        let document = EligibilityDocument {
            schema: crate::runs::trial::eligibility::ELIGIBILITY_SCHEMA.to_owned(),
            key_sha256: key.digest().unwrap(),
            key,
            known_issues: KnownIssuesBinding {
                version: 1,
                sha256: "bb".repeat(32),
                dataset: "swebench-verified".to_owned(),
                applies: false,
            },
            tasks: vec![
                EligibilityTask {
                    task: "org__repo-1".to_owned(),
                    ordinal: 0,
                    image_id: None,
                    solve: None,
                    verdict: EligibilityVerdict::Eligible { reward: 1.0 },
                    known_issue: None,
                    program: None,
                },
                EligibilityTask {
                    task: "org__repo-2".to_owned(),
                    ordinal: 1,
                    image_id: None,
                    solve: None,
                    verdict: EligibilityVerdict::Excluded {
                        reason: ExclusionReason::OracleFailed,
                        reward: Some(0.0),
                    },
                    known_issue: None,
                    program: None,
                },
                EligibilityTask {
                    task: "org__repo-3".to_owned(),
                    ordinal: 2,
                    image_id: None,
                    solve: None,
                    verdict: EligibilityVerdict::InfrastructureFailed {
                        stage: "image_build".to_owned(),
                        reason: "bounded diagnostic".to_owned(),
                    },
                    known_issue: None,
                    program: None,
                },
            ],
            counts: EligibilityCounts {
                eligible: 1,
                excluded: 1,
                excluded_known: Vec::new(),
                excluded_unexplained: vec!["org__repo-2".to_owned()],
                eligible_known_issues: Vec::new(),
                infrastructure_failed: 1,
            },
            uv_unproven: Vec::new(),
            pending: Vec::new(),
            complete: false,
            program_files: Default::default(),
        };
        write_document(&dir.path().join("eligibility.json"), &document).unwrap();
        let mut plan = eligibility_test_plan();
        plan.task_ids = vec![
            "org__repo-1".to_owned(),
            "org__repo-2".to_owned(),
            "org__repo-3".to_owned(),
        ];
        let verdicts = read_eligibility(dir.path(), &plan).unwrap().unwrap();
        assert!(verdicts["org__repo-1"].eligible);
        assert_eq!(verdicts["org__repo-1"].reason, None);
        assert!(!verdicts["org__repo-2"].eligible);
        assert_eq!(
            verdicts["org__repo-2"].reason.as_deref(),
            Some("oracle_failed")
        );
        // An infrastructure-failed verdict is eligibility-unknown: the task
        // stays out of the eligible denominator with the named token.
        assert!(!verdicts["org__repo-3"].eligible);
        assert_eq!(
            verdicts["org__repo-3"].reason.as_deref(),
            Some("infrastructure_failed")
        );
    }

    /// Unknown fields refuse at every level of the real shape, as
    /// does an unknown verdict tag.
    #[test]
    fn eligibility_unknown_fields_refuse() {
        let mut plan = eligibility_test_plan();
        plan.task_ids = vec!["org__repo-1".to_owned()];
        let good_row = || {
            eligibility_row(
                "org__repo-1",
                serde_json::json!({ "verdict": "eligible", "reward": 1.0 }),
            )
        };
        for (name, document) in [
            // A top-level field the writer never emits.
            ("top-level", {
                let mut document = eligibility_json(serde_json::json!([good_row()]));
                document["bogus"] = serde_json::json!(true);
                document
            }),
            // A task-row field the writer never emits.
            (
                "task-row",
                eligibility_json(serde_json::json!([{
                    "task": "org__repo-1", "ordinal": 0, "image_id": null,
                    "solve": null,
                    "verdict": { "verdict": "eligible", "reward": 1.0 },
                    "known_issue": null, "bogus": true,
                }])),
            ),
            // A verdict tag the writer never emits.
            (
                "verdict-tag",
                eligibility_json(serde_json::json!([eligibility_row(
                    "org__repo-1",
                    serde_json::json!({ "verdict": "maybe", "reward": 1.0 }),
                )])),
            ),
        ] {
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(
                dir.path().join("eligibility.json"),
                serde_json::to_vec(&document).unwrap(),
            )
            .unwrap();
            let error = read_eligibility(dir.path(), &plan).unwrap_err();
            assert!(
                matches!(error, ReportError::Corrupt { .. }),
                "{name}: {error}"
            );
        }
    }

    /// The image-ledger digest is a plan document field: the field-wise
    /// comparability diff carries it, and plans without the field parse,
    /// reading as "none".
    #[test]
    fn suite_plan_image_ledger_digest_joins_the_comparability_document() {
        fn eval_run_plan(image_ledger_sha256: Option<&str>) -> PlanView {
            let mut value = serde_json::json!({
                "schema": crate::capture::run_config::EVAL_SCHEMA_ID,
                "kind": "scheduled",
                "config": {
                    "dataset": { "kind": "harbor", "lock": "org/lock" },
                    "endpoint_profiles": { "p": {} },
                    "agent": {},
                    "run": { "repetitions": 1 },
                },
                "lock_sha256": "aa",
                "selection_sha256": "bb",
                "tasks": [],
                "agent_definition_digest": "cc",
                "aiperf": "0.0.0",
                "comparability_key": "dd".repeat(32),
                "report_hash_key": "00".repeat(32),
            });
            if let Some(digest) = image_ledger_sha256 {
                value["image_ledger_sha256"] = serde_json::Value::String(digest.to_owned());
            }
            read_suite_fixture(Path::new("plan.json"), value).unwrap()
        }
        let pre_s6b = eval_run_plan(None);
        assert_eq!(
            pre_s6b.comparability.get("image_ledger_sha256"),
            Some(&"none".to_owned())
        );
        let digest = "ef".repeat(32);
        let with_ledger = eval_run_plan(Some(&digest));
        assert_eq!(
            with_ledger.comparability.get("image_ledger_sha256"),
            Some(&digest)
        );
        assert_eq!(with_ledger.comparability_key, Some("dd".repeat(32)));
    }

    #[test]
    fn suite_plan_environment_disclosure_is_exact_and_valid() {
        fn plan_with_environment(environment: Value) -> Result<PlanView, ReportError> {
            let value = serde_json::json!({
                "schema": crate::capture::run_config::EVAL_SCHEMA_ID,
                "kind": "scheduled",
                "config": {
                    "dataset": { "kind": "harbor", "lock": "org/lock" },
                    "endpoint_profiles": { "p": {} },
                    "agent": {},
                    "run": { "repetitions": 1 },
                },
                "lock_sha256": "aa",
                "selection_sha256": "bb",
                "tasks": [{
                    "name": "PRIVATE_TASK_CANARY",
                    "ordinal": 0,
                    "harbor_sha256": "11".repeat(32),
                    "source_digest": "22".repeat(32),
                    "normalized_package_digest": "33".repeat(32),
                }],
                "agent_definition_digest": "cc",
                "aiperf": "0.0.0",
                "comparability_key": "dd".repeat(32),
                "report_hash_key": "00".repeat(32),
                "environment": environment,
            });
            read_suite_fixture(Path::new("plan.json"), value)
        }
        let label = || serde_json::json!({ "network": "no-network", "unenforced_requests": {} });
        let control =
            plan_with_environment(serde_json::json!({ "PRIVATE_TASK_CANARY": label() })).unwrap();
        assert_eq!(control.task_ids, vec!["PRIVATE_TASK_CANARY".to_owned()]);
        assert!(control.environment.is_some());
        let unrecorded = plan_with_environment(serde_json::json!({
            "PRIVATE_TASK_CANARY": {"network":"no-network", "unenforced_requests":{}, "verifier_emulation":"unrecorded"}
        })).unwrap();
        assert!(
            unrecorded.environment.as_ref().unwrap()["PRIVATE_TASK_CANARY"]
                .has_unrecorded_image_platform()
        );
        assert_ne!(unrecorded.comparability, control.comparability);
        assert!(unrecorded.comparability.contains_key("verifier_emulation"));
        assert!(!control.comparability.contains_key("verifier_emulation"));
        let mut previous_cache = None;
        for state in [
            "host_invalidation_observed",
            "physical_existence_fallback_unproven",
        ] {
            let observed = plan_with_environment(serde_json::json!({
                "PRIVATE_TASK_CANARY":{"network":"no-network", "unenforced_requests":{}, "verifier_compose_cache_observation":state}
            })).unwrap();
            assert!(
                observed
                    .comparability
                    .contains_key("verifier_compose_cache_observation")
            );
            assert!(!observed.comparability.contains_key("verifier_emulation"));
            assert!(
                !observed.environment.as_ref().unwrap()["PRIVATE_TASK_CANARY"]
                    .has_unrecorded_image_platform()
            );
            assert_ne!(observed.comparability, control.comparability);
            if let Some(previous) = previous_cache {
                assert_ne!(observed.comparability, previous);
            }
            previous_cache = Some(observed.comparability);
        }
        let invalid = plan_with_environment(serde_json::json!({
            "PRIVATE_TASK_CANARY":{"network":"no-network", "unenforced_requests":{}, "verifier_compose_cache_observation":"CACHE_SECRET_CANARY"}
        })).unwrap_err().to_string();
        assert!(!invalid.contains("CACHE_SECRET_CANARY"));
        for (case, environment) in [
            // Keep the cardinality to pin membership separately from length.
            (
                "missing task",
                serde_json::json!({ "PRIVATE_EXTRA_CANARY": label() }),
            ),
            (
                "extra key",
                serde_json::json!({ "PRIVATE_TASK_CANARY": label(), "PRIVATE_EXTRA_CANARY": label() }),
            ),
            (
                "negative build timeout",
                serde_json::json!({
                    "PRIVATE_TASK_CANARY": { "network": "no-network", "unenforced_requests": { "build_timeout_secs": -1.0 } }
                }),
            ),
            (
                "negative startup timeout",
                serde_json::json!({
                    "PRIVATE_TASK_CANARY": { "network": "no-network", "unenforced_requests": { "startup_timeout_secs": -1.0 } }
                }),
            ),
        ] {
            let error = match plan_with_environment(environment) {
                Ok(_) => panic!("{case}: invalid disclosure accepted"),
                Err(error) => error,
            };
            assert!(
                matches!(&error, ReportError::Corrupt { reason, .. }
                if reason == "environment disclosure is malformed or does not cover the planned tasks"),
                "{case}: {error}"
            );
            for private in ["PRIVATE_TASK_CANARY", "PRIVATE_EXTRA_CANARY", "-1"] {
                assert!(
                    !error.to_string().contains(private),
                    "{case}: private content in refusal: {error}"
                );
            }
        }
    }

    /// L4: a duplicated (profile, task, repetition) row in results.jsonl is
    /// corruption, not a silent double-count.
    #[test]
    fn duplicate_results_trial_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_plan(dir.path());
        let row = serde_json::json!({
            "schema": "aiperf.eval.result/1",
            "endpoint_profile_id": "p",
            "task_id": "org__repo-1",
            "repetition_index": 0,
            "status": "not_finished"
        });
        let line = serde_json::to_string(&row).unwrap();
        std::fs::write(
            dir.path().join("results.jsonl"),
            format!("{line}\n{line}\n"),
        )
        .unwrap();
        let error = read_run_dir(dir.path()).unwrap_err();
        assert!(
            matches!(error, ReportError::Corrupt { ref reason, .. } if reason.contains("twice")),
            "{error}"
        );
    }

    /// A `results.jsonl` row whose `repetition_index` is outside the plan's
    /// configured repetitions is corruption, refused like a row naming an
    /// unknown profile or task — never silently dropped from the projection.
    #[test]
    fn out_of_plan_repetition_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_plan(dir.path());
        let row = serde_json::json!({
            "schema": "aiperf.eval.result/1",
            "endpoint_profile_id": "p",
            "task_id": "org__repo-1",
            "repetition_index": 1,
            "status": "finished",
            "classification": {"kind": "scored", "passed": true, "authority": "aiperf_verified"},
            "reward": 1.0,
            "stop": "submitted"
        });
        std::fs::write(
            dir.path().join("results.jsonl"),
            format!("{}\n", serde_json::to_string(&row).unwrap()),
        )
        .unwrap();
        let error = read_run_dir(dir.path()).unwrap_err();
        assert!(
            matches!(error, ReportError::Corrupt { ref reason, .. }
                if reason == "a result row names a repetition outside the plan"),
            "{error}"
        );
    }

    /// A `trial.json` whose `schema` tag is neither absent (the seed shape) nor
    /// `aiperf.eval.trial/1` (the suite shape) is a document this release does
    /// not read. It must be refused, never reinterpreted as the pre-tag seed
    /// shape: a future document that happens to carry the seed fields would
    /// otherwise publish a report from bytes whose version was never checked.
    #[test]
    fn a_foreign_trial_schema_tag_is_refused_not_reinterpreted_as_the_seed_shape() {
        let dir = tempfile::tempdir().unwrap();
        let seed_body = serde_json::json!({
            "task_id": "org__repo-1",
            "repetition_index": 0,
            "trial_index": 0,
            "stop": "submitted"
        });
        for tag in ["aiperf.eval.trial/99", "aiperf.eval.trial/0"] {
            let mut document = seed_body.clone();
            document["schema"] = serde_json::Value::from(tag);
            std::fs::write(
                dir.path().join("trial.json"),
                serde_json::to_vec(&document).unwrap(),
            )
            .unwrap();
            let error = read_trial_json(dir.path(), false).unwrap_err();
            assert!(
                matches!(error, ReportError::Corrupt { ref reason, .. }
                if reason == &format!(
                    "trial.json carries schema {tag}, not aiperf.eval.trial/1"
                )),
                "{tag}: {error}"
            );
        }
        // A non-string tag is refused too, never treated as an absent one.
        let mut document = seed_body.clone();
        document["schema"] = serde_json::Value::from(1);
        std::fs::write(
            dir.path().join("trial.json"),
            serde_json::to_vec(&document).unwrap(),
        )
        .unwrap();
        let error = read_trial_json(dir.path(), false).unwrap_err();
        assert!(
            matches!(error, ReportError::Corrupt { ref reason, .. }
                if reason == "trial.json carries a non-string schema tag"),
            "{error}"
        );
    }

    /// The seed shape predates the schema tag and must keep reading: refusing a
    /// tag must not refuse a document that carries none.
    #[test]
    fn a_seed_trial_document_without_a_schema_tag_still_reads() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("trial.json"),
            serde_json::to_vec(&serde_json::json!({
                "task_id": "org__repo-1",
                "repetition_index": 0,
                "trial_index": 0,
                "stop": "submitted"
            }))
            .unwrap(),
        )
        .unwrap();
        let wire = read_trial_json(dir.path(), false).unwrap().unwrap();
        assert_eq!(wire.task_id, "org__repo-1");
        assert_eq!(wire.repetition_index, 0);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn reader_file_rejects_fifo_before_reading() {
        use std::os::unix::{ffi::OsStrExt, fs::OpenOptionsExt};
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("artifact.json");
        let name = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
        // The test owns this fresh path; a read/write peer makes open itself nonblocking.
        assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
        let peer = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(&path)
            .unwrap();
        let result = open_report_file(&path);
        drop(peer);
        assert!(result.is_err());
    }

    #[cfg(unix)]
    #[test]
    fn reader_file_refuses_dangling_trial_link_as_corruption() {
        let root = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(root.path().join("absent"), root.path().join("trial.json"))
            .unwrap();
        for direct in [false, true] {
            assert!(read_trial_json(root.path(), direct).is_err());
        }
    }
}
