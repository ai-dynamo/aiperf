// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf eval export --format harbor`: the **public** Harbor-format
//! projection of an eval run's report rows.
//!
//! The export reads the run directory through the report's Protected-side reader
//! (`crate::runs::reporting::reader`) and writes one pinned Harbor v0.23.0 job
//! directory per endpoint profile, in Harbor's own on-disk layout (`trial`
//! directories sit directly in the job directory):
//!
//! ```text
//! <out>/<profile>/config.json                   # HarborJobConfig projection (Harbor's job-dir marker)
//! <out>/<profile>/result.json                   # HarborJobResult (never trial_results on disk)
//! <out>/<profile>/<task>__rep-<n>/config.json   # the trial's pinned HarborTrialConfig
//! <out>/<profile>/<task>__rep-<n>/result.json   # one HarborTrialResult per executed trial
//! <out>/<profile>/<task>__rep-<n>/lock.json     # the trial's pinned HarborTrialLock projection
//! ```
//!
//! Harbor's own tooling keys on `config.json`: `harbor view`'s folder
//! auto-detect (`_detect_folder_type`) classifies a tree
//! as jobs only when a subdirectory carries one, `harbor upload` hard-errors
//! without the job-level
//! file and refuses any trial whose directory lacks `lock.json`
//! (`_read_trial_lock_for_upload` / `_add_trial_archive_entries`), and the
//! viewer scanner parses both levels with the
//! pinned `JobConfig` / `HarborTrialConfig` DTOs. The per-trial `lock.json` is the
//! pinned `HarborTrialLock` projection below: every field it carries is recorded
//! in the run directory, and a trial whose plan records no Harbor
//! task-content digest (the seed plan shape) exports no lock — a digest is
//! never fabricated. The written configs are projections of
//! the same allowlist as the result documents; the job config lists the
//! run's public task members under `tasks` (the dataset's only recorded
//! identity is its lock digest, carried per task as the trial result's
//! package ref) and names the producing agent, never the endpoint's model.
//!
//! It is a projection, never an authority: the documents are not runnable,
//! not resumable, and carry no trajectory (`agent/trajectory.json` is
//! omitted). The projection is an allowlist over the pinned DTOs, because the
//! raw DTO writer "does not sanitize arbitrary fields for a shareable export"
//! (`harbor_format.rs`): task paths, URIs, plugin kwargs, `env` maps and
//! exception diagnostics are dropped or replaced by fixed placeholders;
//! rewards are written only when the report row carries a verified reward
//! (absent otherwise, never a fake 0); `exception_info` holds the report
//! row's stable classification code only. A run holding even one private task
//! identity (the plan's dataset visibility markings, fail-closed when
//! unmarked) is refused before anything is written.
//!
//! No wall-clock evidence exists in report rows (the suite journal's `at_ns`
//! may be virtual), so the projection writes no measured timestamps: the
//! pinned schema's required timestamp fields carry the Unix epoch sentinel
//! `UNRECORDED_TIME`, meaning "unrecorded" (a measured-looking time would
//! fabricate).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::model::report::classification::TrialClassification;
use crate::model::report::plan::MAX_REPORT_ROWS;
use crate::model::report::vocabulary::Authority;
use crate::model::wire::policy::VerifyMode;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::{OutputWriteError, ensure_exports_dir, write_file_create_new};
use crate::model::core::harbor_format::{
    AgentConfig, AgentContext, AgentDatasetStats, AgentInfo, EnvironmentConfig, ExceptionInfo,
    FiniteF64, HarborFormatError, HarborJobResult, HarborJobStats, HarborPackageTaskId,
    HarborTaskId, HarborTrialConfig, HarborTrialResult, TaskConfig, VerifierConfig,
    VerifierEnvironmentMode, VerifierResult, write_job_result, write_trial_result,
};
use crate::runs::reporting::ReportError;
use crate::runs::reporting::reader::{PlanView, RepData, RunData, TaskData};

/// The fixed placeholder for required URI/directory fields whose real values
/// are Protected (the trial's Harbor URI and the trials directory).
const REDACTED_URI: &str = "urn:aiperf:export:redacted";
/// The sentinel for required timestamp fields: no wall-clock evidence is
/// recorded in report rows, so the field reads as the Unix epoch, meaning
/// "unrecorded".
const UNRECORDED_TIME: &str = "1970-01-01T00:00:00Z";
/// The agent identity the projection records (the producing product).
const AGENT_NAME: &str = "aiperf";
/// The scalar reward's name in `rewards` / `reward_stats` (the report row's
/// single verified reward).
const REWARD_KEY: &str = "reward";
/// The per-job `evals` key: Harbor's own `format_agent_evals_key` fallback
/// for a trial with no model or dataset source recorded (agent + `adhoc`),
/// so a consumer re-deriving the key from the written trial fields
/// reproduces the written key byte-for-byte.
const EVALS_KEY: &str = "aiperf__adhoc";

/// Why a Harbor export could not be written. Failures are typed; the refusal
/// paths never name a private task identity (the private refusal is
/// count-only, and `InconsistentRow` names only known-public ids, checked
/// after that refusal). A `Read` failure surfaces the report reader's
/// operator-facing diagnostics on the machine holding the run directory,
/// which may name run-directory paths that can embed raw task ids; no failure
/// names an endpoint URL, a model name, or a credential name or value.
#[derive(Debug, thiserror::Error)]
pub enum HarborExportError {
    /// The run directory could not be read (the report reader's typed failure).
    #[error("reading the run directory failed: {0}")]
    Read(#[from] ReportError),
    /// The run holds private task identities. The refusal is whole-export and
    /// pre-write, and names only the count — never an id.
    #[error(
        "the run holds private task identities (count: {0}); `eval export --format harbor` is a \
         public projection and refuses the export (a task exports only when the plan's dataset \
         visibility marks it public)"
    )]
    PrivateIdentity(usize),
    /// A report row whose reward, scored classification and score authority
    /// disagree: a corrupt run directory (the export never keeps an unearned
    /// reward). The row's task is named: the private-identity refusal has
    /// already passed by then, so the id is known public.
    #[error(
        "the report row for {task} repetition {repetition} is inconsistent ({detail}); the run \
         directory's results are inconsistent"
    )]
    InconsistentRow {
        /// The known-public task id.
        task: String,
        /// The repetition index.
        repetition: u32,
        /// Which invariant broke.
        detail: &'static str,
    },
    /// Scored rows under more than one score authority would pool them (the
    /// report's own never-pool rule applies to the export's rows too).
    #[error("scored report rows carry more than one score authority: {0}")]
    MixedAuthority(String),
    /// The planned trial set (`tasks × configured repetitions`) overflows or
    /// exceeds the report's own row bound: the run directory's plan is not one
    /// the report could have produced, so the export refuses it rather than
    /// materializing an unbounded matrix.
    #[error(
        "the planned trial set (tasks × configured repetitions) exceeds the report row bound \
         ({max}); the run directory's plan is inconsistent"
    )]
    PlannedTrialsOutOfBounds {
        /// The report's row bound the plan exceeded.
        max: usize,
    },
    /// A public task or profile id cannot name an output directory.
    #[error("the public id {0:?} is not a safe path segment (one [A-Za-z0-9._-]+ component)")]
    UnsafeSegment(String),
    /// A projected document failed the pinned writer's validation.
    #[error("the Harbor projection failed the pinned DTO validation: {0}")]
    InvalidProjection(HarborFormatError),
    /// The output path exists or is a symlink; exports are create-new and
    /// no-follow, so nothing was written.
    #[error("the output path {0} exists or is a symlink; export writes are create-new, no-follow")]
    OutputNotCreateNew(String),
    /// The output could not be written.
    #[error("writing the export under {0} failed: {1}")]
    OutputIo(String, std::io::ErrorKind),
}

impl From<OutputWriteError> for HarborExportError {
    fn from(error: OutputWriteError) -> Self {
        match error {
            OutputWriteError::NotCreateNew(path) => Self::OutputNotCreateNew(path),
            OutputWriteError::Io(path, kind) => Self::OutputIo(path, kind),
        }
    }
}

/// What one export wrote.
#[derive(Debug)]
pub struct HarborExportSummary {
    /// The Harbor job tree's root directory.
    pub output_path: PathBuf,
    /// The endpoint profiles (job directories) written.
    pub jobs: u64,
    /// The planned trial set across all jobs (`n_total_trials`, tasks ×
    /// configured repetitions). A pending trial has no trial document, so this
    /// is not the number of trial directories written.
    pub trials: u64,
    /// The executed trials written as trial documents (`n_completed_trials`).
    pub completed_trials: u64,
    /// The planned trials the suite never ran (`n_pending_trials`).
    pub pending_trials: u64,
    /// The executed trials that ended in a non-scored outcome
    /// (`n_errored_trials`).
    pub errored_trials: u64,
    /// The total written byte count.
    pub bytes: u64,
}

/// Derive one deterministic, well-formed UUID (RFC 9562 version-8 layout over
/// a domain-separated HMAC-SHA256 under the run's report hash key). The key
/// is 32 OS-RNG bytes per `eval run`, kept by resume and regrade, so the ids
/// are unique per run and stable across re-export, resume and regrade —
/// Harbor's own per-instance semantics (a comparability-scoped id would be
/// shared by every comparable run, and Harbor's id-keyed consumers silently
/// drop a colliding second run). The key never prints: HMAC is a PRF, the
/// same pattern the report's keyed task pseudonyms and the trajectory redactor
/// already use under this key.
fn derive_uuid(key: &[u8; 32], domain: &str, material: &str) -> String {
    let mut message = domain.as_bytes().to_vec();
    message.push(0);
    message.extend_from_slice(material.as_bytes());
    let digest = crate::runs::reporting::id_hash::hmac_sha256(key, &message);
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&digest[..16]);
    bytes[6] = (bytes[6] & 0x0f) | 0x80; // version 8 (custom/name-based)
    bytes[8] = (bytes[8] & 0x3f) | 0x80; // RFC 4122 variant
    Uuid::from_bytes(bytes).to_string()
}

/// One projected trial's serialized `result.json` and `config.json` plus its
/// directory name. `lock_bytes` is the pinned `HarborTrialLock` projection, present
/// only when the suite plan records the member's Harbor task-content digest
/// (the seed plan shape records none, and a digest is never fabricated).
struct TrialDocument {
    directory: String,
    bytes: Vec<u8>,
    config_bytes: Vec<u8>,
    lock_bytes: Option<Vec<u8>>,
}

/// One profile's projected job: the serialized `result.json` and
/// `config.json` plus its executed trials and the job statistics the summary
/// reports.
struct JobDocument {
    profile: String,
    job_bytes: Vec<u8>,
    config_bytes: Vec<u8>,
    trials: Vec<TrialDocument>,
    n_total_trials: u64,
    n_completed_trials: u64,
    n_pending_trials: u64,
    n_errored_trials: u64,
}

/// The job-level `config.json` projection: the pinned Harbor v0.23.0
/// `JobConfig` shape (harbor-framework/harbor @ 1e5c5c6db),
/// restricted to the fields the projection
/// states honestly. Harbor writes its own `config.json` with
/// `model_dump_json(indent=4, exclude_defaults=True)`; every field omitted
/// here is Harbor-defaulted at validation (`jobs_dir`, `install_only`, the
/// timeout multipliers, `debug`, `n_concurrent_trials`, `quiet`, `retry`,
/// `metrics`, `user_agent`, `datasets`, `artifacts`, the extra-instruction
/// lists and `source_jobs`). `datasets` stays empty: the run's dataset has no
/// recorded public name (its identity is the lock digest, carried per task as
/// the trial result's package ref), so the selected public members are listed
/// under `tasks` — the same identities the trial configs record. Both the
/// viewer's summary reads (`agents`, `datasets`/`tasks`, `environment.type`)
/// and `harbor upload`'s `JobConfig.model_validate_json` gate accept this
/// shape. Deserialize exists for the round-trip tests.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[serde(rename = "JobConfigProjection")]
struct HarborJobConfigProjection {
    /// The job name: the endpoint profile id (also the job directory name).
    job_name: String,
    /// Repetitions per task: the run's configured count (pass@k's k).
    n_attempts: u32,
    /// The producing agent; the endpoint's model name stays redacted.
    agents: Vec<AgentConfig>,
    /// The run's selected public task members (sorted, deduplicated).
    tasks: Vec<TaskConfig>,
    /// The neutral environment block, matching the trial configs.
    environment: EnvironmentConfig,
    /// The neutral verifier block, matching the trial configs.
    verifier: VerifierConfig,
}

/// The pinned `TaskLock.type` literal (harbor-framework/harbor @ 1e5c5c6db —
/// the lock contract is byte-identical at
/// the upload oracle bfc6c005e9). The projection's tasks are always packages:
/// the same identity the trial result's `task_id` records.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[serde(rename = "TaskLockType")]
enum HarborTaskLockType {
    /// Local task path.
    Local,
    /// Git task.
    Git,
    /// Registry package task.
    Package,
}

/// The per-trial `lock.json` task block: the pinned `TaskLock` shape
/// restricted to the fields the run records truthfully — the
/// public member name, the package kind, and the suite plan's per-member
/// Harbor task-content SHA-256 with the pin's `sha256:` prefix
/// (`_validate_digest`). `version`, `source`, `path`,
/// `git_url` and `git_commit_id` have no truthful recorded source in the run
/// directory and stay absent (pydantic defaults them to `None`).
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[serde(rename = "TaskLockProjection")]
struct HarborTaskLockProjection {
    /// The public task member name (the trial config's `task.name`).
    name: String,
    /// The pinned task kind literal.
    r#type: HarborTaskLockType,
    /// `sha256:<64 lowercase hex>` — the recorded Harbor task-content digest.
    digest: String,
}

/// The per-trial `lock.json` verifier block: the pinned `VerifierLock` shape,
/// the trial's `VerifierConfig` fields plus the resolved
/// environment mode. Field-for-field the trial config's verifier block (the
/// pinned DTO's own skip rules), with `environment_mode` absent when the run
/// recorded no verify posture.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[serde(rename = "VerifierLockProjection")]
struct HarborVerifierLockProjection {
    /// Override timeout.
    override_timeout_sec: Option<FiniteF64>,
    /// Maximum timeout.
    max_timeout_sec: Option<FiniteF64>,
    /// Optional log inclusion patterns.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    include_logs: Vec<String>,
    /// Optional log exclusion patterns.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    exclude_logs: Vec<String>,
    /// Optional environment variables.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    env: BTreeMap<String, String>,
    /// Optional plugin path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    import_path: Option<String>,
    /// Plugin arguments.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    kwargs: BTreeMap<String, serde_json::Value>,
    /// Disable verification.
    disable: bool,
    /// The run's recorded verify topology (absent when unrecorded).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    environment_mode: Option<VerifierEnvironmentMode>,
}

/// The per-trial `lock.json` projection: the pinned Harbor v0.23.0
/// `HarborTrialLock` shape, restricted to the fields the
/// projection states honestly. `harbor upload` requires the file per trial
/// (`_read_trial_lock_for_upload`) and consumes
/// `task.digest` as the trial's content hash plus the whole
/// document as the stored lock; every other field
/// pydantic-defaults (the timeout multipliers to `None`, `install_only` to
/// `false`, the instruction/skill/compose lists and `user_agent`,
/// `source_trial` and the bridge blocks to empty or `None`). The projection
/// writes `install_only` and `timeout_multiplier` explicitly (the neutral
/// values the trial config records), and the agent, environment and verifier
/// blocks are exactly the trial config's — the same rule the pin's own
/// `build_trial_lock` follows. Deserialize exists for the
/// round-trip tests.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[serde(rename = "TrialLockProjection")]
struct HarborTrialLockProjection {
    /// The pinned lock format version.
    schema_version: u32,
    /// The task identity and recorded content digest.
    task: HarborTaskLockProjection,
    /// Installation-only flag (the trial config's neutral value).
    install_only: bool,
    /// Global timeout multiplier (the trial config's neutral value).
    timeout_multiplier: FiniteF64,
    /// The producing agent block, identical to the trial config's.
    agent: AgentConfig,
    /// The neutral environment block, identical to the trial config's.
    environment: EnvironmentConfig,
    /// The verifier block plus the recorded verify topology.
    verifier: HarborVerifierLockProjection,
}

/// The report row's stable exception code: the classification's reason label
/// (the closed snake_case vocabulary). Only an executed row is projected, so
/// the code is always a real classification reason, never the reader's
/// `not_run` placeholder marker.
fn exception_code(rep: &RepData) -> String {
    // The kind fallback is defensive: `classification_reason` returns Some
    // for every non-Scored variant today, and this is only called for those.
    crate::runs::reporting::classification_reason(&rep.classification).unwrap_or_else(|| {
        crate::model::report::run_report::classification_kind(&rep.classification).to_owned()
    })
}

/// The run's recorded verify topology as Harbor's verifier environment mode:
/// `fresh` verify ran in a new container (`Separate`), `in_place` in the
/// agent's own container (`Shared` — stock Harbor's pinned default
/// topology). An unrecorded posture (the seed plan shape) exports as absent.
/// This is a topology label only: `fresh_verify` is AIPerf's state-clean
/// mode and is never Harbor harness parity.
fn verifier_mode(plan: &PlanView) -> Option<VerifierEnvironmentMode> {
    // The comparability document carries the serialized VerifyMode spelling;
    // an unrecorded or unrecognized posture exports as absent.
    let mode = plan.comparability.get("verify").and_then(|spelling| {
        serde_json::from_value::<VerifyMode>(serde_json::Value::String(spelling.clone())).ok()
    })?;
    match mode {
        VerifyMode::Fresh => Some(VerifierEnvironmentMode::Separate),
        VerifyMode::InPlace => Some(VerifierEnvironmentMode::Shared),
        VerifyMode::Authored => None,
    }
}

/// The agent token usage from the row's folded counters, when the agent ran.
fn agent_context(rep: &RepData) -> Option<AgentContext> {
    let counters = rep.counters?;
    Some(AgentContext {
        n_input_tokens: Some(
            counters
                .uncached_input_tokens
                .saturating_add(counters.cached_input_tokens),
        ),
        n_cache_tokens: Some(counters.cached_input_tokens),
        n_output_tokens: Some(counters.output_tokens),
        cost_usd: None,
        model_usage: None,
        rollout_details: None,
        metadata: None,
    })
}

/// The neutral agent block shared by the trial and job config projections:
/// the producing product's name, with every Protected or run-specific field
/// dropped — no import path, model name (the report canary class), concurrency
/// override, skill, log selector, plugin kwarg, `env` entry or MCP server.
fn projected_agent() -> AgentConfig {
    AgentConfig {
        name: Some(AGENT_NAME.to_owned()),
        import_path: None,
        model_name: None,
        n_concurrent: None,
        concurrency_group: None,
        skills: Vec::new(),
        override_timeout_sec: None,
        override_setup_timeout_sec: None,
        max_timeout_sec: None,
        resume_trajectory: false,
        load_trajectory: None,
        extra_allowed_hosts: Vec::new(),
        include_logs: Vec::new(),
        exclude_logs: Vec::new(),
        kwargs: BTreeMap::new(),
        env: BTreeMap::new(),
        mcp_servers: Vec::new(),
    }
}

/// The neutral environment block shared by the trial and job config
/// projections: no provider type, build/delete overrides, resource overrides,
/// mounts, Compose overlays, `env` map, kwargs or host allowlist.
fn projected_environment() -> EnvironmentConfig {
    EnvironmentConfig {
        r#type: None,
        import_path: None,
        force_build: false,
        delete: false,
        cpu_enforcement_policy: "auto".to_owned(),
        memory_enforcement_policy: "auto".to_owned(),
        override_cpus: None,
        override_memory_mb: None,
        override_storage_mb: None,
        override_gpus: None,
        override_tpu: None,
        mounts: None,
        extra_docker_compose: Vec::new(),
        env: BTreeMap::new(),
        kwargs: BTreeMap::new(),
        extra_allowed_hosts: Vec::new(),
    }
}

/// The neutral verifier block shared by the trial and job config projections:
/// no timeout override, log selector, `env` entry, import path or kwargs.
fn projected_verifier() -> VerifierConfig {
    VerifierConfig {
        override_timeout_sec: None,
        max_timeout_sec: None,
        include_logs: Vec::new(),
        exclude_logs: Vec::new(),
        env: BTreeMap::new(),
        import_path: None,
        kwargs: BTreeMap::new(),
        disable: false,
    }
}

/// The projected trial configuration: the pinned shape with every Protected
/// field dropped — no task path, Git URL, download directory, plugin kwargs,
/// `env` map, artifact selector, instruction text or timeout override. The
/// task is named by its public id; required string fields carry the fixed
/// placeholder.
fn projected_config(task_id: &str, trial_name: &str, job_id: &str) -> HarborTrialConfig {
    HarborTrialConfig {
        task: TaskConfig {
            path: None,
            git_url: None,
            git_commit_id: None,
            name: Some(task_id.to_owned()),
            r#ref: None,
            overwrite: false,
            download_dir: None,
            source: None,
        },
        trial_name: trial_name.to_owned(),
        trials_dir: REDACTED_URI.to_owned(),
        install_only: false,
        // The neutral multiplier: the run's real timeout policy is not a
        // report-row field. `new` fails only on a non-finite value, and 1.0
        // is finite by construction.
        timeout_multiplier: FiniteF64::ONE,
        agent_timeout_multiplier: None,
        verifier_timeout_multiplier: None,
        agent_setup_timeout_multiplier: None,
        environment_build_timeout_multiplier: None,
        agent: projected_agent(),
        user_agent: None,
        environment: projected_environment(),
        verifier: projected_verifier(),
        artifacts: Vec::new(),
        extra_instruction_paths: Vec::new(),
        extra_instructions: Vec::new(),
        job_id: Some(job_id.to_owned()),
        source_trial: None,
    }
}

/// The projected job-level `config.json`: the run's public task members as
/// the pinned `TaskConfig` shape (the same identity each trial config
/// records), the producing agent, the configured repetitions and the neutral
/// environment/verifier blocks. Serialization is infallible in practice (the
/// shapes contain only validated-safe strings and `FiniteF64` values); a
/// failure maps onto the projection-validation failure vocabulary.
fn projected_job_config(plan: &PlanView, profile: &str) -> Result<Vec<u8>, HarborExportError> {
    let tasks = plan
        .task_ids
        .iter()
        .map(|task_id| {
            plan.task_names
                .get(task_id)
                .map(String::as_str)
                .unwrap_or(task_id)
        })
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(|name| TaskConfig {
            path: None,
            git_url: None,
            git_commit_id: None,
            name: Some(name.to_owned()),
            r#ref: None,
            overwrite: false,
            download_dir: None,
            source: None,
        })
        .collect();
    let config = HarborJobConfigProjection {
        job_name: profile.to_owned(),
        n_attempts: plan.configured_repetitions,
        agents: vec![projected_agent()],
        tasks,
        environment: projected_environment(),
        verifier: projected_verifier(),
    };
    let mut bytes = serde_json::to_vec(&config)
        .map_err(|_| HarborExportError::InvalidProjection(HarborFormatError::InvalidDocument))?;
    bytes.push(b'\n');
    Ok(bytes)
}

/// The projected trial `lock.json`: the pinned `HarborTrialLock` projection over
/// the trial's config blocks, the public member name and the suite plan's
/// per-member Harbor task-content SHA-256. The digest must satisfy the pin's
/// `_validate_digest` (`sha256:<64 lowercase hex>`): the suite
/// plan writer records only validated member digests, so a malformed recorded
/// value is a corrupt run directory and fails the projection closed (never a
/// rewritten or fabricated digest). Serialization is infallible in practice
/// (validated-safe strings and `FiniteF64` values only); a failure maps onto
/// the projection-validation failure vocabulary.
fn projected_lock(
    config: &HarborTrialConfig,
    task_name: &str,
    task_checksum: &str,
    mode: Option<VerifierEnvironmentMode>,
) -> Result<Vec<u8>, HarborExportError> {
    if !crate::model::wire::image::is_sha256_hex(task_checksum) {
        return Err(HarborExportError::InvalidProjection(
            HarborFormatError::InvalidDocument,
        ));
    }
    let lock = HarborTrialLockProjection {
        schema_version: 2,
        task: HarborTaskLockProjection {
            name: task_name.to_owned(),
            r#type: HarborTaskLockType::Package,
            digest: format!("sha256:{task_checksum}"),
        },
        install_only: config.install_only,
        timeout_multiplier: config.timeout_multiplier,
        agent: config.agent.clone(),
        environment: config.environment.clone(),
        verifier: HarborVerifierLockProjection {
            override_timeout_sec: config.verifier.override_timeout_sec,
            max_timeout_sec: config.verifier.max_timeout_sec,
            include_logs: config.verifier.include_logs.clone(),
            exclude_logs: config.verifier.exclude_logs.clone(),
            env: config.verifier.env.clone(),
            import_path: config.verifier.import_path.clone(),
            kwargs: config.verifier.kwargs.clone(),
            disable: config.verifier.disable,
            environment_mode: mode,
        },
    };
    let mut bytes = serde_json::to_vec(&lock)
        .map_err(|_| HarborExportError::InvalidProjection(HarborFormatError::InvalidDocument))?;
    bytes.push(b'\n');
    Ok(bytes)
}

/// One projected trial: the serialized document plus the validated verified
/// reward (converted once at projection time, so the job statistics never
/// re-validate).
struct TrialProjection {
    document: TrialDocument,
    /// The row's verified reward as written into the document.
    reward: Option<FiniteF64>,
}

/// Project one report row into its pinned trial document. `task_checksum` is
/// the suite plan's per-member Harbor-compatible task SHA-256 (the seed plan
/// shape records no checksum and exports an empty one).
fn project_trial(
    plan: &PlanView,
    task_id: &str,
    rep: &RepData,
    job_id: &str,
    run_version: &str,
    mode: Option<VerifierEnvironmentMode>,
) -> Result<TrialProjection, HarborExportError> {
    let trial_name = format!("{task_id}__rep-{}", rep.repetition);
    if !crate::model::wire::task::identity::is_safe_task_name(&trial_name) {
        return Err(HarborExportError::UnsafeSegment(trial_name));
    }
    let id = derive_uuid(
        &plan.hash_key,
        "aiperf:eval-export-harbor:trial:v1",
        &format!("{job_id}\0{task_id}\0{}", rep.repetition),
    );
    // Verified rewards only (never a fake 0): the reader carries a reward
    // only for a scored row backed by a Verified outcome — a scored 0 is a
    // real, written zero, and every unverified or unscored row is absent.
    // Every other combination is a corrupt run directory, refused
    // fail-closed rather than projected.
    let (verifier_result, verified_reward) = match (&rep.classification, rep.reward) {
        (TrialClassification::Scored { authority, .. }, Some(reward)) => {
            if *authority == Authority::Unverified {
                // Only a corrupt results.jsonl can carry this:
                // `classify_trial` folds an unverified authority to
                // excluded/invalid_verifier.
                return Err(HarborExportError::InconsistentRow {
                    task: task_id.to_owned(),
                    repetition: rep.repetition,
                    detail: "an unverified authority claims a score",
                });
            }
            let reward = FiniteF64::new(reward).map_err(HarborExportError::InvalidProjection)?;
            (
                Some(VerifierResult {
                    rewards: Some(BTreeMap::from([(REWARD_KEY.to_owned(), reward)])),
                }),
                Some(reward),
            )
        }
        // A scored classification implies the verified reward existed at
        // write time (`classify_trial`); its absence is corrupt.
        (TrialClassification::Scored { .. }, None) => {
            return Err(HarborExportError::InconsistentRow {
                task: task_id.to_owned(),
                repetition: rep.repetition,
                detail: "a scored row carries no verified reward",
            });
        }
        (_, None) => (None, None),
        (_, Some(_)) => {
            return Err(HarborExportError::InconsistentRow {
                task: task_id.to_owned(),
                repetition: rep.repetition,
                detail: "a non-scored row carries a reward",
            });
        }
    };
    // Stable codes only, no diagnostics: the pinned `exception_message` /
    // `exception_traceback` fields stay empty by construction.
    let exception_info = match &rep.classification {
        TrialClassification::Scored { .. } => None,
        _ => Some(ExceptionInfo {
            exception_type: exception_code(rep),
            exception_message: String::new(),
            exception_traceback: String::new(),
            occurred_at: UNRECORDED_TIME.to_owned(),
        }),
    };
    // Trial paths and UUIDs bind the distinct execution id, while Harbor's
    // benchmark task identity retains the authored member name.
    let task_name = plan
        .task_names
        .get(task_id)
        .map(String::as_str)
        .unwrap_or(task_id);
    // The trial directory's `config.json` is exactly the pinned config the
    // result document embeds (Harbor's trial layout; the viewer
    // scanner and the upload archive both read the standalone file).
    let config = projected_config(task_name, &trial_name, job_id);
    let mut config_bytes = serde_json::to_vec(&config)
        .map_err(|_| HarborExportError::InvalidProjection(HarborFormatError::InvalidDocument))?;
    config_bytes.push(b'\n');
    // The per-trial `lock.json` `harbor upload` requires. A suite plan
    // records a digest for every member (the reader keys `task_checksums` by
    // every planned task id), so a recorded value — including an empty
    // string — that fails the pin's `_validate_digest` format rule is a
    // corrupt run directory and fails the whole export closed before anything
    // is written. Only a genuinely absent digest (the seed plan shape records
    // no member digests at all) omits the lock: a digest is never fabricated,
    // and such a trial stays non-uploadable under the pin's own missing-lock
    // refusal.
    let lock_bytes = match plan.task_checksums.get(task_id) {
        Some(checksum) => Some(projected_lock(&config, task_name, checksum, mode)?),
        None => None,
    };
    let trial = HarborTrialResult {
        id,
        task_name: task_name.to_owned(),
        trial_name: trial_name.clone(),
        trial_uri: REDACTED_URI.to_owned(),
        // The task's public identity: the locked Harbor dataset member name
        // (the run's lock digest pins the release when the suite plan
        // records one). Never a Local path and never a Git URL — host paths
        // and URIs are Protected.
        task_id: HarborTaskId::Package(HarborPackageTaskId {
            org: "harbor".to_owned(),
            name: task_name.to_owned(),
            r#ref: plan.comparability.get("lock_sha256").cloned(),
        }),
        source: None,
        task_checksum: plan
            .task_checksums
            .get(task_id)
            .cloned()
            .unwrap_or_default(),
        config,
        agent_info: AgentInfo {
            name: AGENT_NAME.to_owned(),
            version: run_version.to_owned(),
            model_info: None,
        },
        agent_result: agent_context(rep),
        verifier_result,
        verifier_environment_mode: mode,
        exception_info,
        started_at: None,
        finished_at: None,
        environment_setup: None,
        agent_setup: None,
        agent_execution: None,
        verifier: None,
        step_results: None,
    };
    let mut bytes = Vec::new();
    write_trial_result(&trial, &mut bytes).map_err(HarborExportError::InvalidProjection)?;
    bytes.push(b'\n');
    Ok(TrialProjection {
        document: TrialDocument {
            directory: trial_name,
            bytes,
            config_bytes,
            lock_bytes,
        },
        reward: verified_reward,
    })
}

/// The reward value's map key, rendered the way pinned Harbor's JSON writes a
/// float key (shortest round-trip: `1.0`, `0.75`); the pinned reader's
/// validation accepts any finite rendering.
fn render_reward_key(value: FiniteF64) -> String {
    serde_json::Number::from_f64(value.get())
        .map(|number| number.to_string())
        .unwrap_or_default()
}

/// Project one profile's reader data into its job document, accumulating the
/// job statistics with Harbor's own `increment` semantics over the trials the
/// suite actually ran: a trial counts into `n_trials` when it carries rewards,
/// into `n_errors` (and the job's `n_errored_trials`) when it carries
/// exception evidence, and its token totals into the job sums.
///
/// The job is projected as the complete planned trial set — `tasks × configured
/// repetitions` — so `n_total_trials` is Harbor's planned total
/// (`len(trial_configs)`, `job.py:1094`) and agrees with the job config's
/// `n_attempts`. Only an executed trial (`RepData::recorded`) is written as a
/// trial document: a repetition the suite never ran has no `TrialResult` in
/// Harbor either, so it stays in `n_pending_trials` and never appears as a
/// trial directory. Pinned Harbor increments only for a trial that produced a
/// `TrialResult` and leaves a never-started trial pending
/// (`result.py:119-121,132-133`).
fn project_job(
    plan: &PlanView,
    profile: &str,
    tasks: &[TaskData],
) -> Result<JobDocument, HarborExportError> {
    if !crate::model::wire::trial::identity::is_safe_path_segment(profile) {
        return Err(HarborExportError::UnsafeSegment(profile.to_owned()));
    }
    // The report's never-pool rule applies to the export's rows too, scoped
    // per profile like the report's own aggregation: one job's statistics
    // never pool two score authorities.
    let mut authorities = BTreeSet::new();
    for task in tasks {
        for rep in &task.repetitions {
            if let TrialClassification::Scored { authority, .. } = &rep.classification {
                authorities.insert(
                    serde_json::to_value(authority)
                        .ok()
                        .and_then(|value| value.as_str().map(str::to_owned))
                        .unwrap_or_default(),
                );
            }
        }
    }
    if authorities.len() > 1 {
        return Err(HarborExportError::MixedAuthority(
            authorities.into_iter().collect::<Vec<_>>().join(", "),
        ));
    }
    let job_id = derive_uuid(&plan.hash_key, "aiperf:eval-export-harbor:job:v1", profile);
    // agent_info.version is the run's recorded AIPerf version (the producing
    // build), or the exporting build's when the plan predates the field.
    let run_version = plan
        .comparability
        .get("aiperf")
        .cloned()
        .unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_owned());
    let mode = verifier_mode(plan);

    let mut trials = Vec::new();
    let mut evals = AgentDatasetStats::default();
    // The planned trial set is `tasks × configured repetitions`, the same
    // product the report bounds at `MAX_REPORT_ROWS`; a plan outside that
    // bound is not one the report could have produced, so the export refuses
    // it rather than materializing an unbounded matrix.
    let n_total_trials = tasks
        .len()
        .checked_mul(plan.configured_repetitions as usize)
        .filter(|planned| *planned <= MAX_REPORT_ROWS)
        .ok_or(HarborExportError::PlannedTrialsOutOfBounds {
            max: MAX_REPORT_ROWS,
        })? as u64;
    let mut n_completed_trials = 0_u64;
    let mut n_errored_trials = 0_u64;
    let mut n_retries = 0_u64;
    let mut n_input_tokens = 0_u64;
    let mut n_cache_tokens = 0_u64;
    let mut n_output_tokens = 0_u64;
    let mut any_tokens = false;
    for task in tasks {
        for rep in &task.repetitions {
            // A repetition the suite never ran has no `TrialResult`: it stays
            // pending and writes no trial directory (Harbor's own shape).
            if !rep.recorded {
                continue;
            }
            // The reader refuses an out-of-plan repetition; the derive path
            // does not, so the projection holds the planned-matrix bound here
            // too rather than counting a trial outside `n_total_trials`.
            if rep.repetition >= plan.configured_repetitions {
                return Err(HarborExportError::InconsistentRow {
                    task: task.raw_id.clone(),
                    repetition: rep.repetition,
                    detail: "a repetition index is outside the planned matrix",
                });
            }
            let projection = project_trial(plan, &task.raw_id, rep, &job_id, &run_version, mode)?;
            n_completed_trials = n_completed_trials.saturating_add(1);
            if let Some(reward) = projection.reward {
                evals.n_trials = evals.n_trials.saturating_add(1);
                evals
                    .reward_stats
                    .entry(REWARD_KEY.to_owned())
                    .or_default()
                    .entry(render_reward_key(reward))
                    .or_default()
                    .push(projection.document.directory.clone());
            }
            if !matches!(rep.classification, TrialClassification::Scored { .. }) {
                evals
                    .exception_stats
                    .entry(exception_code(rep))
                    .or_default()
                    .push(projection.document.directory.clone());
                evals.n_errors = evals.n_errors.saturating_add(1);
                n_errored_trials = n_errored_trials.saturating_add(1);
            }
            if let Some(counters) = &rep.counters {
                any_tokens = true;
                n_input_tokens = n_input_tokens.saturating_add(
                    counters
                        .uncached_input_tokens
                        .saturating_add(counters.cached_input_tokens),
                );
                n_cache_tokens = n_cache_tokens.saturating_add(counters.cached_input_tokens);
                n_output_tokens = n_output_tokens.saturating_add(counters.output_tokens);
            }
            if let TrialClassification::InfrastructureFailed { trials, .. } = &rep.classification {
                n_retries = n_retries.saturating_add(u64::from(trials.saturating_sub(1)));
            }
            trials.push(projection.document);
        }
    }

    // `pass_at_k` and `metrics` stay empty: derived statistics are owned by
    // the report (`report.json`), never re-estimated by an export. A job
    // with no executed trial has no `evals` entry at all, matching pinned
    // Harbor's setdefault-on-increment.
    let stats = HarborJobStats {
        n_completed_trials,
        n_errored_trials,
        n_running_trials: 0,
        n_pending_trials: n_total_trials.saturating_sub(n_completed_trials),
        n_cancelled_trials: 0,
        n_retries,
        evals: if n_completed_trials == 0 {
            BTreeMap::new()
        } else {
            BTreeMap::from([(EVALS_KEY.to_owned(), evals)])
        },
        n_input_tokens: any_tokens.then_some(n_input_tokens),
        n_cache_tokens: any_tokens.then_some(n_cache_tokens),
        n_output_tokens: any_tokens.then_some(n_output_tokens),
        cost_usd: None,
    };
    let job = HarborJobResult {
        id: job_id,
        started_at: UNRECORDED_TIME.to_owned(),
        updated_at: None,
        finished_at: None,
        n_total_trials,
        stats,
        trial_results: Vec::new(),
    };
    let mut job_bytes = Vec::new();
    write_job_result(&job, &mut job_bytes).map_err(HarborExportError::InvalidProjection)?;
    job_bytes.push(b'\n');
    let config_bytes = projected_job_config(plan, profile)?;
    Ok(JobDocument {
        profile: profile.to_owned(),
        job_bytes,
        config_bytes,
        trials,
        n_total_trials,
        n_completed_trials,
        n_pending_trials: n_total_trials.saturating_sub(n_completed_trials),
        n_errored_trials,
    })
}

/// Build every job document in memory. Nothing is written here: the private
/// identity refusal and every validation failure happen before the output
/// tree exists (a refused export writes nothing).
fn build_documents(data: &RunData) -> Result<Vec<JobDocument>, HarborExportError> {
    // The public-projection refusal, whole-export and pre-write: one private
    // task identity fails the export. The error names only the count, never
    // an id (the reader's own error posture).
    let private = data
        .plan
        .task_ids
        .iter()
        .filter(|task_id| !data.plan.is_public(task_id))
        .count();
    if private > 0 {
        return Err(HarborExportError::PrivateIdentity(private));
    }
    let mut jobs = Vec::with_capacity(data.profiles.len());
    for (profile, profile_data) in &data.profiles {
        jobs.push(project_job(&data.plan, profile, &profile_data.tasks)?);
    }
    Ok(jobs)
}

/// Write the projected tree: the create-new job root, then each file
/// create-new and no-follow with an fsync. A failure after the root was
/// created removes the partial tree (this call created it) — and the
/// `exports/` directory too when this call created it — so a failed export
/// leaves nothing behind.
fn write_tree(
    run_dir: &Path,
    output: Option<&Path>,
    jobs: &[JobDocument],
) -> Result<(PathBuf, u64), HarborExportError> {
    let (root, created_exports) = match output {
        Some(path) => (path.to_owned(), false),
        None => {
            let (exports, created) = ensure_exports_dir(run_dir)?;
            (exports.join("harbor"), created)
        }
    };
    // Create-new: mkdir fails when the path already exists, including as a
    // symlink, and fails when an explicit `-o` parent is missing.
    if let Err(error) = fs::create_dir(&root) {
        // The root was not created, so it is never touched here; only the
        // `exports/` parent this call created (still empty) is removed.
        if created_exports {
            let _ = fs::remove_dir(run_dir.join("exports"));
        }
        return Err(match error.kind() {
            std::io::ErrorKind::AlreadyExists => {
                HarborExportError::OutputNotCreateNew(root.display().to_string())
            }
            _ => HarborExportError::OutputIo(root.display().to_string(), error.kind()),
        });
    }
    let mut bytes = 0_u64;
    if let Err(error) = write_jobs(&root, jobs, &mut bytes) {
        // The root exists and was created by this call, so the partial tree
        // is removed; a self-created `exports/` parent goes with it.
        let _ = fs::remove_dir_all(&root);
        if created_exports {
            // `remove_dir` (not `remove_dir_all`): it succeeds only on an
            // empty directory — the one this call created and just emptied.
            let _ = fs::remove_dir(run_dir.join("exports"));
        }
        return Err(error);
    }
    Ok((root, bytes))
}

/// Write each job directory (`<root>/<profile>/config.json` and
/// `result.json`, plus one `<task>__rep-<n>/` directory per trial holding the
/// trial's `config.json` and `result.json`, and its `lock.json` when the plan
/// recorded the member's Harbor task-content digest).
fn write_jobs(
    root: &Path,
    jobs: &[JobDocument],
    bytes_written: &mut u64,
) -> Result<(), HarborExportError> {
    let mut trials_written = 0_u64;
    for job in jobs {
        let job_dir = root.join(&job.profile);
        fs::create_dir(&job_dir).map_err(|error| {
            HarborExportError::OutputIo(job_dir.display().to_string(), error.kind())
        })?;
        write_file_create_new(&job_dir.join("config.json"), &job.config_bytes)?;
        *bytes_written = bytes_written.saturating_add(job.config_bytes.len() as u64);
        write_file_create_new(&job_dir.join("result.json"), &job.job_bytes)?;
        *bytes_written = bytes_written.saturating_add(job.job_bytes.len() as u64);
        for trial in &job.trials {
            let trial_dir = job_dir.join(&trial.directory);
            fs::create_dir(&trial_dir).map_err(|error| {
                HarborExportError::OutputIo(trial_dir.display().to_string(), error.kind())
            })?;
            write_file_create_new(&trial_dir.join("config.json"), &trial.config_bytes)?;
            *bytes_written = bytes_written.saturating_add(trial.config_bytes.len() as u64);
            write_file_create_new(&trial_dir.join("result.json"), &trial.bytes)?;
            *bytes_written = bytes_written.saturating_add(trial.bytes.len() as u64);
            if let Some(lock_bytes) = &trial.lock_bytes {
                write_file_create_new(&trial_dir.join("lock.json"), lock_bytes)?;
                *bytes_written = bytes_written.saturating_add(lock_bytes.len() as u64);
            }
            trials_written += 1;
            tracing::debug!(
                format = "harbor",
                profile = %job.profile,
                trial = %trial.directory,
                lock = trial.lock_bytes.is_some(),
                "eval export: trial written"
            );
            // Exports are fast: batch the user-visible progress line.
            if trials_written.is_multiple_of(100) {
                tracing::info!(
                    format = "harbor",
                    trials_written,
                    "eval export: trial progress"
                );
            }
        }
    }
    Ok(())
}

/// Export one eval run directory as the public Harbor projection
/// (`<DIR>/exports/harbor/` by default). The projection completes before the
/// output tree is created, so a refused export writes nothing.
pub fn export_harbor(
    run_dir: &Path,
    output: Option<&Path>,
) -> Result<HarborExportSummary, HarborExportError> {
    let started = std::time::Instant::now();
    tracing::info!(
        format = "harbor",
        run_dir = %run_dir.display(),
        "eval export: starting"
    );
    let data = crate::runs::reporting::reader::read_run_dir(run_dir)?;
    let jobs = build_documents(&data)?;
    let trials = jobs.iter().map(|job| job.n_total_trials).sum();
    let completed_trials = jobs.iter().map(|job| job.n_completed_trials).sum();
    let pending_trials = jobs.iter().map(|job| job.n_pending_trials).sum();
    let errored_trials = jobs.iter().map(|job| job.n_errored_trials).sum();
    let (output_path, bytes) = write_tree(run_dir, output, &jobs)?;
    let summary = HarborExportSummary {
        output_path,
        jobs: jobs.len() as u64,
        trials,
        completed_trials,
        pending_trials,
        errored_trials,
        bytes,
    };
    tracing::info!(
        format = "harbor",
        output = %summary.output_path.display(),
        jobs = summary.jobs,
        trials = summary.trials,
        completed_trials = summary.completed_trials,
        pending_trials = summary.pending_trials,
        errored_trials = summary.errored_trials,
        bytes = summary.bytes,
        elapsed_ms = started.elapsed().as_millis(),
        "eval export: export written"
    );
    Ok(summary)
}

#[cfg(test)]
mod tests {
    //! The projection's own coverage: the pinned-reader round-trip, the
    //! verified-reward/exception-code rules, the per-trial `lock.json` oracle
    //! validation, the private-identity refusal and the create-new
    //! discipline. The CLI-level proof (raw-byte canary scan, report-bytes
    //! NEGATIVE) lives in `test_eval_export_harbor.rs`.

    use super::*;
    use serde_json::{Value, json};

    /// The claim-2 canaries at unit level: the endpoint URL host, the model
    /// name, the `api_key_env` variable name, and the private host path in
    /// the task metadata.
    const CANARIES: [&str; 4] = [
        "canary-x7k9.internal.example",
        "canary-model-zx88-ultra",
        "CANARY_EXPORT_KEY_ZX88",
        "/home/canary-vault-zx88/private-task",
    ];

    /// Write a suite-shape run directory over one `bf16` profile: one scored
    /// pass, one scored (verified) zero, one excluded, one
    /// infrastructure-failed, one unscored, and one eligible task that never
    /// ran. The endpoint block and the dataset's task metadata carry the
    /// canaries.
    fn write_fixture_run(run_dir: &Path, visibility: Value) {
        let mut dataset = json!({
            "kind": "harbor",
            "lock": "fixtures.lock.json",
            "task_metadata": {
                "django__django-16379": { "checkout": "/home/canary-vault-zx88/private-task" }
            },
        });
        if let Value::Object(map) = &visibility {
            for (key, value) in map {
                dataset[key] = value.clone();
            }
        }
        let plan = json!({
            "schema": crate::capture::run_config::EVAL_SCHEMA_ID,
            "kind": "scheduled",
            "config": {
                "schema": crate::capture::run_config::EVAL_SCHEMA_ID,
                "dataset": dataset,
                "endpoint_profiles": {
                    "bf16": {
                        "type": "openai",
                        "urls": ["http://canary-x7k9.internal.example:9317/v1"],
                        "model": "canary-model-zx88-ultra",
                        "streaming": true,
                        "api_key_env": "CANARY_EXPORT_KEY_ZX88"
                    }
                },
                "agent": {
                    "kind": "native",
                    "preset": "aiperf-shell-v1",
                    "limits": { "model_calls": 250, "command_timeout_seconds": 60 },
                    "sampling": { "temperature": 0.7, "max_output_tokens": 4096 }
                },
                "sandbox": { "verify": "fresh", "verifier_egress": "authored" },
                "run": { "repetitions": 1, "order": "interleaved", "seed": 20261002 }
            },
            "lock_sha256": "ab".repeat(32),
            "selection_sha256": "cd".repeat(32),
            "tasks": [
                { "name": "django__django-16379", "ordinal": 0, "harbor_sha256": "00".repeat(32), "source_digest": "01".repeat(32), "normalized_package_digest": "02".repeat(32) },
                { "name": "django__django-15815", "ordinal": 1, "harbor_sha256": "10".repeat(32), "source_digest": "11".repeat(32), "normalized_package_digest": "12".repeat(32) },
                { "name": "sympy__sympy-20590", "ordinal": 2, "harbor_sha256": "20".repeat(32), "source_digest": "21".repeat(32), "normalized_package_digest": "22".repeat(32) },
                { "name": "scikit-learn__scikit-learn-14710", "ordinal": 3, "harbor_sha256": "30".repeat(32), "source_digest": "31".repeat(32), "normalized_package_digest": "32".repeat(32) },
                { "name": "astropy__astropy-12907", "ordinal": 4, "harbor_sha256": "40".repeat(32), "source_digest": "41".repeat(32), "normalized_package_digest": "42".repeat(32) },
                { "name": "psf__requests-1969", "ordinal": 5, "harbor_sha256": "50".repeat(32), "source_digest": "51".repeat(32), "normalized_package_digest": "52".repeat(32) }
            ],
            "agent_definition_digest": "ef".repeat(32),
            "aiperf": "0.13.0",
            "comparability_key": "0c".repeat(32),
            "report_hash_key": "42".repeat(32)
        });
        fs::write(
            run_dir.join("plan.json"),
            serde_json::to_vec_pretty(&plan).unwrap(),
        )
        .unwrap();
        let rows = [
            json!({"schema": "aiperf.eval.result/1", "endpoint_profile_id": "bf16", "task_id": "django__django-16379", "repetition_index": 0, "status": "finished", "classification": {"kind": "scored", "passed": true, "authority": "aiperf_verified"}, "reward": 1.0, "stop": "submitted"}),
            json!({"schema": "aiperf.eval.result/1", "endpoint_profile_id": "bf16", "task_id": "django__django-15815", "repetition_index": 0, "status": "finished", "classification": {"kind": "scored", "passed": false, "authority": "aiperf_verified"}, "reward": 0.0, "stop": "submitted"}),
            json!({"schema": "aiperf.eval.result/1", "endpoint_profile_id": "bf16", "task_id": "sympy__sympy-20590", "repetition_index": 0, "status": "finished", "classification": {"kind": "excluded", "reason": "cancelled"}, "stop": {"cancelled": {"source": "operator"}}}),
            json!({"schema": "aiperf.eval.result/1", "endpoint_profile_id": "bf16", "task_id": "scikit-learn__scikit-learn-14710", "repetition_index": 0, "status": "finished", "classification": {"kind": "infrastructure_failed", "cause": "container_lost", "trials": 2}}),
            json!({"schema": "aiperf.eval.result/1", "endpoint_profile_id": "bf16", "task_id": "astropy__astropy-12907", "repetition_index": 0, "status": "finished", "classification": {"kind": "unscored", "reason": "no_verifier_input"}, "stop": {"limit": {"limit": "model_calls"}}}),
        ];
        let mut out = String::new();
        for row in rows {
            out.push_str(&serde_json::to_string(&row).unwrap());
            out.push('\n');
        }
        fs::write(run_dir.join("results.jsonl"), out).unwrap();
        // The scored pass carries a trial.json with folded counters (and a
        // Protected task-metadata extra the export must drop).
        let trial = run_dir.join("trials/bf16/django__django-16379/rep-0/trial-0");
        fs::create_dir_all(&trial).unwrap();
        fs::write(
            trial.join("trial.json"),
            serde_json::to_vec_pretty(&json!({
                "task_id": "django__django-16379",
                "repetition_index": 0,
                "trial_index": 0,
                "stop": "submitted",
                "counters": {
                    "model_calls": 7,
                    "tool_calls": 6,
                    "uncached_input_tokens": 700,
                    "cached_input_tokens": 50,
                    "output_tokens": 140,
                    "format_errors": 0
                },
                "ledger": null,
                "trajectory": null,
                "task_metadata": { "checkout": "/home/canary-vault-zx88/private-task" }
            }))
            .unwrap(),
        )
        .unwrap();
    }

    /// A public fixture run, exported; returns (run dir, summary).
    fn export_public_run(root: &Path) -> (PathBuf, HarborExportSummary) {
        let run_dir = root.join("run");
        fs::create_dir(&run_dir).unwrap();
        write_fixture_run(&run_dir, json!({ "visibility": "public" }));
        let summary = export_harbor(&run_dir, None).expect("the public run exports");
        (run_dir, summary)
    }

    /// Snapshot every regular file under `root` as relative-path -> bytes.
    fn snapshot_tree(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
        let mut snapshot = BTreeMap::new();
        let mut pending = vec![root.to_owned()];
        while let Some(directory) = pending.pop() {
            for entry in fs::read_dir(&directory).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    pending.push(path);
                } else {
                    snapshot.insert(
                        path.strip_prefix(root).unwrap().to_owned(),
                        fs::read(&path).unwrap(),
                    );
                }
            }
        }
        snapshot
    }

    #[test]
    fn the_export_parses_with_the_pinned_readers() {
        let temp = tempfile::tempdir().unwrap();
        let (run_dir, summary) = export_public_run(temp.path());
        assert_eq!(summary.jobs, 1);
        assert_eq!(summary.trials, 6, "the planned trial set");
        assert_eq!(summary.completed_trials, 5, "the executed trials");
        assert_eq!(summary.pending_trials, 1, "the never-run task");
        assert_eq!(summary.errored_trials, 3);
        let root = run_dir.join("exports/harbor");
        assert_eq!(summary.output_path, root);
        // The job document parses with the pinned job reader.
        let job = crate::model::core::harbor_format::read_job_result(
            fs::read(root.join("bf16/result.json")).unwrap().as_slice(),
        )
        .expect("the job result parses with the pinned reader");
        assert_eq!(job.n_total_trials, 6);
        // Five trials executed; the sixth task never ran, so it stays pending
        // and writes no trial document.
        assert_eq!(job.stats.n_completed_trials, 5);
        assert_eq!(job.stats.n_pending_trials, 1);
        assert_eq!(job.stats.n_errored_trials, 3);
        assert_eq!(job.stats.n_retries, 1);
        assert_eq!(job.stats.n_input_tokens, Some(750));
        assert_eq!(job.stats.n_cache_tokens, Some(50));
        assert_eq!(job.stats.n_output_tokens, Some(140));
        let evals = &job.stats.evals[EVALS_KEY];
        assert_eq!(evals.n_trials, 2);
        assert_eq!(evals.n_errors, 3);
        assert!(evals.pass_at_k.is_empty() && evals.metrics.is_empty());
        assert_eq!(
            evals.reward_stats["reward"]["1.0"],
            vec!["django__django-16379__rep-0".to_owned()]
        );
        assert_eq!(
            evals.reward_stats["reward"]["0.0"],
            vec!["django__django-15815__rep-0".to_owned()]
        );
        assert_eq!(
            evals.exception_stats["container_lost"],
            vec!["scikit-learn__scikit-learn-14710__rep-0".to_owned()]
        );
        // A never-run repetition is pending, not an executed exception.
        assert!(
            !evals.exception_stats.contains_key("not_run"),
            "a pending trial never enters exception_stats"
        );
        // Every trial document parses with the pinned trial reader.
        for (index, (task, code)) in [
            ("django__django-16379", None),
            ("django__django-15815", None),
            ("sympy__sympy-20590", Some("cancelled")),
            ("scikit-learn__scikit-learn-14710", Some("container_lost")),
            ("astropy__astropy-12907", Some("no_verifier_input")),
        ]
        .into_iter()
        .enumerate()
        {
            let trial = crate::model::core::harbor_format::read_trial_result(
                fs::read(root.join(format!("bf16/{task}__rep-0/result.json")))
                    .unwrap()
                    .as_slice(),
            )
            .unwrap_or_else(|error| panic!("{task}'s trial result parses: {error}"));
            assert_eq!(trial.task_name, task);
            assert_eq!(trial.trial_name, format!("{task}__rep-0"));
            assert_eq!(trial.trial_uri, REDACTED_URI);
            // The suite plan's per-member Harbor checksum is the task
            // checksum, and the run's recorded lock digest pins the package
            // ref.
            assert_eq!(trial.task_checksum, format!("{index}0").repeat(32));
            assert_eq!(
                trial.task_id,
                HarborTaskId::Package(HarborPackageTaskId {
                    org: "harbor".to_owned(),
                    name: task.to_owned(),
                    r#ref: Some("ab".repeat(32)),
                })
            );
            assert_eq!(trial.config.job_id.as_deref(), Some(job.id.as_str()));
            assert_eq!(trial.agent_info.name, AGENT_NAME);
            assert_eq!(trial.agent_info.version, "0.13.0");
            assert!(trial.agent_info.model_info.is_none());
            assert_eq!(
                trial.verifier_environment_mode,
                Some(VerifierEnvironmentMode::Separate)
            );
            match code {
                None => assert!(trial.exception_info.is_none()),
                Some(code) => {
                    let exception = trial.exception_info.expect("the exception evidence");
                    assert_eq!(exception.exception_type, code);
                    assert!(exception.exception_message.is_empty());
                    assert!(exception.exception_traceback.is_empty());
                    assert_eq!(exception.occurred_at, UNRECORDED_TIME);
                }
            }
        }
        // A pending trial has no `TrialResult`: the never-run task writes no
        // trial directory, matching Harbor (its config claims the planned
        // trial, the tree carries only executed trials).
        assert!(
            !root.join("bf16/psf__requests-1969__rep-0").exists(),
            "a pending trial writes no trial directory"
        );
        // No trajectory file exists anywhere in the tree.
        let tree = snapshot_tree(&root);
        assert!(
            tree.keys()
                .all(|path| !path.to_string_lossy().contains("trajectory")),
            "no trajectory file is exported: {tree:?}"
        );
    }

    /// The job-level `config.json` round-trips through the pinned JobConfig
    /// projection and writes only pinned JobConfig field names — pydantic's
    /// default `extra="ignore"` would let a misspelled key validate while
    /// being silently dropped, so the written keys are checked against the
    /// pin's field list (harbor-framework/harbor @ 1e5c5c6db).
    #[test]
    fn the_job_config_round_trips_with_only_pinned_fields() {
        /// Every field name of the pinned `JobConfig` DTO.
        const PINNED_JOB_CONFIG_FIELDS: [&str; 24] = [
            "job_name",
            "jobs_dir",
            "n_attempts",
            "install_only",
            "timeout_multiplier",
            "agent_timeout_multiplier",
            "verifier_timeout_multiplier",
            "agent_setup_timeout_multiplier",
            "environment_build_timeout_multiplier",
            "debug",
            "n_concurrent_trials",
            "quiet",
            "retry",
            "environment",
            "verifier",
            "metrics",
            "agents",
            "user_agent",
            "datasets",
            "tasks",
            "artifacts",
            "extra_instruction_paths",
            "extra_instructions",
            "source_jobs",
        ];
        let temp = tempfile::tempdir().unwrap();
        let (run_dir, _) = export_public_run(temp.path());
        let bytes = fs::read(run_dir.join("exports/harbor/bf16/config.json")).unwrap();
        let value: Value = serde_json::from_slice(&bytes).unwrap();
        let object = value.as_object().expect("the job config is an object");
        for key in object.keys() {
            assert!(
                PINNED_JOB_CONFIG_FIELDS.contains(&key.as_str()),
                "{key} is not a pinned HarborJobConfig field"
            );
        }
        let config: HarborJobConfigProjection =
            serde_json::from_slice(&bytes).expect("the job config round-trips");
        assert_eq!(config.job_name, "bf16");
        assert_eq!(config.n_attempts, 1);
        assert_eq!(config.agents.len(), 1);
        assert_eq!(config.agents[0].name.as_deref(), Some(AGENT_NAME));
        assert!(
            config.agents[0].model_name.is_none(),
            "the model name stays redacted"
        );
        // The run's public members, sorted and deduplicated, under the same
        // identity the trial configs record.
        assert_eq!(
            config
                .tasks
                .iter()
                .map(|task| task.name.as_deref())
                .collect::<Vec<_>>(),
            vec![
                Some("astropy__astropy-12907"),
                Some("django__django-15815"),
                Some("django__django-16379"),
                Some("psf__requests-1969"),
                Some("scikit-learn__scikit-learn-14710"),
                Some("sympy__sympy-20590"),
            ]
        );
        assert!(!config.environment.delete);
        assert!(config.environment.r#type.is_none());
        assert!(!config.verifier.disable);
    }

    /// Every trial directory's `config.json` is exactly the pinned HarborTrialConfig
    /// the sibling `result.json` embeds: it deserializes under the pinned
    /// mirror's strict shape (`deny_unknown_fields`) and equals the pinned
    /// reader's view of the result document.
    #[test]
    fn the_trial_configs_match_the_embedded_pinned_configs() {
        let temp = tempfile::tempdir().unwrap();
        let (run_dir, _) = export_public_run(temp.path());
        let root = run_dir.join("exports/harbor/bf16");
        for task in [
            "django__django-16379",
            "django__django-15815",
            "sympy__sympy-20590",
            "scikit-learn__scikit-learn-14710",
            "astropy__astropy-12907",
        ] {
            let trial_dir = root.join(format!("{task}__rep-0"));
            let config: HarborTrialConfig =
                serde_json::from_slice(&fs::read(trial_dir.join("config.json")).unwrap())
                    .unwrap_or_else(|error| panic!("{task}'s config.json parses: {error}"));
            let trial = crate::model::core::harbor_format::read_trial_result(
                fs::read(trial_dir.join("result.json")).unwrap().as_slice(),
            )
            .unwrap();
            assert_eq!(
                config, trial.config,
                "{task}'s config.json is the embedded config"
            );
            assert_eq!(config.task.name.as_deref(), Some(task));
            assert_eq!(config.trial_name, format!("{task}__rep-0"));
        }
    }

    /// `harbor view`'s folder auto-detect
    /// (`_detect_folder_type`: the first non-hidden subdirectory carrying
    /// `config.json` classifies the tree as jobs) accepts the export tree;
    /// every trial directory carries its own pair for the viewer's
    /// trial-level reads.
    #[test]
    fn harbor_view_autodetect_accepts_the_export_tree() {
        let temp = tempfile::tempdir().unwrap();
        let (run_dir, summary) = export_public_run(temp.path());
        let root = run_dir.join("exports/harbor");
        assert_eq!(summary.output_path, root);
        let mut subdirs: Vec<PathBuf> = fs::read_dir(&root)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| {
                path.is_dir()
                    && !path
                        .file_name()
                        .is_some_and(|name| name.to_string_lossy().starts_with('.'))
            })
            .collect();
        subdirs.sort();
        assert!(!subdirs.is_empty(), "the export tree has job directories");
        for job_dir in &subdirs {
            assert!(
                job_dir.join("config.json").is_file(),
                "{} carries the job marker",
                job_dir.display()
            );
            assert!(job_dir.join("result.json").is_file());
            for trial_dir in fs::read_dir(job_dir)
                .unwrap()
                .map(|entry| entry.unwrap().path())
                .filter(|path| path.is_dir())
            {
                assert!(trial_dir.join("config.json").is_file());
                assert!(trial_dir.join("result.json").is_file());
                assert!(
                    trial_dir.join("lock.json").is_file(),
                    "{} carries the trial lock `harbor upload` requires",
                    trial_dir.display()
                );
            }
        }
    }

    /// The oracle upload path's per-trial lock validation, replicated from
    /// the pin (harbor-framework/harbor @ 1e5c5c6db — the lock contract is
    /// byte-identical at the upload oracle bfc6c005e9): the trial's
    /// `lock.json` must exist and parse as the pinned `HarborTrialLock`,
    /// with `task.name`, `task.type` in {local, git, package} and
    /// `task.digest` as `sha256:<64 lowercase hex>` (the
    /// `_validate_digest` rule), and the verifier block's
    /// optional `environment_mode` in {shared, separate}.
    fn assert_oracle_upload_lock_rules(lock: &Value) {
        let object = lock.as_object().expect("the lock is a JSON object");
        for key in ["task", "agent", "environment", "verifier"] {
            assert!(
                object.get(key).is_some_and(Value::is_object),
                "the pinned HarborTrialLock requires {key}"
            );
        }
        if let Some(version) = object.get("schema_version") {
            assert_eq!(
                version,
                &json!(2),
                "the pinned HarborTrialLock schema_version"
            );
        }
        let task = &object["task"];
        assert!(task["name"].is_string(), "task.name is required");
        assert!(
            ["local", "git", "package"].contains(&task["type"].as_str().unwrap_or_default()),
            "the pinned TaskLock type literal"
        );
        let digest = task["digest"].as_str().expect("task.digest is a string");
        let hex = digest
            .strip_prefix("sha256:")
            .expect("the pinned digest prefix");
        assert_eq!(hex.len(), 64, "the digest is 64 hex chars");
        assert!(
            hex.bytes()
                .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f')),
            "the digest is lowercase hex"
        );
        if let Some(mode) = object["verifier"].get("environment_mode") {
            assert!(
                ["shared", "separate"].contains(&mode.as_str().unwrap_or_default()),
                "the pinned verifier environment mode"
            );
        }
    }

    /// The per-trial `lock.json` `harbor upload` requires: every exported
    /// trial directory of a suite run carries one, it satisfies the oracle's
    /// upload-path validation (replicated above), its written keys stay
    /// within the pinned field lists (pydantic's default `extra="ignore"`
    /// would let a misspelled key validate while being silently dropped), and
    /// its agent/environment/verifier blocks are exactly the trial config's,
    /// with the recorded verify topology on the verifier.
    #[test]
    fn the_trial_locks_pass_the_oracle_upload_validation() {
        /// Every field name of the pinned `HarborTrialLock` DTO.
        const PINNED_TRIAL_LOCK_FIELDS: [&str; 20] = [
            "schema_version",
            "task",
            "install_only",
            "timeout_multiplier",
            "agent_timeout_multiplier",
            "verifier_timeout_multiplier",
            "agent_setup_timeout_multiplier",
            "environment_build_timeout_multiplier",
            "extra_instructions",
            "agent",
            "user_agent",
            "user_persona",
            "user_prompt_template",
            "bridge_prompt",
            "bridge_inputs",
            "skills",
            "environment",
            "extra_docker_compose",
            "verifier",
            "source_trial",
        ];
        /// Every field name of the pinned `TaskLock` DTO.
        const PINNED_TASK_LOCK_FIELDS: [&str; 8] = [
            "name",
            "version",
            "type",
            "digest",
            "source",
            "path",
            "git_url",
            "git_commit_id",
        ];
        /// Every field name of the pinned `VerifierLock` DTO
        /// over the pinned `VerifierConfig`.
        const PINNED_VERIFIER_LOCK_FIELDS: [&str; 9] = [
            "override_timeout_sec",
            "max_timeout_sec",
            "include_logs",
            "exclude_logs",
            "env",
            "import_path",
            "kwargs",
            "disable",
            "environment_mode",
        ];
        let temp = tempfile::tempdir().unwrap();
        let (run_dir, _) = export_public_run(temp.path());
        let root = run_dir.join("exports/harbor/bf16");
        for (index, task) in [
            "django__django-16379",
            "django__django-15815",
            "sympy__sympy-20590",
            "scikit-learn__scikit-learn-14710",
            "astropy__astropy-12907",
        ]
        .into_iter()
        .enumerate()
        {
            let trial_dir = root.join(format!("{task}__rep-0"));
            let lock_path = trial_dir.join("lock.json");
            let bytes = fs::read(&lock_path).unwrap_or_else(|error| {
                panic!(
                    "{} exists (the oracle refuses a trial without it): {error}",
                    lock_path.display()
                )
            });
            let value: Value = serde_json::from_slice(&bytes).unwrap();
            assert_oracle_upload_lock_rules(&value);
            let object = value.as_object().unwrap();
            for key in object.keys() {
                assert!(
                    PINNED_TRIAL_LOCK_FIELDS.contains(&key.as_str()),
                    "{key} is not a pinned HarborTrialLock field"
                );
            }
            for key in object["task"].as_object().unwrap().keys() {
                assert!(
                    PINNED_TASK_LOCK_FIELDS.contains(&key.as_str()),
                    "{key} is not a pinned TaskLock field"
                );
            }
            for key in object["verifier"].as_object().unwrap().keys() {
                assert!(
                    PINNED_VERIFIER_LOCK_FIELDS.contains(&key.as_str()),
                    "{key} is not a pinned VerifierLock field"
                );
            }
            // The strict round-trip through the projection's own mirror
            // (`deny_unknown_fields`), and the recorded content digest is the
            // suite plan's per-member Harbor SHA-256 with the pin's prefix.
            let lock: HarborTrialLockProjection = serde_json::from_slice(&bytes)
                .unwrap_or_else(|error| panic!("{task}'s lock.json round-trips: {error}"));
            assert_eq!(lock.schema_version, 2);
            assert_eq!(lock.task.name, task);
            assert_eq!(lock.task.r#type, HarborTaskLockType::Package);
            assert_eq!(
                lock.task.digest,
                format!("sha256:{}", format!("{index}0").repeat(32))
            );
            assert!(!lock.install_only);
            assert_eq!(lock.timeout_multiplier.get(), 1.0);
            let config: HarborTrialConfig =
                serde_json::from_slice(&fs::read(trial_dir.join("config.json")).unwrap()).unwrap();
            assert_eq!(lock.agent, config.agent);
            assert_eq!(lock.environment, config.environment);
            assert_eq!(lock.verifier.disable, config.verifier.disable);
            assert_eq!(
                lock.verifier.environment_mode,
                Some(VerifierEnvironmentMode::Separate),
                "the fixture verifies `fresh` (separate)"
            );
            // The upload path consumes the digest as the trial's content
            // hash: it is the trial result's recorded
            // `task_checksum` with the pin's prefix.
            let trial = crate::model::core::harbor_format::read_trial_result(
                fs::read(trial_dir.join("result.json")).unwrap().as_slice(),
            )
            .unwrap();
            assert_eq!(lock.task.digest, format!("sha256:{}", trial.task_checksum));
        }
    }

    /// A recorded member digest the pin's `_validate_digest` would reject is
    /// a corrupt run directory — including an empty string, which is a
    /// present-but-malformed digest from a plan that claims to record
    /// digests, not an absent seed-plan checksum: the export fails closed and
    /// writes nothing (no partial lock set) rather than projecting a lock
    /// `harbor upload` would refuse or silently dropping one trial's lock.
    #[test]
    fn a_malformed_recorded_digest_fails_closed() {
        // One member malformed (bad hex, or empty) while the other five keep
        // valid recorded digests: the malformed one fails the whole export.
        for malformed in ["0g".repeat(32), String::new()] {
            let temp = tempfile::tempdir().unwrap();
            let run_dir = temp.path().join("run");
            fs::create_dir(&run_dir).unwrap();
            write_fixture_run(&run_dir, json!({ "visibility": "public" }));
            let plan = fs::read_to_string(run_dir.join("plan.json")).unwrap();
            fs::write(
                run_dir.join("plan.json"),
                plan.replace(
                    &format!("\"{}\"", "00".repeat(32)),
                    &format!("\"{malformed}\""),
                ),
            )
            .unwrap();
            let error = export_harbor(&run_dir, None).unwrap_err();
            assert!(
                matches!(
                    error,
                    HarborExportError::InvalidProjection(HarborFormatError::InvalidDocument)
                ),
                "malformed {malformed:?}: {error}"
            );
            assert!(
                !run_dir.join("exports").exists(),
                "malformed {malformed:?}: the refused export wrote nothing"
            );
        }
    }

    #[test]
    fn verified_rewards_only_never_a_fake_zero() {
        let temp = tempfile::tempdir().unwrap();
        let (run_dir, _) = export_public_run(temp.path());
        let root = run_dir.join("exports/harbor/bf16");
        // A scored pass: the verified reward.
        let passed = crate::model::core::harbor_format::read_trial_result(
            fs::read(root.join("django__django-16379__rep-0/result.json"))
                .unwrap()
                .as_slice(),
        )
        .unwrap();
        assert_eq!(
            passed
                .verifier_result
                .and_then(|result| result.rewards)
                .map(|rewards| rewards["reward"].get()),
            Some(1.0)
        );
        // Its trial counters project the token usage.
        let context = passed.agent_result.expect("token usage is projected");
        assert_eq!(context.n_input_tokens, Some(750));
        assert_eq!(context.n_cache_tokens, Some(50));
        assert_eq!(context.n_output_tokens, Some(140));
        // A scored zero is a real, verified zero and is written.
        let failed = crate::model::core::harbor_format::read_trial_result(
            fs::read(root.join("django__django-15815__rep-0/result.json"))
                .unwrap()
                .as_slice(),
        )
        .unwrap();
        assert_eq!(
            failed
                .verifier_result
                .and_then(|result| result.rewards)
                .map(|rewards| rewards["reward"].get()),
            Some(0.0)
        );
        // Every non-scored row carries no verifier result at all — an absent
        // reward, never a fabricated 0.
        for task in [
            "sympy__sympy-20590",
            "scikit-learn__scikit-learn-14710",
            "astropy__astropy-12907",
        ] {
            let trial = crate::model::core::harbor_format::read_trial_result(
                fs::read(root.join(format!("{task}__rep-0/result.json")))
                    .unwrap()
                    .as_slice(),
            )
            .unwrap();
            assert!(
                trial.verifier_result.is_none(),
                "{task} carries no verifier result"
            );
        }
    }

    #[test]
    fn the_projection_drops_protected_fields_and_keeps_public_ids() {
        let temp = tempfile::tempdir().unwrap();
        let (run_dir, _) = export_public_run(temp.path());
        let tree = snapshot_tree(&run_dir.join("exports/harbor"));
        assert!(!tree.is_empty());
        for (path, bytes) in &tree {
            let text = String::from_utf8_lossy(bytes);
            for canary in CANARIES {
                assert!(
                    !text.contains(canary),
                    "{} contains the canary {canary:?}",
                    path.display()
                );
            }
        }
        // The public task ids are the projection's identities.
        let job =
            String::from_utf8(fs::read(run_dir.join("exports/harbor/bf16/result.json")).unwrap())
                .unwrap();
        assert!(job.contains("django__django-16379__rep-0"));
        // The task identity is the public package form: no Local path, no
        // Git URL.
        let trial = crate::model::core::harbor_format::read_trial_result(
            fs::read(run_dir.join("exports/harbor/bf16/django__django-16379__rep-0/result.json"))
                .unwrap()
                .as_slice(),
        )
        .unwrap();
        assert!(
            matches!(
                &trial.task_id,
                HarborTaskId::Package(package)
                    if package.org == "harbor" && package.name == "django__django-16379"
            ),
            "the task identity is the public package form: {:?}",
            trial.task_id
        );
    }

    #[test]
    fn a_private_task_identity_refuses_pre_write() {
        let temp = tempfile::tempdir().unwrap();
        let run_dir = temp.path().join("run");
        fs::create_dir(&run_dir).unwrap();
        write_fixture_run(
            &run_dir,
            json!({
                "visibility": "public",
                "private_tasks": ["sympy__sympy-20590"]
            }),
        );
        let error = export_harbor(&run_dir, None).unwrap_err();
        assert!(
            matches!(error, HarborExportError::PrivateIdentity(1)),
            "{error}"
        );
        // The refusal names the count, never the id.
        assert!(!error.to_string().contains("sympy"));
        assert!(
            !run_dir.join("exports").exists(),
            "the refused export wrote nothing"
        );
    }

    #[test]
    fn an_unmarked_plan_fails_closed() {
        let temp = tempfile::tempdir().unwrap();
        let run_dir = temp.path().join("run");
        fs::create_dir(&run_dir).unwrap();
        write_fixture_run(&run_dir, Value::Null);
        let error = export_harbor(&run_dir, None).unwrap_err();
        assert!(
            matches!(error, HarborExportError::PrivateIdentity(6)),
            "{error}"
        );
        assert!(!run_dir.join("exports").exists());
    }

    #[test]
    fn reexporting_is_byte_identical() {
        let temp = tempfile::tempdir().unwrap();
        let (run_dir, _) = export_public_run(temp.path());
        let second_root = temp.path().join("second");
        let summary = export_harbor(&run_dir, Some(&second_root)).expect("a second export");
        assert_eq!(summary.output_path, second_root);
        assert_eq!(
            snapshot_tree(&run_dir.join("exports/harbor")),
            snapshot_tree(&second_root),
            "the export is a pure function of the run directory"
        );
    }

    /// Two run directories differing ONLY in `report_hash_key` export
    /// different job and trial ids (the ids are HMAC-keyed per run, because
    /// Harbor's id-keyed consumers silently drop a colliding second run).
    #[test]
    fn distinct_keys_export_distinct_ids() {
        let temp = tempfile::tempdir().unwrap();
        let write = |dir: &Path, key: &str| {
            fs::create_dir(dir).unwrap();
            write_fixture_run(dir, json!({ "visibility": "public" }));
            let plan = fs::read_to_string(dir.join("plan.json")).unwrap();
            fs::write(
                dir.join("plan.json"),
                plan.replace(&"42".repeat(32), &key.repeat(32)),
            )
            .unwrap();
        };
        let dir_a = temp.path().join("a");
        let dir_b = temp.path().join("b");
        write(&dir_a, "42");
        write(&dir_b, "43");
        export_harbor(&dir_a, None).unwrap();
        export_harbor(&dir_b, None).unwrap();
        let read_ids = |dir: &Path| {
            let root = dir.join("exports/harbor/bf16");
            let job = crate::model::core::harbor_format::read_job_result(
                fs::read(root.join("result.json")).unwrap().as_slice(),
            )
            .unwrap();
            let trial = crate::model::core::harbor_format::read_trial_result(
                fs::read(root.join("django__django-16379__rep-0/result.json"))
                    .unwrap()
                    .as_slice(),
            )
            .unwrap();
            (job.id, trial.id)
        };
        let (job_a, trial_a) = read_ids(&dir_a);
        let (job_b, trial_b) = read_ids(&dir_b);
        assert_ne!(job_a, job_b, "distinct runs export distinct job ids");
        assert_ne!(trial_a, trial_b, "distinct runs export distinct trial ids");
        // The trial id stays chained to its job id.
        let trial = crate::model::core::harbor_format::read_trial_result(
            fs::read(dir_a.join("exports/harbor/bf16/django__django-16379__rep-0/result.json"))
                .unwrap()
                .as_slice(),
        )
        .unwrap();
        assert_eq!(trial.config.job_id.as_deref(), Some(job_a.as_str()));
    }

    /// A scored row without its verified reward, or one claiming an
    /// unverified authority, is a corrupt run directory (defense in depth;
    /// `classify_trial` makes both unreachable from an honest writer).
    #[test]
    fn corrupt_scored_rows_fail_closed() {
        for (classification, reward, detail) in [
            (
                json!({"kind": "scored", "passed": true, "authority": "aiperf_verified"}),
                Value::Null,
                "no verified reward",
            ),
            (
                json!({"kind": "scored", "passed": true, "authority": "unverified"}),
                json!(1.0),
                "an unverified authority",
            ),
        ] {
            let temp = tempfile::tempdir().unwrap();
            let run_dir = temp.path().join("run");
            fs::create_dir(&run_dir).unwrap();
            write_fixture_run(&run_dir, json!({ "visibility": "public" }));
            let mut row = json!({"schema": "aiperf.eval.result/1", "endpoint_profile_id": "bf16", "task_id": "psf__requests-1969", "repetition_index": 0, "status": "finished", "classification": classification, "stop": "submitted"});
            if !reward.is_null() {
                row["reward"] = reward;
            }
            fs::write(
                run_dir.join("results.jsonl"),
                serde_json::to_string(&row).unwrap() + "\n",
            )
            .unwrap();
            let error = export_harbor(&run_dir, None).unwrap_err();
            assert!(
                matches!(&error, HarborExportError::InconsistentRow { detail: d, .. } if d.contains(detail)),
                "{detail}: {error}"
            );
            assert!(!run_dir.join("exports").exists());
        }
    }

    /// The never-pool rule: scored rows under more than one score authority
    /// refuse the export (the report's own rule applied to the same rows).
    #[test]
    fn mixed_authorities_fail_closed() {
        let temp = tempfile::tempdir().unwrap();
        let run_dir = temp.path().join("run");
        fs::create_dir(&run_dir).unwrap();
        write_fixture_run(&run_dir, json!({ "visibility": "public" }));
        let rows = [
            json!({"schema": "aiperf.eval.result/1", "endpoint_profile_id": "bf16", "task_id": "django__django-16379", "repetition_index": 0, "status": "finished", "classification": {"kind": "scored", "passed": true, "authority": "aiperf_verified"}, "reward": 1.0, "stop": "submitted"}),
            json!({"schema": "aiperf.eval.result/1", "endpoint_profile_id": "bf16", "task_id": "django__django-15815", "repetition_index": 0, "status": "finished", "classification": {"kind": "scored", "passed": true, "authority": "harbor_reported"}, "reward": 1.0, "stop": "submitted"}),
        ];
        let mut out = String::new();
        for row in rows {
            out.push_str(&serde_json::to_string(&row).unwrap());
            out.push('\n');
        }
        fs::write(run_dir.join("results.jsonl"), out).unwrap();
        let error = export_harbor(&run_dir, None).unwrap_err();
        assert!(
            matches!(error, HarborExportError::MixedAuthority(_)),
            "{error}"
        );
        assert!(!run_dir.join("exports").exists());
    }

    #[test]
    fn a_second_export_to_the_same_root_refuses_without_writing() {
        let temp = tempfile::tempdir().unwrap();
        let (run_dir, summary) = export_public_run(temp.path());
        let root = summary.output_path.clone();
        let before = snapshot_tree(&root);
        let error = export_harbor(&run_dir, None).unwrap_err();
        assert!(
            matches!(error, HarborExportError::OutputNotCreateNew(_)),
            "{error}"
        );
        assert_eq!(
            snapshot_tree(&root),
            before,
            "the refused export wrote nothing"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_output_target_refuses_without_writing() {
        use std::os::unix::fs::symlink;
        let temp = tempfile::tempdir().unwrap();
        let (run_dir, _) = export_public_run(temp.path());
        // A symlinked -o target refuses and never follows.
        let real = temp.path().join("real");
        fs::create_dir(&real).unwrap();
        let link = temp.path().join("link");
        symlink(&real, &link).unwrap();
        let error = export_harbor(&run_dir, Some(&link)).unwrap_err();
        assert!(
            matches!(error, HarborExportError::OutputNotCreateNew(_)),
            "{error}"
        );
        assert!(
            fs::read_dir(&real).unwrap().next().is_none(),
            "the refused export never wrote through the symlink"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_exports_dir_refuses_without_writing() {
        use std::os::unix::fs::symlink;
        let temp = tempfile::tempdir().unwrap();
        let run_dir = temp.path().join("run");
        fs::create_dir(&run_dir).unwrap();
        write_fixture_run(&run_dir, json!({ "visibility": "public" }));
        let elsewhere = temp.path().join("elsewhere");
        fs::create_dir(&elsewhere).unwrap();
        symlink(&elsewhere, run_dir.join("exports")).unwrap();
        let error = export_harbor(&run_dir, None).unwrap_err();
        assert!(
            matches!(error, HarborExportError::OutputNotCreateNew(_)),
            "{error}"
        );
        assert!(
            fs::read_dir(&elsewhere).unwrap().next().is_none(),
            "the refused export never wrote through the symlink"
        );
    }

    #[test]
    fn an_inconsistent_row_fails_closed() {
        // A reward on a non-scored row is a corrupt run directory; the
        // export refuses rather than projecting an unearned reward.
        let temp = tempfile::tempdir().unwrap();
        let run_dir = temp.path().join("run");
        fs::create_dir(&run_dir).unwrap();
        write_fixture_run(&run_dir, json!({ "visibility": "public" }));
        let row = json!({"schema": "aiperf.eval.result/1", "endpoint_profile_id": "bf16", "task_id": "psf__requests-1969", "repetition_index": 0, "status": "finished", "classification": {"kind": "excluded", "reason": "cancelled"}, "reward": 1.0});
        fs::write(
            run_dir.join("results.jsonl"),
            serde_json::to_string(&row).unwrap() + "\n",
        )
        .unwrap();
        let error = export_harbor(&run_dir, None).unwrap_err();
        assert!(
            matches!(
                error,
                HarborExportError::InconsistentRow {
                    ref task,
                    repetition: 0,
                    ..
                } if task == "psf__requests-1969"
            ),
            "{error}"
        );
        assert!(!run_dir.join("exports").exists());
    }

    #[test]
    fn a_zero_trial_job_writes_no_evals_entry() {
        // Pinned Harbor builds the evals map by setdefault on each trial's
        // increment, so a job with no trials carries no entry.
        let temp = tempfile::tempdir().unwrap();
        let run_dir = temp.path().join("run");
        fs::create_dir(&run_dir).unwrap();
        let plan = json!({
            "schema": crate::capture::run_config::EVAL_SCHEMA_ID,
            "kind": "scheduled",
            "config": {
                "schema": crate::capture::run_config::EVAL_SCHEMA_ID,
                "dataset": { "kind": "harbor", "lock": "fixtures.lock.json", "visibility": "public" },
                "endpoint_profiles": { "bf16": { "type": "openai", "urls": ["http://localhost/v1"], "model": "org/model", "streaming": true, "api_key_env": null } },
                "agent": { "kind": "native", "preset": "aiperf-shell-v1", "limits": { "model_calls": 4 }, "sampling": {} },
                "sandbox": { "verify": "fresh", "verifier_egress": "authored" },
                "run": { "repetitions": 1, "order": "interleaved", "seed": 1 }
            },
            "lock_sha256": "ab".repeat(32),
            "selection_sha256": "cd".repeat(32),
            "tasks": [],
            "agent_definition_digest": "ef".repeat(32),
            "aiperf": "0.13.0",
            "comparability_key": "0c".repeat(32),
            "report_hash_key": "42".repeat(32)
        });
        fs::write(
            run_dir.join("plan.json"),
            serde_json::to_vec_pretty(&plan).unwrap(),
        )
        .unwrap();
        fs::write(run_dir.join("results.jsonl"), "").unwrap();
        let summary = export_harbor(&run_dir, None).expect("a zero-trial run exports");
        assert_eq!(summary.trials, 0);
        let job = crate::model::core::harbor_format::read_job_result(
            fs::read(run_dir.join("exports/harbor/bf16/result.json"))
                .unwrap()
                .as_slice(),
        )
        .unwrap();
        assert_eq!(job.n_total_trials, 0);
        assert!(
            job.stats.evals.is_empty(),
            "a zero-trial job writes no evals entry"
        );
    }

    #[test]
    fn a_zero_execution_run_reports_zero_completed_and_the_planned_total() {
        // Invariant: `n_total_trials` is the planned trial set (tasks ×
        // n_attempts), `n_completed_trials` counts only executed trials, and
        // the difference is pending. A run that executed nothing therefore
        // carries the planned total, zero completed, and every trial pending,
        // and writes no trial document at all — a pending trial has no
        // `TrialResult` in Harbor either.
        let temp = tempfile::tempdir().unwrap();
        let run_dir = temp.path().join("run");
        fs::create_dir(&run_dir).unwrap();
        let tasks = (0..7_u32)
            .map(|index| {
                json!({
                    "name": format!("org__task-{index}"),
                    "ordinal": index,
                    "harbor_sha256": format!("{index:02x}").repeat(32),
                    "source_digest": format!("{:02x}", index + 10).repeat(32),
                    "normalized_package_digest": format!("{:02x}", index + 20).repeat(32),
                })
            })
            .collect::<Vec<_>>();
        let plan = json!({
            "schema": crate::capture::run_config::EVAL_SCHEMA_ID,
            "kind": "scheduled",
            "config": {
                "schema": crate::capture::run_config::EVAL_SCHEMA_ID,
                "dataset": { "kind": "harbor", "lock": "fixtures.lock.json", "visibility": "public" },
                "endpoint_profiles": { "bf16": { "type": "openai", "urls": ["http://localhost/v1"], "model": "org/model", "streaming": true, "api_key_env": null } },
                "agent": { "kind": "native", "preset": "aiperf-shell-v1", "limits": { "model_calls": 4 }, "sampling": {} },
                "sandbox": { "verify": "fresh", "verifier_egress": "authored" },
                "run": { "repetitions": 2, "order": "interleaved", "seed": 1 }
            },
            "lock_sha256": "ab".repeat(32),
            "selection_sha256": "cd".repeat(32),
            "tasks": tasks,
            "agent_definition_digest": "ef".repeat(32),
            "aiperf": "0.13.0",
            "comparability_key": "0c".repeat(32),
            "report_hash_key": "42".repeat(32)
        });
        fs::write(
            run_dir.join("plan.json"),
            serde_json::to_vec_pretty(&plan).unwrap(),
        )
        .unwrap();
        // Zero executions: the suite wrote no result row at all.
        fs::write(run_dir.join("results.jsonl"), "").unwrap();
        let summary = export_harbor(&run_dir, None).expect("a zero-execution run exports");
        assert_eq!(summary.trials, 14, "the planned trial set");
        assert_eq!(summary.completed_trials, 0, "nothing executed");
        assert_eq!(summary.pending_trials, 14);
        assert_eq!(summary.errored_trials, 0);
        let root = run_dir.join("exports/harbor/bf16");
        let job = crate::model::core::harbor_format::read_job_result(
            fs::read(root.join("result.json")).unwrap().as_slice(),
        )
        .unwrap();
        assert_eq!(job.n_total_trials, 14, "the planned total");
        assert_eq!(job.stats.n_completed_trials, 0, "nothing executed");
        assert_eq!(job.stats.n_pending_trials, 14);
        assert_eq!(job.stats.n_errored_trials, 0);
        assert!(
            job.stats.evals.is_empty(),
            "no executed trial writes no evals entry"
        );
        // The job config's n_attempts agrees with the planned total.
        let config: HarborJobConfigProjection =
            serde_json::from_slice(&fs::read(root.join("config.json")).unwrap()).unwrap();
        assert_eq!(config.n_attempts, 2);
        assert_eq!(config.tasks.len(), 7);
        assert_eq!(
            u64::from(config.n_attempts) * config.tasks.len() as u64,
            summary.trials,
            "n_attempts × tasks equals the planned trial set"
        );
        // A pending trial has no `TrialResult`, so the job directory holds
        // only its own config and result — no trial directories at all.
        let mut entries = fs::read_dir(&root)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect::<Vec<_>>();
        entries.sort();
        assert_eq!(
            entries,
            vec!["config.json".to_owned(), "result.json".to_owned()],
            "a zero-execution job writes no trial directories"
        );
    }

    #[test]
    fn a_partly_executed_multi_repetition_plan_counts_the_unrun_repetition_pending() {
        // The exact shape this projection targets: two planned repetitions,
        // one executed. The job carries the planned total (2), one completed,
        // one pending, and exactly one trial directory — the unrun repetition
        // writes no `TrialResult`.
        let temp = tempfile::tempdir().unwrap();
        let run_dir = temp.path().join("run");
        fs::create_dir(&run_dir).unwrap();
        let plan = json!({
            "schema": crate::capture::run_config::EVAL_SCHEMA_ID,
            "kind": "scheduled",
            "config": {
                "schema": crate::capture::run_config::EVAL_SCHEMA_ID,
                "dataset": { "kind": "harbor", "lock": "fixtures.lock.json", "visibility": "public" },
                "endpoint_profiles": { "bf16": { "type": "openai", "urls": ["http://localhost/v1"], "model": "org/model", "streaming": true, "api_key_env": null } },
                "agent": { "kind": "native", "preset": "aiperf-shell-v1", "limits": { "model_calls": 4 }, "sampling": {} },
                "sandbox": { "verify": "fresh", "verifier_egress": "authored" },
                "run": { "repetitions": 2, "order": "interleaved", "seed": 1 }
            },
            "lock_sha256": "ab".repeat(32),
            "selection_sha256": "cd".repeat(32),
            "tasks": [{
                "name": "org__task-0",
                "ordinal": 0,
                "harbor_sha256": "00".repeat(32),
                "source_digest": "0a".repeat(32),
                "normalized_package_digest": "14".repeat(32),
            }],
            "agent_definition_digest": "ef".repeat(32),
            "aiperf": "0.13.0",
            "comparability_key": "0c".repeat(32),
            "report_hash_key": "42".repeat(32)
        });
        fs::write(
            run_dir.join("plan.json"),
            serde_json::to_vec_pretty(&plan).unwrap(),
        )
        .unwrap();
        // Repetition 0 executed and scored; repetition 1 never ran.
        fs::write(
            run_dir.join("results.jsonl"),
            serde_json::to_string(&json!({
                "schema": "aiperf.eval.result/1",
                "endpoint_profile_id": "bf16",
                "task_id": "org__task-0",
                "repetition_index": 0,
                "status": "finished",
                "classification": {"kind": "scored", "passed": true, "authority": "aiperf_verified"},
                "reward": 1.0,
                "stop": "submitted"
            }))
            .unwrap()
                + "\n",
        )
        .unwrap();
        let summary = export_harbor(&run_dir, None).expect("a partly executed run exports");
        assert_eq!(summary.trials, 2, "the planned trial set");
        assert_eq!(summary.completed_trials, 1, "one repetition executed");
        assert_eq!(summary.pending_trials, 1, "one repetition never ran");
        assert_eq!(summary.errored_trials, 0);
        let root = run_dir.join("exports/harbor/bf16");
        let job = crate::model::core::harbor_format::read_job_result(
            fs::read(root.join("result.json")).unwrap().as_slice(),
        )
        .unwrap();
        assert_eq!(job.n_total_trials, 2);
        assert_eq!(job.stats.n_completed_trials, 1);
        assert_eq!(job.stats.n_pending_trials, 1);
        assert_eq!(job.stats.n_errored_trials, 0);
        assert!(root.join("org__task-0__rep-0/result.json").is_file());
        assert!(
            !root.join("org__task-0__rep-1").exists(),
            "the unrun repetition writes no trial directory"
        );
        let mut trial_dirs = fs::read_dir(&root)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.is_dir())
            .collect::<Vec<_>>();
        trial_dirs.sort();
        assert_eq!(trial_dirs.len(), 1, "exactly one executed trial directory");
    }

    #[test]
    fn a_planned_matrix_over_the_report_bound_is_refused() {
        // The planned trial set is `tasks × configured repetitions`; the
        // report caps the same product at `MAX_REPORT_ROWS`, so a plan outside
        // it is refused (fail closed) rather than materializing an unbounded
        // matrix.
        let temp = tempfile::tempdir().unwrap();
        let run_dir = temp.path().join("run");
        fs::create_dir(&run_dir).unwrap();
        let plan = json!({
            "schema": crate::capture::run_config::EVAL_SCHEMA_ID,
            "kind": "scheduled",
            "config": {
                "schema": crate::capture::run_config::EVAL_SCHEMA_ID,
                "dataset": { "kind": "harbor", "lock": "fixtures.lock.json", "visibility": "public" },
                "endpoint_profiles": { "bf16": { "type": "openai", "urls": ["http://localhost/v1"], "model": "org/model", "streaming": true, "api_key_env": null } },
                "agent": { "kind": "native", "preset": "aiperf-shell-v1", "limits": { "model_calls": 4 }, "sampling": {} },
                "sandbox": { "verify": "fresh", "verifier_egress": "authored" },
                "run": { "repetitions": 100_001, "order": "interleaved", "seed": 1 }
            },
            "lock_sha256": "ab".repeat(32),
            "selection_sha256": "cd".repeat(32),
            "tasks": [{
                "name": "org__task-0",
                "ordinal": 0,
                "harbor_sha256": "00".repeat(32),
                "source_digest": "0a".repeat(32),
                "normalized_package_digest": "14".repeat(32),
            }],
            "agent_definition_digest": "ef".repeat(32),
            "aiperf": "0.13.0",
            "comparability_key": "0c".repeat(32),
            "report_hash_key": "42".repeat(32)
        });
        fs::write(
            run_dir.join("plan.json"),
            serde_json::to_vec_pretty(&plan).unwrap(),
        )
        .unwrap();
        fs::write(run_dir.join("results.jsonl"), "").unwrap();
        let error = export_harbor(&run_dir, None).unwrap_err();
        assert!(
            matches!(
                error,
                HarborExportError::PlannedTrialsOutOfBounds { max } if max == MAX_REPORT_ROWS
            ),
            "{error}"
        );
        assert!(!run_dir.join("exports").exists());
    }

    #[test]
    fn the_seed_shape_exports_with_unrecorded_fields() {
        // The seed plan shape (the single-worker writer): no suite
        // digests, no recorded verify posture, no member checksums.
        let temp = tempfile::tempdir().unwrap();
        let run_dir = temp.path().join("run");
        fs::create_dir(&run_dir).unwrap();
        let plan = json!({
            "schema": crate::capture::run_config::EVAL_SCHEMA_ID,
            "dataset": { "kind": "harbor", "task": "org__repo-1", "visibility": "public" },
            "endpoint_profiles": { "p": { "type": "chat", "urls": ["http://localhost/v1"], "model": "org/model", "streaming": true, "api_key_env": null } },
            "agent": {},
            "run": { "repetitions": 1 },
            "report_hash_key": "00".repeat(32),
        });
        fs::write(
            run_dir.join("plan.json"),
            serde_json::to_vec(&plan).unwrap(),
        )
        .unwrap();
        let trial = run_dir.join("trials/p/org__repo-1/rep-0/trial-0");
        fs::create_dir_all(&trial).unwrap();
        fs::write(
            trial.join("trial.json"),
            serde_json::to_vec(&json!({
                "task_id": "org__repo-1",
                "repetition_index": 0,
                "stop": "submitted",
                "counters": { "model_calls": 1, "tool_calls": 0, "uncached_input_tokens": 10, "cached_input_tokens": 0, "output_tokens": 5, "format_errors": 0 },
                "verification": { "kind": "verified", "metrics": { "reward": 1.0 } }
            }))
            .unwrap(),
        )
        .unwrap();
        let summary = export_harbor(&run_dir, None).expect("the seed run exports");
        assert_eq!(summary.trials, 1);
        // The seed shape still writes Harbor's job-dir and trial-dir markers.
        assert!(run_dir.join("exports/harbor/p/config.json").is_file());
        assert!(
            run_dir
                .join("exports/harbor/p/org__repo-1__rep-0/config.json")
                .is_file()
        );
        // The seed plan records no member Harbor task-content digest, so no
        // `lock.json` is written: a digest is never fabricated, and the trial
        // stays non-uploadable under the pin's own missing-lock refusal.
        assert!(
            !run_dir
                .join("exports/harbor/p/org__repo-1__rep-0/lock.json")
                .exists()
        );
        let trial = crate::model::core::harbor_format::read_trial_result(
            fs::read(run_dir.join("exports/harbor/p/org__repo-1__rep-0/result.json"))
                .unwrap()
                .as_slice(),
        )
        .unwrap();
        assert!(trial.task_checksum.is_empty());
        assert!(trial.verifier_environment_mode.is_none());
        assert_eq!(
            trial
                .verifier_result
                .and_then(|result| result.rewards)
                .map(|r| r["reward"].get()),
            Some(1.0)
        );
    }
}
