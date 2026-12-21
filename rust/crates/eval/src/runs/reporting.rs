// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `aiperf eval report` and `aiperf eval compare` drivers.
//!
//! `reader` reduces a Protected run directory to reader data; this module
//! bridges it onto `aiperf-eval-model::report`'s pure documents (display ids only —
//! the report hash key and raw private task ids never cross), writes
//! `report.json` / `report.md` atomically into the run directory, and runs
//! the comparison with the comparability gate.

mod environment;
pub mod generation;
pub mod id_hash;
pub mod reader;

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write as _;
use std::path::{Path, PathBuf};

use crate::model::report::classification::{ExclusionReason, TrialClassification};
use crate::model::report::compare::{
    AsymmetricTask, ComparabilityNote, CompareDocument, CompareInput, CompareOptions, PairedTask,
};
use crate::model::report::run_report::{ProfileInput, RepetitionRow, ReportTaskRow, RunReport};
use crate::model::report::statistics::{BOOTSTRAP_SEED, PERMUTATION_SEED, UniformU64Source};
use crate::model::report::vocabulary::is_shareable_token;
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::rng::RustRandomGenerator;
use reader::{PlanView, RunData};

/// A report/compare failure. The Shareable boundary lives in the report and
/// compare DOCUMENTS (they carry display ids only); these errors are
/// operator-facing diagnostics on the machine holding the Protected run
/// directory, so they may name run-directory paths (which can embed task
/// ids), field names and category labels — but never endpoint URLs, model
/// names, credential names or values, or stage-failure diagnostic text.
#[derive(Debug, thiserror::Error)]
pub enum ReportError {
    /// The run directory does not exist.
    #[error("run directory {0} does not exist or is not a directory")]
    NotFound(String),
    /// An I/O failure.
    #[error("{op} {path}: {source}")]
    Io {
        /// The operation.
        op: &'static str,
        /// The path.
        path: String,
        /// The failure.
        source: std::io::Error,
    },
    /// A run-directory artifact failed validation.
    #[error("corrupt run-directory artifact {path}: {reason}")]
    Corrupt {
        /// The artifact path.
        path: String,
        /// The category of corruption.
        reason: String,
    },
    /// A valid eligibility document belongs to another recorded suite key.
    #[error("eligibility key mismatch in {path}: disagrees with recorded plan binding")]
    EligibilityMismatch {
        /// The eligibility artifact path.
        path: String,
    },
    /// The two runs' comparability documents differ (claim 4): the error
    /// names the differing fields and no verdict is computed.
    #[error(
        "comparability-key mismatch: differing fields: {}{}; pass --allow-diff <field> to compare anyway",
        fields.join(", "),
        cause.as_deref().map(|cause| format!(" ({cause})")).unwrap_or_default()
    )]
    Comparability {
        /// The differing comparability fields, in document order.
        fields: Vec<String>,
        /// The recorded difference that explains them, when one is known.
        cause: Option<&'static str>,
    },
    /// Scored repetitions under more than one score authority would pool
    /// them (never pool).
    #[error("scored repetitions carry more than one score authority: {0}")]
    MixedAuthority(String),
    /// A failure decided from the run directory's own contents or state
    /// rather than from argv: a busy writer lock, an unknown
    /// `--endpoint-profile`, an unknown `--allow-diff` field, an arm that
    /// holds no tasks. Deciding it requires reading the run, so it is a
    /// runtime failure — exit `1` — not a usage error.
    #[error("{0}")]
    Content(String),
    /// An argv-decided usage failure (a rejected option combination).
    #[error("usage: {0}")]
    Usage(String),
}

impl ReportError {
    /// One I/O failure with its path.
    pub(crate) fn io(op: &'static str, path: &Path, source: std::io::Error) -> Self {
        Self::Io {
            op,
            path: path.display().to_string(),
            source,
        }
    }
}

/// The production draw source: `aiperf_core::rng::RustRandomGenerator`
/// (`Pcg64::seed_from_u64`, bit-reproducible) behind the statistics trait.
pub struct RngUniformSource {
    inner: RustRandomGenerator,
}

impl RngUniformSource {
    /// Seeds the pinned stream.
    #[must_use]
    pub fn seeded(seed: u64) -> Self {
        Self {
            inner: RustRandomGenerator::from_seed(Some(seed)),
        }
    }
}

impl UniformU64Source for RngUniformSource {
    fn next_u64(&mut self) -> u64 {
        self.inner.random_u64()
    }
}

/// Writes one run-directory artifact atomically (a sibling temporary file,
/// fsync, rename over any previous report; the run directory owns both).
///
/// Public for the CLI's derived presentation artifacts, which refresh on
/// every pass exactly like the report pair and need the same create-new
/// no-follow, fsync, rename durability.
pub fn write_atomic_replace(run_dir: &Path, name: &str, bytes: &[u8]) -> Result<(), ReportError> {
    replace_atomically(run_dir, &[(name, bytes)], &fsync)
}

/// One durability barrier of a run-directory write. Writers route every
/// barrier through an injectable `Fn(Barrier)` so tests can count barriers
/// and fail any one of them; production passes [`fsync`].
#[derive(Clone, Copy, Debug)]
pub(crate) enum Barrier<'a> {
    /// A written file's data and metadata (`sync_all`), named by `path`.
    File(&'a std::fs::File, &'a Path),
    /// A directory's entries: persists every create, link, rename and
    /// unlink made in it so far.
    Directory(&'a Path),
}

/// The production barrier.
pub(crate) fn fsync(barrier: Barrier<'_>) -> Result<(), ReportError> {
    match barrier {
        Barrier::File(file, path) => file
            .sync_all()
            .map_err(|source| ReportError::io("syncing", path, source)),
        Barrier::Directory(path) => open_directory_for_barrier(path)
            .map_err(|source| ReportError::io("opening", path, source))?
            .sync_all()
            .map_err(|source| ReportError::io("syncing", path, source)),
    }
}

/// Opens a directory for its entry barrier.
#[cfg(not(windows))]
fn open_directory_for_barrier(path: &Path) -> std::io::Result<std::fs::File> {
    std::fs::File::open(path)
}

/// Opens a directory for its entry barrier. A plain `File::open` cannot open a
/// directory on Windows (it lacks backup semantics) and its handle could not
/// be flushed; the shared helper opens it no-follow with the access mask that
/// permits the flush.
#[cfg(windows)]
fn open_directory_for_barrier(path: &Path) -> std::io::Result<std::fs::File> {
    aiperf_core::fsio::windows_nt::open_directory_path(path)
}

/// Atomically replaces each named artifact in `run_dir` behind ONE directory
/// barrier for the whole set. Every sibling temporary is written and synced
/// before the first rename, and the directory is synced once after the last,
/// so a successful return means every member's bytes and rename are durable.
///
/// Each member is individually atomic (a reader or a crash observes its old
/// or new bytes, never a partial file). The set is not a transaction: a crash
/// between or after the renames can expose a mix of old and new members,
/// exactly as sequential single-file replacements could. A failure before the
/// renames leaves every destination untouched and removes the temporaries.
pub(crate) fn replace_atomically(
    run_dir: &Path,
    members: &[(&str, &[u8])],
    sync: &dyn Fn(Barrier<'_>) -> Result<(), ReportError>,
) -> Result<(), ReportError> {
    let mut staged = Vec::with_capacity(members.len());
    let written = members.iter().try_for_each(|(name, bytes)| {
        let temporary = run_dir.join(format!(".{name}.tmp"));
        match std::fs::remove_file(&temporary) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(source) => return Err(ReportError::io("removing a stale", &temporary, source)),
        }
        let mut writer = create_no_follow(&temporary)?;
        staged.push((temporary.clone(), run_dir.join(name)));
        writer
            .write_all(bytes)
            .map_err(|source| ReportError::io("writing", &temporary, source))?;
        writer
            .flush()
            .map_err(|source| ReportError::io("flushing", &temporary, source))?;
        sync(Barrier::File(writer.get_ref(), &temporary))
    });
    if let Err(error) = written {
        for (temporary, _) in &staged {
            let _ = std::fs::remove_file(temporary);
        }
        return Err(error);
    }
    for (index, (temporary, path)) in staged.iter().enumerate() {
        if let Err(source) = std::fs::rename(temporary, path) {
            for (unrenamed, _) in &staged[index..] {
                let _ = std::fs::remove_file(unrenamed);
            }
            return Err(ReportError::io("renaming", path, source));
        }
    }
    // Persist every rename at once.
    sync(Barrier::Directory(run_dir))
}

/// Creates one no-follow owner-only artifact file.
#[cfg(unix)]
fn create_no_follow(path: &Path) -> Result<std::io::BufWriter<std::fs::File>, ReportError> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .mode(0o600)
        .open(path)
        .map(std::io::BufWriter::new)
        .map_err(|source| ReportError::io("creating", path, source))
}

/// Creates one artifact file (non-Unix fallback).
#[cfg(not(unix))]
fn create_no_follow(path: &Path) -> Result<std::io::BufWriter<std::fs::File>, ReportError> {
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map(std::io::BufWriter::new)
        .map_err(|source| ReportError::io("creating", path, source))
}

/// The stop reason's kind label, and its detail label (limit kind, provider
/// class, cancel source, fault code) when it carries one.
fn stop_labels(stop: &AgentStopReason) -> (String, Option<String>) {
    let value = serde_json::to_value(stop).unwrap_or_default();
    if let Some(kind) = value.as_str() {
        return (kind.to_owned(), None);
    }
    let Some((kind, detail)) = value.as_object().and_then(|object| object.iter().next()) else {
        return ("unknown".to_owned(), None);
    };
    let detail = detail
        .as_object()
        .and_then(|fields| fields.values().next())
        .and_then(|field| field.as_str().map(str::to_owned));
    (kind.clone(), detail)
}

/// A classification's report reason label (the enum's stable string form —
/// never a free-text diagnostic). Public for the Harbor export's stable
/// exception codes.
pub fn classification_reason(classification: &TrialClassification) -> Option<String> {
    let value = match classification {
        TrialClassification::Scored { .. } => return None,
        TrialClassification::Excluded { reason } => serde_json::to_value(reason),
        TrialClassification::Unscored { reason } => serde_json::to_value(reason),
        TrialClassification::InfrastructureFailed { cause, .. } => serde_json::to_value(cause),
        TrialClassification::HarnessFault { code } => serde_json::to_value(code),
    };
    match value.ok()? {
        serde_json::Value::String(label) => Some(label),
        _ => Some("unknown".to_owned()),
    }
}

/// Bridges one repetition onto its report row.
fn bridge_rep(rep: &reader::RepData) -> RepetitionRow {
    let (kind, reason) = if rep.recorded {
        (
            crate::model::report::run_report::classification_kind(&rep.classification).to_owned(),
            classification_reason(&rep.classification),
        )
    } else {
        (
            "infrastructure_failed".to_owned(),
            Some("not_run".to_owned()),
        )
    };
    let (stop, limit) = rep
        .stop
        .as_ref()
        .map(stop_labels)
        .map(|(stop, detail)| {
            let limit = if stop == "limit" { detail } else { None };
            (Some(stop), limit)
        })
        .unwrap_or((None, None));
    let passed = match &rep.classification {
        TrialClassification::Scored { passed, .. } => Some(*passed),
        _ => None,
    };
    RepetitionRow {
        classification: kind,
        reason,
        passed,
        reward: rep.reward,
        stop,
        limit,
        model_calls: rep.counters.map(|counters| counters.model_calls),
        format_errors: rep.counters.map(|counters| counters.format_errors),
    }
}

/// Bridges one profile's reader data onto the aggregate's input.
fn bridge_profile(
    plan: &PlanView,
    profile: &reader::ProfileData,
    journal_complete: Option<bool>,
) -> Result<ProfileInput, ReportError> {
    let mut authorities = BTreeSet::new();
    let mut tasks = Vec::with_capacity(profile.tasks.len());
    for task in &profile.tasks {
        for rep in &task.repetitions {
            if let TrialClassification::Scored { authority, .. } = &rep.classification {
                authorities.insert(authority.as_str().to_owned());
            }
        }
        tasks.push(ReportTaskRow {
            task: plan.display_id(&task.raw_id),
            repo: plan.display_repo(&task.raw_id),
            eligible: task.eligible,
            // Eligibility reasons are Protected free text: print only a
            // shareable token, else a fixed marker.
            ineligible_reason: task.ineligible_reason.as_deref().map(|reason| {
                if is_shareable_token(reason) {
                    reason.to_owned()
                } else {
                    "redacted_reason".to_owned()
                }
            }),
            repetitions: task.repetitions.iter().map(bridge_rep).collect(),
        });
    }
    if authorities.len() > 1 {
        return Err(ReportError::MixedAuthority(
            authorities.into_iter().collect::<Vec<_>>().join(", "),
        ));
    }
    // An imported archival plan has no AIPerf journal *by construction*, so a
    // missing journal there is inapplicable, not unknown. Project that
    // to an affirmative close so archival runs keep reading complete. A run
    // whose completeness is genuinely unknown — no record establishes either
    // outcome — still reaches the aggregate as `None` and never completes, and
    // a journal that *is* present (even an incomplete archival one) decides.
    let completeness = match journal_complete {
        Some(complete) => Some(complete),
        None if plan.has_archival_dataset_projection => Some(true),
        None => None,
    };
    Ok(ProfileInput {
        configured_repetitions: plan.configured_repetitions,
        journal_complete: completeness,
        eligibility_source: if profile.tasks.iter().any(|task| task.eligible.is_some()) {
            "eligibility.json"
        } else {
            "plan"
        }
        .to_owned(),
        tasks,
    })
}

/// The report driver's outcome.
pub struct ReportOutcome {
    /// The generated report document.
    pub report: RunReport,
    /// The written `report.json` path.
    pub json_path: PathBuf,
    /// The written `report.md` path.
    pub markdown_path: PathBuf,
}

/// Reads one run directory and writes its `report.json` / `report.md`
/// (replacing a previous report atomically; re-running prints the same
/// document, including the private-id hashes — claim 5's stability clause).
///
/// A suite run with journal lineage ALSO completes through the immutable
/// publication pipeline (`generation::publish_pipeline_under_lock`) beneath
/// the same writer lock: the accepted results are rebuilt from the validated
/// journal, the report documents are written from those accepted outcomes,
/// and one content-addressed generation is published under `public/` with the
/// atomic `current.json` pointer — the verified publication the serving
/// edge's report-axis watch consumes. The
/// pipeline is the one the detached seal runs, so a controller sealing a
/// locally published directory recomputes identical projection inputs and
/// reuses the reserved ordinal instead of conflicting; a regrade's new
/// journal generation changes the prefixes and supersedes under a new
/// ordinal, while an unchanged re-run reuses its reservation (idempotent —
/// the pointer's content does not advance).
///
/// Failure posture: a publication-pipeline failure never fails the report
/// write or changes an exit status — it degrades with a typed warning and the
/// documents are still written by the document-only read path. The serving edge
/// stays honest about the gap: with NO verified publication the axis presents
/// `Pending`/`Unavailable`, and with an OLDER one whose journal coverage lags
/// the latest durably closed lineage it presents `Stale` (the verified
/// artifact stays viewable, never the current final authority) — a silently
/// missing or silently current-looking publication after a successful report
/// write is the defect this wiring removes. The detached seal keeps its own
/// fail-closed posture (a pipeline failure is a seal `Integrity` error)
/// because it is an authority boundary, not a developer view. Seed and
/// direct-terminal plans carry no suite journal lineage and never publish
/// (the `FinalReport` serving capability is suite-scoped).
/// A live run holds the writer lock for its whole execution, so a mid-run
/// `eval report` refuses fast with `Content` (Busy) rather than publishing
/// against in-flight evidence.
pub fn write_report(run_dir: &Path) -> Result<ReportOutcome, ReportError> {
    let started = std::time::Instant::now();
    tracing::info!(run_dir = %run_dir.display(), "eval report: reading run directory");
    let resolved = run_dir
        .canonicalize()
        .map_err(|source| ReportError::io("resolving", run_dir, source))?;
    let run_dir = resolved.as_path();
    let metadata = std::fs::symlink_metadata(run_dir)
        .map_err(|source| ReportError::io("reading", run_dir, source))?;
    if !metadata.is_dir() || metadata.file_type().is_symlink() {
        return Err(ReportError::NotFound(run_dir.display().to_string()));
    }
    let lock = crate::runs::scheduler::RunDirLock::acquire(run_dir)
        .map_err(|error| ReportError::Content(error.to_string()))?;
    match report_under_lock(run_dir, &lock) {
        Ok(report) => {
            tracing::info!(
                run_dir = %run_dir.display(),
                report_json = %report.json_path.display(),
                report_md = %report.markdown_path.display(),
                elapsed_ms = started.elapsed().as_millis(),
                "eval report: report written"
            );
            Ok(report)
        }
        Err(error) => {
            if let Err(cleanup) = crate::runs::scheduler::assembly::invalidate_artifacts(
                run_dir,
                &["report.json", "report.md"],
            ) {
                return Err(ReportError::Content(format!(
                    "{error}; report.json/report.md MAY REMAIN STALE and must not be trusted: {cleanup}"
                )));
            }
            Err(error)
        }
    }
}

/// The report write beneath the held writer lock: suite runs with journal
/// lineage complete through the immutable publication pipeline; every other
/// directory keeps the document-only write.
fn report_under_lock(
    run_dir: &Path,
    lock: &crate::runs::scheduler::RunDirLock,
) -> Result<ReportOutcome, ReportError> {
    if publishes_public_generation(run_dir)? {
        match generation::publish_pipeline_under_lock(lock) {
            Ok((outcome, publication)) => {
                tracing::info!(
                    run_dir = %run_dir.display(),
                    generation = publication.pointer.generation,
                    manifest_sha256 = %publication.pointer.manifest_sha256,
                    "eval report: immutable report generation published"
                );
                return Ok(outcome);
            }
            Err(error) => {
                tracing::warn!(
                    run_dir = %run_dir.display(),
                    %error,
                    "eval report: the immutable report publication was not established; the \
                     report documents are still written without it, and watchers see the axis \
                     honestly — pending/unavailable, or the older verified publication \
                     presented stale, never as the current final report"
                );
            }
        }
    }
    build_and_publish_report(run_dir)
}

/// Whether the directory carries the contract a public generation binds: a
/// suite plan (seed and direct-terminal plans have no suite admission and
/// never publish) AND its `journal.jsonl` (a suite plan without it never
/// executed — there is no lineage to bind, and the document write stays
/// document-only). A linked or non-file journal entry reads as no lineage
/// here; the publisher's own no-follow reads remain the content gate.
fn publishes_public_generation(run_dir: &Path) -> Result<bool, ReportError> {
    Ok(reader::read_plan(run_dir)?.is_suite
        && std::fs::symlink_metadata(run_dir.join("journal.jsonl"))
            .is_ok_and(|metadata| metadata.is_file()))
}

fn build_and_publish_report(run_dir: &Path) -> Result<ReportOutcome, ReportError> {
    let data = reader::read_run_dir(run_dir)?;
    publish_report_data(run_dir, data)
}

/// The Harbor-divergence label for the native denominator rule: trials
/// whose verification settled without an established scalar reward (verifier
/// timeout, absent or malformed reward, or a non-scalar/empty reward
/// document) are excluded from the native pass@1/pass@k denominators, while
/// Harbor grades the same dispositions 0 in its dataset means (a trial with
/// no usable verifier result contributes `None` → 0 in
/// Harbor's `aggregate_reward_dicts`). Emitted only when
/// such trials exist; the parity view is the derived `dataset-metrics.json`.
fn harbor_divergence_caveat(data: &RunData) -> Option<String> {
    let excluded = data
        .profiles
        .values()
        .flat_map(|profile| &profile.tasks)
        .flat_map(|task| &task.repetitions)
        .filter(|repetition| {
            matches!(
                repetition.classification,
                TrialClassification::Excluded {
                    reason: ExclusionReason::InvalidVerifier
                }
            )
        })
        .count();
    (excluded > 0).then(|| {
        format!(
            "harbor-divergence: {excluded} trial(s) settled without an established scalar reward \
             (verifier timeout, absent or malformed reward, or a non-scalar reward document); \
             native pass@1/pass@k exclude them from the denominators, while Harbor grades them 0 \
             in dataset means — the Harbor-parity view is dataset-metrics.json"
        )
    })
}

fn step_capture_caveats(data: &RunData) -> Vec<String> {
    if data.step_capture.is_empty() {
        return Vec::new();
    }
    let mut caveats = vec!["step capture: persisted observation correspondence only, with no capture copy; request ownership, source authentication and per-step metrics remain unestablished; independent of grade".to_owned()];
    for reading in &data.step_capture {
        let repetition = &reading.step.attempt.repetition;
        if !data.plan.task_ids.contains(&repetition.task_id)
            || !data
                .plan
                .profile_ids
                .contains(&repetition.endpoint_profile_id)
        {
            caveats.push(
                "step capture: journal coordinates outside the admitted report plan".to_owned(),
            );
            continue;
        }
        let profile = if is_shareable_token(&repetition.endpoint_profile_id) {
            repetition.endpoint_profile_id.as_str()
        } else {
            "redacted_profile"
        };
        caveats.push(format!(
            "step capture: profile={profile}, task={}, repetition={}, trial={}, step={}: {}",
            data.plan.display_id(&repetition.task_id),
            repetition.repetition_index,
            reading.step.attempt.trial_index,
            reading.step.ordinal,
            reading.status.label()
        ));
    }
    caveats
}

fn publish_report_data(run_dir: &Path, data: RunData) -> Result<ReportOutcome, ReportError> {
    let trials: usize = data
        .profiles
        .values()
        .map(|profile| {
            profile
                .tasks
                .iter()
                .map(|task| task.repetitions.len())
                .sum::<usize>()
        })
        .sum();
    tracing::info!(
        run_dir = %run_dir.display(),
        profiles = data.profiles.len(),
        trials,
        "eval report: run directory read; building report"
    );
    let write_started = std::time::Instant::now();
    let mut profiles = BTreeMap::new();
    for (profile_id, profile) in &data.profiles {
        profiles.insert(
            profile_id.clone(),
            bridge_profile(&data.plan, profile, data.journal_complete)?,
        );
    }
    let mut report = crate::model::report::run_report::build_report(
        env!("CARGO_PKG_VERSION"),
        profiles,
        &crate::model::report::run_report::FidelityPosture::from_comparability(
            &data.plan.comparability,
        ),
    );
    report.caveats.extend([
        "usage: records preserve absent usage as unknown; trajectory usage counters are known-only/incomplete".to_owned(),
        "billing: crash billing is incomplete; unjournaled or unpublished calls may be missing; no dollar cost".to_owned(),
        "timing: client plane at run concurrency; co-tenancy unmeasured; no runner-overhead claim".to_owned(),
    ]);
    report.caveats.extend(harbor_divergence_caveat(&data));
    report.caveats.extend(step_capture_caveats(&data));
    if let Some(policy) = data.plan.terminal_policy.as_ref() {
        report
            .caveats
            .extend(environment::terminal_network_caveats(policy));
    } else {
        report.caveats.extend(environment::caveats(
            data.plan.environment.as_ref(),
            data.plan.seed_emulation.as_deref(),
        ));
    }
    if let Some(disclosure) = &data.plan.seed_verifier_emulation {
        report
            .caveats
            .push(format!("environment: 1 verifier(s): {disclosure}"));
    }
    report.caveats.extend(environment::cache_caveats(
        data.plan.environment.as_ref(),
        data.plan.seed_compose_cache_observation,
    ));
    if let Some(runtime) = data.plan.terminal_runtime.as_ref() {
        report
            .caveats
            .extend(environment::terminal_runtime_caveats(runtime));
    } else {
        report.caveats.extend(environment::runtime_caveats(
            data.plan.environment.as_ref(),
            data.plan.seed_runtime.as_ref(),
        ));
    }
    let json = serde_json::to_vec_pretty(&report).map_err(|source| ReportError::Corrupt {
        path: run_dir.display().to_string(),
        reason: format!("serializing the report: {source}"),
    })?;
    let mut json_bytes = json;
    json_bytes.push(b'\n');
    let json_path = run_dir.join("report.json");
    let markdown_path = run_dir.join("report.md");
    let markdown = crate::model::report::run_report::render_markdown(&report);
    // One directory barrier persists both renames; each document is still
    // individually atomic and data-synced before its rename.
    replace_atomically(
        run_dir,
        &[
            ("report.json", &json_bytes),
            ("report.md", markdown.as_bytes()),
        ],
        &fsync,
    )?;
    tracing::info!(
        run_dir = %run_dir.display(),
        report_json = %json_path.display(),
        report_md = %markdown_path.display(),
        elapsed_ms = write_started.elapsed().as_millis(),
        "eval report: report documents written"
    );
    Ok(ReportOutcome {
        report,
        json_path,
        markdown_path,
    })
}

/// The comparison's arguments.
pub struct CompareArgs {
    /// Arm A's run directory.
    pub dir_a: PathBuf,
    /// Arm B's run directory (`None`: both arms are profiles of `dir_a`).
    pub dir_b: Option<PathBuf>,
    /// Arm A's endpoint profile (`None` resolves a single-profile run).
    pub profile_a: Option<String>,
    /// Arm B's endpoint profile.
    pub profile_b: Option<String>,
    /// A `--tolerance D` override for this comparison.
    pub tolerance: Option<f64>,
    /// The comparability fields `--allow-diff` waives.
    pub allow_diff: Vec<String>,
}

/// Resolves the profile flag against a run's profiles.
fn resolve_profile(run: &RunData, flag: Option<&str>, which: &str) -> Result<String, ReportError> {
    match flag {
        Some(id) => {
            if run.plan.profile_ids.iter().any(|known| known == id) {
                Ok(id.to_owned())
            } else {
                Err(ReportError::Content(format!(
                    "no endpoint profile {id:?} for arm {which}; the run holds: {}",
                    run.plan.profile_ids.join(", ")
                )))
            }
        }
        None => match run.plan.profile_ids.as_slice() {
            [only] => Ok(only.clone()),
            _ => Err(ReportError::Content(format!(
                "arm {which} needs --endpoint-profile-{}; the run holds: {}",
                which.to_ascii_lowercase(),
                run.plan.profile_ids.join(", ")
            ))),
        },
    }
}

/// The comparability gate (claim 4): compares the two plans' comparability
/// documents field-wise; a mismatch names the differing fields and no
/// verdict is computed unless every differing field is waived by
/// `--allow-diff`.
fn check_comparability(
    plan_a: &PlanView,
    plan_b: &PlanView,
    allow_diff: &[String],
) -> Result<ComparabilityNote, ReportError> {
    let fields: BTreeSet<&String> = plan_a
        .comparability
        .keys()
        .chain(plan_b.comparability.keys())
        .collect();
    // The recorded comparability key is a field of the gate in its own
    // right: `--allow-diff comparability_key` waives a known key-version
    // change the way it waives a preimage field.
    let mut known: BTreeSet<String> = fields.iter().map(|field| (*field).clone()).collect();
    known.insert("comparability_key".to_owned());
    for waived in allow_diff {
        if !known.contains(waived) {
            return Err(ReportError::Content(format!(
                "--allow-diff names an unknown comparability field {waived:?}; valid fields: {}",
                known.into_iter().collect::<Vec<_>>().join(", ")
            )));
        }
    }
    let mut differing: Vec<String> = fields
        .into_iter()
        .filter(|field| plan_a.comparability.get(*field) != plan_b.comparability.get(*field))
        .cloned()
        .collect();
    // When both plans record a comparability key, the keys must be equal:
    // the key is versioned by meaning, so a key minted before a semantic
    // change never equals one minted after, even when
    // every preimage field this reader diffs matches. A run whose plan
    // predates the recorded key (the seed shape) carries none, and the
    // preimage diff alone decides.
    if let (Some(key_a), Some(key_b)) = (&plan_a.comparability_key, &plan_b.comparability_key)
        && key_a != key_b
    {
        differing.push("comparability_key".to_owned());
    }
    if differing.is_empty() {
        return Ok(ComparabilityNote {
            status: "matched".to_owned(),
            waived_fields: Vec::new(),
        });
    }
    let unwaived: Vec<String> = differing
        .iter()
        .filter(|field| !allow_diff.contains(field))
        .cloned()
        .collect();
    if !unwaived.is_empty() {
        return Err(ReportError::Comparability {
            fields: unwaived,
            cause: emulation_cause(plan_a, plan_b),
        });
    }
    Ok(ComparabilityNote {
        status: "waived".to_owned(),
        waived_fields: allow_diff
            .iter()
            .filter(|field| differing.contains(*field))
            .cloned()
            .collect(),
    })
}

/// Explain recorded role-platform differences without calling an UNRECORDED
/// selected platform either native or proven emulated.
fn emulation_cause(plan_a: &PlanView, plan_b: &PlanView) -> Option<&'static str> {
    let states = |plan: &PlanView| {
        let tasks: Vec<_> = plan
            .environment
            .iter()
            .flat_map(|environment| environment.iter())
            .filter(|(_, disclosure)| {
                disclosure.emulation.is_some() || disclosure.verifier_emulation.is_some()
            })
            .map(|(task, disclosure)| {
                (
                    task.clone(),
                    disclosure
                        .emulation
                        .as_ref()
                        .map(|state| state.label().into_owned()),
                    disclosure
                        .verifier_emulation
                        .as_ref()
                        .map(|state| state.label().into_owned()),
                )
            })
            .collect();
        (
            plan.seed_emulation.clone(),
            plan.seed_verifier_emulation.clone(),
            tasks,
        )
    };
    if states(plan_a) == states(plan_b) {
        return None;
    }
    let unrecorded = |plan: &PlanView| {
        plan.seed_platform_unrecorded
            || plan.environment.as_ref().is_some_and(|environment| {
                environment
                    .values()
                    .any(|disclosure| disclosure.has_unrecorded_image_platform())
            })
    };
    if unrecorded(plan_a) || unrecorded(plan_b) {
        return Some(
            "runs differ in recorded image-platform state; a selected agent or verifier platform/emulation is UNRECORDED, so native execution and timing equivalence are not established",
        );
    }
    let is_emulated = |plan: &PlanView| {
        plan.seed_emulation.is_some()
            || plan.seed_verifier_emulation.is_some()
            || plan.environment.as_ref().is_some_and(|environment| {
                environment.values().any(|disclosure| {
                    disclosure.emulation.is_some() || disclosure.verifier_emulation.is_some()
                })
            })
    };
    (is_emulated(plan_a) != is_emulated(plan_b)).then_some(
        "one run ran task images under a recorded emulation label (such as amd64_on_arm64, linux/amd64 images on a linux/arm64 Docker daemon) and the other ran them natively",
    )
}

/// The report's pinned severity rank for a non-scored coverage label:
/// harness fault > infrastructure failure > excluded > unscored. `None` for a
/// label outside that order (never produced for a non-scored repetition).
fn coverage_severity(label: &str) -> Option<u8> {
    if label.starts_with("harness_fault") {
        Some(0)
    } else if label.starts_with("infrastructure_failed") {
        Some(1)
    } else if label.starts_with("excluded") {
        Some(2)
    } else if label.starts_with("unscored") {
        Some(3)
    } else {
        None
    }
}

/// One arm's coverage label for a task.
fn coverage_label(task: Option<&reader::TaskData>) -> String {
    let Some(task) = task else {
        return "not_present".to_owned();
    };
    if task.eligible == Some(false) {
        return "ineligible".to_owned();
    }
    let mut label: Option<String> = None;
    for rep in &task.repetitions {
        let current = match &rep.classification {
            TrialClassification::Scored { .. } => "scored".to_owned(),
            other => format!(
                "{}:{}",
                crate::model::report::run_report::classification_kind(other),
                classification_reason(other).unwrap_or_default()
            ),
        };
        if current == "scored" {
            return "scored".to_owned();
        }
        // The most severe non-scored classification wins, in the report's
        // pinned order. Comparing the declared ranks (rather than testing each
        // pair of kinds) keeps a later, more severe repetition from being
        // dropped when a less severe one was recorded first: an `excluded`
        // repetition after an `unscored` one must still label the task
        // `excluded`, or the compare layer would read the task as
        // valid-but-unscorable evidence and let a total outage take the
        // degenerate `within` verdict.
        let replace = match (&label, coverage_severity(&current)) {
            (None, _) => true,
            (Some(existing), Some(severity)) => {
                coverage_severity(existing).is_none_or(|existing| severity < existing)
            }
            (Some(_), None) => false,
        };
        if replace {
            label = Some(current);
        }
    }
    label.unwrap_or_else(|| "not_run".to_owned())
}

/// Whether a task enters the comparison set: eligible in both arms (when
/// the arm carries eligibility) and scored in both.
fn is_compared(task_a: &reader::TaskData, task_b: &reader::TaskData) -> bool {
    task_a.eligible != Some(false)
        && task_b.eligible != Some(false)
        && task_a
            .repetitions
            .iter()
            .any(|rep| matches!(rep.classification, TrialClassification::Scored { .. }))
        && task_b
            .repetitions
            .iter()
            .any(|rep| matches!(rep.classification, TrialClassification::Scored { .. }))
}

/// One arm's per-repetition pass outcomes, in repetition order.
fn passes(task: &reader::TaskData) -> Vec<bool> {
    task.repetitions
        .iter()
        .filter_map(|rep| match &rep.classification {
            TrialClassification::Scored { passed, .. } => Some(*passed),
            _ => None,
        })
        .collect()
}

/// The arms' score authorities must be single and shared (never pooled).
fn check_authorities(arms: &[&reader::ProfileData]) -> Result<(), ReportError> {
    let mut authorities = BTreeSet::new();
    for arm in arms {
        for task in &arm.tasks {
            for rep in &task.repetitions {
                if let TrialClassification::Scored { authority, .. } = &rep.classification {
                    authorities.insert(authority.as_str().to_owned());
                }
            }
        }
    }
    if authorities.len() > 1 {
        return Err(ReportError::MixedAuthority(
            authorities.into_iter().collect::<Vec<_>>().join(", "),
        ));
    }
    Ok(())
}

/// Runs the comparison (claim 4's comparability gate first; no verdict is
/// computed on a mismatch).
pub fn compare_runs(args: &CompareArgs) -> Result<CompareDocument, ReportError> {
    let run_a = reader::read_run_dir(&args.dir_a)?;
    let run_b = args
        .dir_b
        .as_deref()
        .map(reader::read_run_dir)
        .transpose()?;
    let profile_a = resolve_profile(&run_a, args.profile_a.as_deref(), "A")?;
    let profile_b = match &run_b {
        Some(run_b) => resolve_profile(run_b, args.profile_b.as_deref(), "B")?,
        None => resolve_profile(&run_a, args.profile_b.as_deref(), "B")?,
    };
    let data_a = run_a.profiles.get(&profile_a).ok_or_else(|| {
        ReportError::Content(format!("arm A profile {profile_a:?} holds no tasks"))
    })?;
    let data_b = match &run_b {
        Some(run_b) => run_b.profiles.get(&profile_b).ok_or_else(|| {
            ReportError::Content(format!("arm B profile {profile_b:?} holds no tasks"))
        })?,
        None => run_a.profiles.get(&profile_b).ok_or_else(|| {
            ReportError::Content(format!("arm B profile {profile_b:?} holds no tasks"))
        })?,
    };
    if run_b.is_none() && profile_a == profile_b {
        return Err(ReportError::Usage(
            "a one-directory comparison needs two distinct endpoint profiles".to_owned(),
        ));
    }
    let comparability = match &run_b {
        Some(run_b) => check_comparability(&run_a.plan, &run_b.plan, &args.allow_diff)?,
        None => ComparabilityNote {
            status: "same_run".to_owned(),
            waived_fields: Vec::new(),
        },
    };
    check_authorities(&[data_a, data_b])?;

    // Join on protected raw ids; a public marking on one arm never
    // declassifies the other arm. Display ids and clusters use DIR_A's key.
    let mut display_plan = run_a.plan.clone();
    if let Some(run_b) = &run_b {
        for task_id in run_a.plan.task_ids.iter().chain(&run_b.plan.task_ids) {
            if !run_b.plan.is_public(task_id) {
                display_plan.private_tasks.insert(task_id.clone());
            }
        }
    }
    let tasks_a: BTreeMap<&str, &reader::TaskData> = data_a
        .tasks
        .iter()
        .map(|task| (task.raw_id.as_str(), task))
        .collect();
    let tasks_b: BTreeMap<&str, &reader::TaskData> = data_b
        .tasks
        .iter()
        .map(|task| (task.raw_id.as_str(), task))
        .collect();
    let mut compared = Vec::new();
    let mut asymmetric = Vec::new();
    let mut symmetric_non_evidence = Vec::new();
    for raw_id in tasks_a
        .keys()
        .copied()
        .chain(tasks_b.keys().copied())
        .collect::<BTreeSet<_>>()
    {
        let task_a = tasks_a.get(&raw_id);
        let task_b = tasks_b.get(&raw_id);
        if let (Some(task_a), Some(task_b)) = (task_a, task_b)
            && is_compared(task_a, task_b)
        {
            compared.push(PairedTask {
                task: display_plan.display_id(raw_id),
                repo: display_plan.display_repo(raw_id),
                rows: crate::model::report::statistics::PairedTaskRows {
                    passes_a: passes(task_a),
                    passes_b: passes(task_b),
                },
            });
            continue;
        }
        let label_a = coverage_label(task_a.copied());
        let label_b = coverage_label(task_b.copied());
        if label_a != label_b {
            asymmetric.push(AsymmetricTask {
                task: display_plan.display_id(raw_id),
                arm_a: label_a,
                arm_b: label_b,
            });
        } else if label_a != "scored" {
            // Symmetric non-evidence: the compare layer
            // reads it to keep the degenerate `within` honest — a total
            // outage in both arms is inconclusive, never within. (Equal
            // `scored` labels are paired by `is_compared` above.)
            symmetric_non_evidence.push(crate::model::report::compare::SymmetricTask {
                task: display_plan.display_id(raw_id),
                label: label_a,
            });
        }
    }
    // The one-directory comparison's arms share the run's recorded posture.
    let plan_b = run_b.as_ref().map_or(&run_a.plan, |run_b| &run_b.plan);
    let input = CompareInput {
        profile_a,
        profile_b,
        tasks: compared,
        asymmetric,
        symmetric_non_evidence,
        comparability,
        fidelity_a: crate::model::report::run_report::FidelityPosture::from_comparability(
            &run_a.plan.comparability,
        ),
        fidelity_b: crate::model::report::run_report::FidelityPosture::from_comparability(
            &plan_b.comparability,
        ),
    };
    let options = CompareOptions {
        tolerance: args.tolerance,
        d0: crate::model::report::compare::DEFAULT_TOLERANCE,
        d0_source: crate::model::report::compare::ToleranceSource::Default,
        permutation_source: Box::new(RngUniformSource::seeded(PERMUTATION_SEED)),
        bootstrap_source: Box::new(RngUniformSource::seeded(BOOTSTRAP_SEED)),
    };
    let mut output = crate::model::report::compare::compare(input, options);
    for (arm, plan) in [("A", &run_a.plan), ("B", plan_b)] {
        if let Some(policy) = plan.terminal_policy.as_ref() {
            output.caveats.extend(
                environment::terminal_network_caveats(policy)
                    .into_iter()
                    .map(|caveat| format!("arm {arm}: {caveat}")),
            );
        }
        if let Some(runtime) = plan.terminal_runtime.as_ref() {
            output.caveats.extend(
                environment::terminal_runtime_caveats(runtime)
                    .into_iter()
                    .map(|caveat| format!("arm {arm}: {caveat}")),
            );
        }
        output.caveats.extend(
            environment::cache_caveats(
                plan.environment.as_ref(),
                plan.seed_compose_cache_observation,
            )
            .into_iter()
            .map(|caveat| format!("arm {arm}: {caveat}")),
        );
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runs::reporting::id_hash;

    /// The report pair shares one directory barrier issued after both
    /// documents are data-synced and renamed; any failed barrier before the
    /// renames leaves both previous documents and no temporaries.
    #[test]
    fn report_pair_shares_one_directory_barrier_after_both_data_barriers() {
        let run_dir = tempfile::tempdir().unwrap();
        let root = run_dir.path();
        let pair: [(&str, &[u8]); 2] = [("report.json", b"{}\n"), ("report.md", b"# new\n")];
        let seen = std::cell::RefCell::new(Vec::new());
        let record = |fail_at: Option<usize>| {
            let seen = &seen;
            move |barrier: Barrier<'_>| {
                let label = match barrier {
                    Barrier::File(_, path) => format!("file {}", path.display()),
                    Barrier::Directory(path) => format!("dir {}", path.display()),
                };
                seen.borrow_mut().push(label);
                if fail_at == Some(seen.borrow().len() - 1) {
                    return Err(ReportError::io(
                        "syncing",
                        Path::new("injected"),
                        std::io::Error::other("injected barrier failure"),
                    ));
                }
                fsync(barrier)
            }
        };
        replace_atomically(root, &pair, &record(None)).unwrap();
        assert_eq!(
            seen.take(),
            [
                format!("file {}", root.join(".report.json.tmp").display()),
                format!("file {}", root.join(".report.md.tmp").display()),
                format!("dir {}", root.display()),
            ]
        );
        assert_eq!(std::fs::read(root.join("report.md")).unwrap(), b"# new\n");
        let next: [(&str, &[u8]); 2] = [("report.json", b"[]\n"), ("report.md", b"# next\n")];
        for fail_at in 0..2 {
            assert!(replace_atomically(root, &next, &record(Some(fail_at))).is_err());
            seen.take();
            assert_eq!(std::fs::read(root.join("report.json")).unwrap(), b"{}\n");
            assert_eq!(std::fs::read(root.join("report.md")).unwrap(), b"# new\n");
            let mut names = std::fs::read_dir(root)
                .unwrap()
                .map(|entry| entry.unwrap().file_name().into_string().unwrap())
                .collect::<Vec<_>>();
            names.sort();
            assert_eq!(names, ["report.json", "report.md"], "barrier {fail_at}");
        }
        // The directory barrier follows both renames: its failure withholds
        // success even though both new documents are already visible.
        assert!(replace_atomically(root, &next, &record(Some(2))).is_err());
        assert_eq!(std::fs::read(root.join("report.md")).unwrap(), b"# next\n");
    }

    /// A held run directory is a runtime condition of that directory, not a
    /// command-line usage error: `eval report` on a live run must not print
    /// the `usage:` arm, which the exit-code policy reserves for argv-shape
    /// refusals, and must keep the ordinary runtime exit class.
    #[test]
    fn a_held_run_directory_is_not_reported_as_a_usage_error() {
        let temporary = tempfile::tempdir().unwrap();
        let _held = crate::runs::scheduler::RunDirLock::acquire(temporary.path()).unwrap();
        // `ReportOutcome` deliberately carries no `Debug`, so unwrap the
        // refusal by hand instead of `expect_err`.
        let error = match write_report(temporary.path()) {
            Ok(_) => panic!("a held run directory refuses"),
            Err(error) => error,
        };
        let message = error.to_string();
        assert!(
            !message.starts_with("usage:"),
            "a lock failure is a runtime failure, not a usage error: {message}"
        );
        assert!(
            matches!(&error, ReportError::Content(_)),
            "a held run directory is decided from the directory's own state, not argv: {error:?}"
        );
        assert!(
            message.contains("holds the run directory"),
            "the refusal still names the lock holder: {message}"
        );
    }

    #[test]
    fn production_streams_match_the_pinned_oracle() {
        // The claim-1 bridge: the production adapter's stream is the oracle
        // stream (rand_pcg's own vector is pinned in eval-report's tests).
        let mut permutation = RngUniformSource::seeded(PERMUTATION_SEED);
        let expected: [u64; 4] = [
            14592573955371347758,
            14547200062814599253,
            8715480329312436555,
            10440357430778724697,
        ];
        for want in expected {
            assert_eq!(permutation.next_u64(), want);
        }
        let mut bootstrap = RngUniformSource::seeded(BOOTSTRAP_SEED);
        let expected: [u64; 4] = [
            17935912194135991409,
            10652174888445181920,
            17221871080753795410,
            460858167141353485,
        ];
        for want in expected {
            assert_eq!(bootstrap.next_u64(), want);
        }
    }

    #[test]
    fn cache_method_comparability_does_not_invent_an_emulation_difference() {
        let mut a = PlanView::empty_for_test();
        let mut b = PlanView::empty_for_test();
        a.comparability.insert(
            "verifier_compose_cache_observation".into(),
            "physical_existence_fallback_unproven".into(),
        );
        b.comparability.insert(
            "verifier_compose_cache_observation".into(),
            "host_invalidation_observed".into(),
        );
        assert!(matches!(
            check_comparability(&a, &b, &[]),
            Err(ReportError::Comparability { cause: None, .. })
        ));
        b.comparability = a.comparability.clone();
        assert!(check_comparability(&a, &b, &[]).is_ok());
    }

    #[test]
    fn comparability_names_differing_fields() {
        let mut plan_a = PlanView::empty_for_test();
        let mut plan_b = PlanView::empty_for_test();
        plan_a
            .comparability
            .insert("sampling".to_owned(), "a".to_owned());
        plan_b
            .comparability
            .insert("sampling".to_owned(), "b".to_owned());
        let error = check_comparability(&plan_a, &plan_b, &[]).unwrap_err();
        assert!(
            matches!(error, ReportError::Comparability { ref fields, cause: None } if fields == &["sampling"])
        );
        let note = check_comparability(&plan_a, &plan_b, &["sampling".to_owned()]).unwrap();
        assert_eq!(note.status, "waived");
        assert_eq!(note.waived_fields, ["sampling"]);
        let error = check_comparability(&plan_a, &plan_b, &["bogus".to_owned()]).unwrap_err();
        assert!(matches!(error, ReportError::Content(_)));
    }

    #[test]
    fn comparability_enforces_the_recorded_key_when_both_sides_carry_one() {
        // The key is versioned by meaning — equal preimage
        // fields with differing recorded keys refuse, naming the key.
        let mut plan_a = PlanView::empty_for_test();
        let mut plan_b = PlanView::empty_for_test();
        plan_a.comparability_key = Some("aa".repeat(32));
        plan_b.comparability_key = Some("bb".repeat(32));
        let error = check_comparability(&plan_a, &plan_b, &[]).unwrap_err();
        let differing = match &error {
            ReportError::Comparability { fields, .. } => fields.clone(),
            other => panic!("expected a comparability refusal, got {other}"),
        };
        assert_eq!(differing, ["comparability_key".to_owned()]);
        // The waiver treats the key as a field of the gate.
        let note =
            check_comparability(&plan_a, &plan_b, &["comparability_key".to_owned()]).unwrap();
        assert_eq!(note.status, "waived");
        assert_eq!(note.waived_fields, ["comparability_key"]);
        // Equal keys match.
        plan_b.comparability_key = plan_a.comparability_key.clone();
        let note = check_comparability(&plan_a, &plan_b, &[]).unwrap();
        assert_eq!(note.status, "matched");
        // A plan without a recorded key (the seed shape)
        // keeps the preimage-only behavior.
        plan_b.comparability_key = None;
        let note = check_comparability(&plan_a, &plan_b, &[]).unwrap();
        assert_eq!(note.status, "matched");
        // A differing preimage field is still named beside the key.
        plan_b.comparability_key = Some("cc".repeat(32));
        plan_b
            .comparability
            .insert("sampling".to_owned(), "b".to_owned());
        let error = check_comparability(&plan_a, &plan_b, &[]).unwrap_err();
        let differing = match &error {
            ReportError::Comparability { fields, .. } => fields.clone(),
            other => panic!("expected a comparability refusal, got {other}"),
        };
        assert_eq!(
            differing,
            ["sampling".to_owned(), "comparability_key".to_owned()]
        );
    }

    #[test]
    fn an_emulated_versus_native_refusal_names_emulation() {
        let mut native = PlanView::empty_for_test();
        let mut emulated = PlanView::empty_for_test();
        native
            .comparability
            .insert("image_ledger_sha256".to_owned(), "a".to_owned());
        emulated
            .comparability
            .insert("image_ledger_sha256".to_owned(), "b".to_owned());
        emulated.seed_emulation = Some(
            crate::runs::scheduler::plan::emulation_disclosure(&serde_json::json!(
                "amd64_on_arm64"
            ))
            .unwrap(),
        );
        let error = check_comparability(&native, &emulated, &[]).unwrap_err();
        assert!(
            error.to_string().contains(
                "differing fields: image_ledger_sha256 (one run ran task images under a recorded emulation label"
            ),
            "{error}"
        );
        // Two emulated runs that differ elsewhere name no emulation cause.
        native.seed_emulation = emulated.seed_emulation.clone();
        let error = check_comparability(&native, &emulated, &[]).unwrap_err();
        assert!(
            matches!(error, ReportError::Comparability { cause: None, .. }),
            "{error}"
        );
    }

    #[test]
    fn unrecorded_verifier_comparability_refusal_never_calls_it_native_or_emulated() {
        let mut native = PlanView::empty_for_test();
        let mut unrecorded = PlanView::empty_for_test();
        native
            .comparability
            .insert("image_ledger_sha256".into(), "a".into());
        unrecorded
            .comparability
            .insert("image_ledger_sha256".into(), "b".into());
        unrecorded.seed_verifier_emulation = Some(
            crate::runs::scheduler::plan::emulation_disclosure(&serde_json::json!("unrecorded"))
                .unwrap(),
        );
        unrecorded.seed_platform_unrecorded = true;
        let error = check_comparability(&native, &unrecorded, &[]).unwrap_err();
        let text = error.to_string();
        assert!(text.contains("UNRECORDED"));
        assert!(text.contains("native execution and timing equivalence are not established"));
        assert!(!text.contains("other ran them natively"));
        native.seed_verifier_emulation = unrecorded.seed_verifier_emulation.clone();
        native.seed_platform_unrecorded = true;
        assert!(matches!(
            check_comparability(&native, &unrecorded, &[]),
            Err(ReportError::Comparability { cause: None, .. })
        ));
    }

    #[test]
    fn stop_labels_read_the_wire_forms() {
        let (kind, detail) = stop_labels(&AgentStopReason::Submitted);
        assert_eq!(kind, "submitted");
        assert_eq!(detail, None);
        let (kind, detail) = stop_labels(&AgentStopReason::Limit {
            limit: aiperf_core::model::agent::limits::AgentLimitKind::ModelCalls,
        });
        assert_eq!(kind, "limit");
        assert_eq!(detail.as_deref(), Some("model_calls"));
    }

    #[test]
    fn harbor_divergence_caveat_labels_invalid_verifier_exclusions() {
        let repetition = |classification| reader::RepData {
            repetition: 0,
            classification,
            reward: None,
            stop: None,
            counters: None,
            external_terminal: None,
            recorded: true,
        };
        let data = |classifications: Vec<TrialClassification>| RunData {
            plan: PlanView::empty_for_test(),
            profiles: BTreeMap::from([(
                "p".to_owned(),
                reader::ProfileData {
                    tasks: vec![reader::TaskData {
                        raw_id: "org__repo-1".to_owned(),
                        eligible: None,
                        ineligible_reason: None,
                        repetitions: classifications.into_iter().map(repetition).collect(),
                    }],
                },
            )]),
            journal_complete: Some(true),
            step_capture: Vec::new(),
        };

        // No invalid-verifier exclusions: no divergence label.
        assert!(
            harbor_divergence_caveat(&data(vec![
                TrialClassification::Scored {
                    passed: true,
                    authority: crate::model::report::vocabulary::Authority::AiperfVerified,
                },
                TrialClassification::Unscored {
                    reason: crate::model::report::classification::UnscoredReason::NoVerifierInput,
                },
            ]))
            .is_none()
        );

        // The label fires with the exact count once any trial settles
        // without an established scalar reward.
        let caveat = harbor_divergence_caveat(&data(vec![
            TrialClassification::Excluded {
                reason: ExclusionReason::InvalidVerifier,
            },
            TrialClassification::Excluded {
                reason: ExclusionReason::InvalidVerifier,
            },
            TrialClassification::Excluded {
                reason: ExclusionReason::Cancelled,
            },
        ]))
        .expect("invalid-verifier exclusions are labeled");
        assert!(
            caveat.starts_with("harbor-divergence: 2 trial(s)"),
            "{caveat}"
        );
        assert!(caveat.contains("Harbor grades them 0"), "{caveat}");
        assert!(caveat.contains("dataset-metrics.json"), "{caveat}");
    }

    fn coverage_task(repetitions: Vec<TrialClassification>) -> reader::TaskData {
        reader::TaskData {
            raw_id: "org__repo-1".to_owned(),
            eligible: None,
            ineligible_reason: None,
            repetitions: repetitions
                .into_iter()
                .map(|classification| reader::RepData {
                    repetition: 0,
                    classification,
                    reward: None,
                    stop: None,
                    counters: None,
                    external_terminal: None,
                    recorded: true,
                })
                .collect(),
        }
    }

    /// The compare layer reads this label to decide whether a task is
    /// valid-but-unscorable evidence (`unscored:*`, which keeps the degenerate
    /// `within`) or a coverage gap (`excluded:*`, which forces
    /// `inconclusive`). The label must therefore follow the report's pinned
    /// order — harness fault > infrastructure failure > excluded > unscored —
    /// regardless of the order the repetitions were recorded in.
    #[test]
    fn coverage_label_follows_the_pinned_severity_order() {
        use crate::model::report::classification::UnscoredReason;
        let unscored = || TrialClassification::Unscored {
            reason: UnscoredReason::NoVerifierInput,
        };
        let excluded = || TrialClassification::Excluded {
            reason: ExclusionReason::Cancelled,
        };
        let infrastructure = || TrialClassification::InfrastructureFailed {
            cause: aiperf_core::model::agent::stop::InfrastructureCause::ContainerLost,
            trials: 1,
        };
        let harness = || TrialClassification::HarnessFault {
            code: aiperf_core::model::agent::stop::HarnessFaultCode::RetireAccounting,
        };

        // A valid-but-unscorable repetition recorded before an excluded one
        // must not hide the exclusion.
        assert_eq!(
            coverage_label(Some(&coverage_task(vec![unscored(), excluded()]))),
            "excluded:cancelled"
        );
        assert_eq!(
            coverage_label(Some(&coverage_task(vec![excluded(), unscored()]))),
            "excluded:cancelled"
        );
        // Every other transition of the pinned order is unchanged in both
        // recording orders.
        for (repetitions, expected) in [
            (
                vec![unscored(), infrastructure()],
                "infrastructure_failed:container_lost",
            ),
            (
                vec![infrastructure(), unscored()],
                "infrastructure_failed:container_lost",
            ),
            (
                vec![excluded(), infrastructure()],
                "infrastructure_failed:container_lost",
            ),
            (
                vec![infrastructure(), excluded()],
                "infrastructure_failed:container_lost",
            ),
            (
                vec![unscored(), harness()],
                "harness_fault:retire_accounting",
            ),
            (
                vec![harness(), unscored()],
                "harness_fault:retire_accounting",
            ),
            (
                vec![excluded(), harness()],
                "harness_fault:retire_accounting",
            ),
            (
                vec![harness(), excluded()],
                "harness_fault:retire_accounting",
            ),
            (
                vec![infrastructure(), harness()],
                "harness_fault:retire_accounting",
            ),
            (
                vec![harness(), infrastructure()],
                "harness_fault:retire_accounting",
            ),
            (vec![unscored(), unscored()], "unscored:no_verifier_input"),
            (vec![excluded(), excluded()], "excluded:cancelled"),
        ] {
            assert_eq!(
                coverage_label(Some(&coverage_task(repetitions.clone()))),
                expected,
                "{repetitions:?}"
            );
        }
        // A scored repetition still wins outright.
        assert_eq!(
            coverage_label(Some(&coverage_task(vec![
                excluded(),
                TrialClassification::Scored {
                    passed: false,
                    authority: crate::model::report::vocabulary::Authority::AiperfVerified,
                },
            ]))),
            "scored"
        );
        assert_eq!(coverage_label(None), "not_present");
    }

    #[test]
    fn display_ids_hash_only_private_tasks() {
        let mut plan = PlanView::empty_for_test();
        plan.visibility_public = true;
        plan.private_tasks.insert("corp-internal-7".to_owned());
        assert_eq!(
            plan.display_id("django__django-16379"),
            "django__django-16379"
        );
        let hashed = plan.display_id("corp-internal-7");
        assert_eq!(hashed.len(), 16);
        assert!(hashed.chars().all(|c| c.is_ascii_hexdigit()));
        // The keyed form matches the id_hash owner.
        assert_eq!(
            hashed,
            id_hash::keyed_task_hash(&plan.hash_key, "corp-internal-7")
        );
        assert_eq!(plan.display_repo("corp-internal-7").len(), 16);
    }

    /// The reader's run-level `journal_complete` is the only path from a
    /// crashed suite to the report's headline `complete` flag:
    /// `read_run_dir` returns `Some(false)` for a torn journal tail and for a
    /// suite plan that never reached its `Opened` record
    /// (`reader.rs`), `bridge_profile` copies it onto every
    /// `ProfileInput`, and `aggregate_profile` folds it into `complete`
    /// (`run_report.rs`).
    ///
    /// The reader half is pinned (`read_run_dir_reports_a_torn_journal_tail_as_incomplete`,
    /// `a_suite_plan_without_a_journal_reports_incomplete`) and the aggregate
    /// half is pinned by `each_completeness_limb_makes_the_report_incomplete_on_its_own`;
    /// this test pins the **join** between them, which nothing else exercises:
    /// the scored evidence a crashed run did produce stays counted, and the
    /// run must not read complete.
    #[test]
    fn a_reader_incomplete_journal_reaches_the_report_as_incomplete() {
        use crate::model::report::run_report::aggregate_profile;
        use crate::model::report::vocabulary::Authority;

        let run = |journal_complete: Option<bool>| RunData {
            plan: PlanView::empty_for_test(),
            profiles: BTreeMap::from([(
                "p".to_owned(),
                reader::ProfileData {
                    tasks: vec![coverage_task(vec![TrialClassification::Scored {
                        passed: true,
                        authority: Authority::AiperfVerified,
                    }])],
                },
            )]),
            journal_complete,
            step_capture: Vec::new(),
        };

        // The control: the same evidence with a journal that closed clean.
        let closed = run(Some(true));
        let report = aggregate_profile(
            bridge_profile(&closed.plan, &closed.profiles["p"], closed.journal_complete).unwrap(),
        );
        assert_eq!(report.eligible, 1);
        assert_eq!(report.passed, 1);
        assert!(report.complete);

        // A journal that never closed: the evidence is still reported, and the
        // run is not complete.
        let unclosed = run(Some(false));
        let report = aggregate_profile(
            bridge_profile(
                &unclosed.plan,
                &unclosed.profiles["p"],
                unclosed.journal_complete,
            )
            .unwrap(),
        );
        assert_eq!(report.eligible, 1, "the scored task is still counted");
        assert_eq!(report.passed, 1, "the scored task still passed");
        assert_eq!(report.infrastructure_failed, 0);
        assert_eq!(report.harness_faults, 0);
        assert!(
            !report.complete,
            "a run whose journal never closed must not report complete"
        );
    }

    /// The archival-completeness decision, pinned at the join: an **archival** plan (a run
    /// directory imported from an external Harbor run) has no AIPerf journal
    /// by construction, so `read_run_dir` reports `journal_complete: None`
    /// (`an_archival_plan_without_a_journal_keeps_unknown_completeness`) and
    /// `aggregate_profile` folds `None` into `complete: true`.
    ///
    /// That is the documented decision, and it is the correct side of the
    /// usability lens: an archival run whose every planned task produced a
    /// scored outcome genuinely completed, and reporting it incomplete would
    /// be a downgrade. This exercises the reader/aggregate join for the fully
    /// scored archival shape; the missing-trial companion below covers the
    /// infrastructure-failure limb. The `report_rich` golden has both an
    /// incomplete journal close and an infrastructure-failed task, so it does
    /// not exercise the `None` fold.
    /// A change that turns `None` into "incomplete" for every shape (a
    /// plausible over-correction of the seed and direct-terminal defects)
    /// fails here instead of silently downgrading every imported archival
    /// report.
    #[test]
    fn a_complete_archival_run_reports_complete() {
        use crate::model::report::run_report::aggregate_profile;

        let dir = tempfile::tempdir().unwrap();
        // Share the exact recorded projection with the reader control. The
        // detector inspects raw acquisition-key absence, not typed decoding.
        reader::tests::write_archival_eval_run_plan(dir.path());
        reader::tests::write_archival_scored_trial(dir.path());
        assert!(!dir.path().join("journal.jsonl").exists());

        let data = reader::read_run_dir(dir.path()).unwrap();
        assert!(
            data.plan.has_archival_dataset_projection,
            "the fixture carries the archival dataset projection"
        );
        assert_eq!(
            data.journal_complete, None,
            "an imported archival run has no journal by construction"
        );
        let report = aggregate_profile(
            bridge_profile(&data.plan, &data.profiles["p"], data.journal_complete).unwrap(),
        );
        assert_eq!(report.eligible, 1);
        assert_eq!(report.passed, 1);
        assert_eq!(report.infrastructure_failed, 0);
        assert_eq!(report.harness_faults, 0);
        assert!(
            report.complete,
            "a genuinely complete archival run must still report complete"
        );
    }

    /// The archival `None` fallback does not excuse missing planned evidence:
    /// without an eligibility exclusion, a task with no trial is an
    /// infrastructure failure and makes the report incomplete.
    #[test]
    fn an_archival_run_missing_an_eligible_planned_trial_reports_incomplete() {
        use crate::model::report::run_report::aggregate_profile;

        let dir = tempfile::tempdir().unwrap();
        reader::tests::write_archival_eval_run_plan(dir.path());
        // The shared plan includes org__repo-1, but no trial was imported.
        assert!(!dir.path().join("trials").exists());
        assert!(!dir.path().join("eligibility.json").exists());
        assert!(!dir.path().join("journal.jsonl").exists());
        let data = reader::read_run_dir(dir.path()).unwrap();
        assert!(data.plan.has_archival_dataset_projection);
        assert_eq!(data.journal_complete, None);
        let missing = &data.profiles["p"].tasks[0].repetitions[0];
        assert!(
            !missing.recorded,
            "the missing trial is not measured activity"
        );
        assert!(matches!(
            missing.classification,
            crate::model::report::classification::TrialClassification::InfrastructureFailed { .. }
        ));
        let report = aggregate_profile(
            bridge_profile(&data.plan, &data.profiles["p"], data.journal_complete).unwrap(),
        );
        assert_eq!(report.eligibility_source, "plan");
        assert_eq!(report.eligible, 1);
        assert_eq!(report.passed, 0);
        assert_eq!(report.infrastructure_failed, 1);
        assert_eq!(report.harness_faults, 0);
        assert!(
            !report.complete,
            "None never bypasses missing eligible-task evidence"
        );

        let written = write_report(dir.path()).unwrap();
        assert!(!written.report.profiles["p"].complete);
        let json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(written.json_path).unwrap()).unwrap();
        assert_eq!(json["profiles"]["p"]["complete"], false);
        assert_eq!(json["profiles"]["p"]["infrastructure_failed"], 1);
    }
}
