// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf eval inspect` — validate and render one `aiperf.trajectory/1`
//! trial directory to stdout.
//!
//! The command reads an eval run directory (selecting one trial under
//! `trials/`) or a bare trial directory, and always validates first:
//! strict canonical decode, dense sequence, payload digests against
//! `blobs.idx`, and the trial seal (`trial.json`'s trajectory SHA-256 and
//! record count) when the seal exists. Any failure exits before anything is
//! rendered.
//!
//! `trials/**` content is Sensitive (prompts, model outputs, tool I/O).
//! `--redact` renders the same trial through
//! [`aiperf_results::agent::redact::TrajectoryRedactor`] — payloads elided with their
//! lengths, user-derived labels pseudonymized under the run's Protected
//! report hash key (or omitted when the command inspects a bare trial
//! directory with no key) — so the output is Protected and shareable.

mod render;
mod view;

use std::path::{Path, PathBuf};

use aiperf_core::fsio::text::terminal_safe;
use aiperf_core::model::agent::trajectory::TrajectoryRecord;
use aiperf_engine::kernel::agent::read::{
    TrajectoryReadError, read_metadata_file, read_trajectory,
};
#[cfg(unix)]
use aiperf_engine::kernel::agent::read::{read_metadata_file_at, read_trajectory_at};
use aiperf_results::agent::redact::TrajectoryRedactor;
use serde::Deserialize;

pub use render::{render_html, render_text};
pub use view::TrajectoryView;

/// The largest accepted `trial.json` / `plan.json` metadata document.
const MAX_METADATA_BYTES: u64 = 1024 * 1024;

/// The most trials `list_trials` enumerates before refusing — a runaway
/// or hostile tree errors instead of silently truncating the listing (which
/// could mis-auto-select a "single" trial).
const MAX_LISTED_TRIALS: usize = 10_000;

/// One inspection request.
#[derive(Debug, Clone)]
pub struct InspectRequest {
    /// An eval run directory or a bare trial directory.
    pub target: PathBuf,
    /// The trial selector `PROFILE/TASK[/ord-N]/rep-N[/trial-M]`; required when a
    /// run directory holds more than one trial.
    pub trial: Option<String>,
    /// Render the redacted projection (Protected) instead of the trajectory's
    /// own content.
    pub redact: bool,
}

/// The inspection failed before rendering.
#[derive(Debug, thiserror::Error)]
pub enum InspectError {
    /// The trajectory reader rejected the trial directory.
    #[error(transparent)]
    Read(#[from] TrajectoryReadError),
    /// The target is neither an eval run directory nor a trial directory.
    #[error(
        "{0} is neither an eval run directory (no trials/) nor a trial directory (no trajectory.jsonl)"
    )]
    NotInspectable(PathBuf),
    /// `--trial` was passed for a bare trial directory.
    #[error("--trial selects within an eval run directory; {0} is already a trial directory")]
    SelectorOnTrialDir(PathBuf),
    /// The selector is not `PROFILE/TASK[/ord-N]/rep-N[/trial-M]` of safe segments.
    #[error("invalid --trial selector {0:?}: expected PROFILE/TASK[/ord-N]/rep-N[/trial-M]")]
    InvalidSelector(String),
    /// The selected trial does not exist. The second field is the
    /// preformatted available-trial hint (empty when none exists).
    #[error("no trial {0} under the run directory{1}")]
    NoSuchTrial(String, String),
    /// The run directory holds no trials.
    #[error("the run directory holds no trials with a trajectory")]
    NoTrials,
    /// The run directory holds several trials and no selector was given.
    #[error(
        "the run directory holds {0} trials; select one with --trial PROFILE/TASK[/ord-N]/rep-N[/trial-M], for example {1}"
    )]
    MultipleTrials(u64, String),
    /// The run directory holds more trials than the enumeration bound.
    #[error("the run directory holds more than {MAX_LISTED_TRIALS} trials; pass --trial")]
    TooManyTrials,
    /// A directory component on the inspected path is a symlink: nothing
    /// under the run directory may be one (the eval writer never creates
    /// them), and the target directory itself is never followed through one.
    #[error("refusing a symlinked path component at {0}")]
    SymlinkedPath(PathBuf),
    /// The trial seal exists but does not match the trajectory log. The
    /// seal is an unkeyed accident guard (a SHA-256, not a signature): it
    /// catches torn or mismatched artifacts, not a forger.
    #[error(
        "trial seal mismatch: trial.json's trajectory digest or record count does not match trajectory.jsonl"
    )]
    SealMismatch,
    /// A metadata document was unreadable or malformed.
    #[error("invalid metadata document {0}")]
    InvalidMetadata(String),
    /// An I/O error occurred.
    #[error("I/O error: {0}")]
    Io(std::io::ErrorKind),
    /// Redaction over a run directory needs the run's Protected plan key;
    /// an unreadable or malformed `plan.json` fails closed — no silent
    /// downgrade to weaker redaction.
    #[error("cannot read the run's plan.json report hash key: {0}")]
    RedactionKeyUnavailable(String),
    /// OS entropy for the ephemeral key could not be minted.
    #[error("the OS RNG could not mint an ephemeral redaction key")]
    EntropyUnavailable,
}

/// The trial seal's trajectory arms (`trial.json` is eval-owned; only
/// the seal objects are strictly decoded here). Two writers seal in two
/// places: the singleton path (`run.rs`) at the top level, and the
/// suite (`trial_worker.rs`, schema [`crate::model::core::TRIAL_SCHEMA`])
/// under the agent outcome. Both name `{sha256, records}` of the same log.
#[derive(Debug, Deserialize)]
struct TrialDocument {
    /// The suite schema tag; absent on the flat writer's document.
    #[serde(default)]
    schema: Option<String>,
    #[serde(default)]
    trajectory: Option<TrialSeal>,
    #[serde(default)]
    agent: Option<AgentOutcomeArm>,
    /// The native client raw-capture lane's label; present when
    /// the trial ran with `capture.raw`.
    #[serde(default)]
    client_capture: Option<serde_json::Value>,
}

/// The suite document's agent arm: the agent outcome, when the agent ran.
#[derive(Debug, Deserialize)]
struct AgentOutcomeArm {
    #[serde(default)]
    trajectory: Option<TrialSeal>,
}

/// The seal: the writer-side digest and record count of `trajectory.jsonl`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TrialSeal {
    sha256: String,
    records: u64,
}

/// The run plan's Protected key arm.
#[derive(Debug, Deserialize)]
struct PlanDocument {
    #[serde(default)]
    report_hash_key: Option<String>,
}

/// Validate the target and build its view. Nothing renders before this
/// returns; every failure mode rejects the whole inspection.
pub fn inspect(request: &InspectRequest) -> Result<TrajectoryView, InspectError> {
    let started = std::time::Instant::now();
    // Normalize first: a trailing slash (shell tab-completion produces it)
    // would otherwise make symlink_metadata follow the link. Then the
    // operator-chosen target itself is never followed through a symlink.
    let normalized: PathBuf = request.target.components().collect();
    if std::fs::symlink_metadata(&normalized)
        .map(|metadata| metadata.file_type().is_symlink())
        .unwrap_or(false)
    {
        return Err(InspectError::SymlinkedPath(normalized));
    }
    let target = normalized
        .canonicalize()
        .map_err(|_| InspectError::NotInspectable(request.target.clone()))?;
    if !target.is_dir() {
        return Err(InspectError::NotInspectable(request.target.clone()));
    }

    let run_layout = !target.join("trajectory.jsonl").exists() && target.join("trials").is_dir();

    // The redaction plan exists before selection so the error hints never
    // print raw task ids under --redact. Run-layout redaction requires the
    // run's Protected key and fails closed when it cannot be read — no
    // silent downgrade. A bare trial directory holds no key: the redactor
    // runs under a per-invocation ephemeral key, so nothing is ever printed
    // raw or omitted.
    let redactor = if request.redact {
        if run_layout {
            Some(TrajectoryRedactor::keyed(load_run_key(&target)?))
        } else {
            Some(TrajectoryRedactor::ephemeral(ephemeral_key()?))
        }
    } else {
        None
    };

    let (trial_dir, identity, run_root) = if target.join("trajectory.jsonl").exists() {
        if request.trial.is_some() {
            return Err(InspectError::SelectorOnTrialDir(request.target.clone()));
        }
        let name = target
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "trial".to_owned());
        (target.clone(), name, None)
    } else if run_layout {
        let (dir, identity) = select_trial(&target, request.trial.as_deref(), redactor.as_ref())?;
        (dir, identity, Some(target.clone()))
    } else {
        return Err(InspectError::NotInspectable(request.target.clone()));
    };

    // The trial directory names the trial; under --redact the rendered
    // identity pseudonymizes, but this operator-side log names the path.
    // Display controls are stripped so a crafted directory name cannot inject
    // terminal escapes into the log.
    let log_trial_dir =
        aiperf_core::fsio::text::strip_display_controls(&trial_dir.to_string_lossy());
    tracing::info!(
        trial_dir = %log_trial_dir,
        redact = request.redact,
        "eval inspect: reading trial"
    );
    let read_started = std::time::Instant::now();
    let read = read_trajectory(&trial_dir)?;
    tracing::debug!(
        trial_dir = %log_trial_dir,
        records = read.records.len(),
        payload_bytes = read.payload_bytes,
        has_store = read.has_store,
        elapsed_ms = read_started.elapsed().as_millis(),
        "eval inspect: trajectory read"
    );
    let document = load_trial_document(&trial_dir)?;
    let sealed = verify_seal(&log_trial_dir, &read, document.as_ref())?;
    let keyed = run_root.as_deref().map(|root| {
        move || {
            load_run_key(root).map_err(|error| {
                InspectError::RedactionKeyUnavailable(format!(
                    "the trajectory is producer-redacted, so its labels pseudonymize for an honest header — and that needs the run key: {error}"
                ))
            })
        }
    });
    finish_inspection(
        started,
        &log_trial_dir,
        read,
        document,
        identity,
        redactor,
        keyed
            .as_ref()
            .map(|load| load as &dyn Fn() -> Result<[u8; 32], InspectError>),
        sealed,
    )
}

/// The shared inspection tail: the producer-redaction fallback (a log
/// claiming `redacted` forces the redactor even without `--redact`), content
/// and identity redaction, the view build, and the metadata projections.
/// `keyed_run_key` loads the run's Protected key when a redactor must run
/// (the caller's redact request or a producer-redacted log); `None` is a
/// bare trial directory (the ephemeral key).
#[allow(clippy::too_many_arguments)]
fn finish_inspection(
    started: std::time::Instant,
    log_label: &str,
    read: aiperf_engine::kernel::agent::read::ReadTrajectory,
    document: Option<TrialDocument>,
    identity: String,
    mut redactor: Option<TrajectoryRedactor>,
    keyed_run_key: Option<&dyn Fn() -> Result<[u8; 32], InspectError>>,
    sealed: bool,
) -> Result<TrajectoryView, InspectError> {
    if redactor.is_none() && read.redacted {
        redactor = Some(match keyed_run_key {
            Some(load) => TrajectoryRedactor::keyed(load()?),
            None => TrajectoryRedactor::ephemeral(ephemeral_key()?),
        });
    }
    let records: Vec<TrajectoryRecord> = match &redactor {
        Some(redactor) => read
            .records
            .iter()
            .map(|record| redactor.redacted(record))
            .collect(),
        None => read.records.clone(),
    };
    // Under redaction the trial identity is a user-derived label too: the
    // task segment (a possibly private task id) pseudonymizes under the run
    // key; a bare trial's directory name pseudonymizes under the ephemeral
    // key.
    let identity = match &redactor {
        Some(redactor) => redactor.redact_identity(&identity),
        None => identity,
    };

    let redacted = redactor.is_some();
    let mut view = view::build_view(&read, &records, &identity, sealed, redacted);
    let client_capture = document.and_then(|document| document.client_capture);
    view.client_capture = client_capture.map(|value| view::project_client_capture(value, redacted));
    tracing::info!(
        trial_dir = %log_label,
        records = view.header.record_count,
        sealed,
        redacted,
        elapsed_ms = started.elapsed().as_millis(),
        "eval inspect: trial ready to render"
    );
    Ok(view)
}

/// Inspect one trial beneath HELD directory custody (the evidence route's
/// admitted run root): the trial directory resolves beneath the held run
/// descriptor and every read — the trajectory, its `trial.json` metadata,
/// and the run's redaction key — is descriptor-relative, so a same-path
/// replacement of the run directory can never redirect a read into a
/// successor (the ABA case a post-read revalidation could not close).
/// `identity` is the trial's run-relative selector (the view's row
/// identity).
#[cfg(unix)]
pub fn inspect_beneath(
    run_root: &std::fs::File,
    trial_dir: &std::fs::File,
    identity: &str,
    redact: bool,
) -> Result<TrajectoryView, InspectError> {
    let started = std::time::Instant::now();
    let log_label = aiperf_core::fsio::text::strip_display_controls(identity);
    let redactor = if redact {
        Some(TrajectoryRedactor::keyed(load_run_key_at(run_root)?))
    } else {
        None
    };
    let read = read_trajectory_at(trial_dir)?;
    let document = load_trial_document_at(trial_dir)?;
    let sealed = verify_seal(identity, &read, document.as_ref())?;
    finish_inspection(
        started,
        &log_label,
        read,
        document,
        identity.to_owned(),
        redactor,
        Some(&move || {
            load_run_key_at(run_root).map_err(|error| {
                InspectError::RedactionKeyUnavailable(format!(
                    "the trajectory is producer-redacted, so its labels pseudonymize for an honest header — and that needs the run key: {error}"
                ))
            })
        }),
        sealed,
    )
}

/// Read one bounded, no-follow metadata snapshot for both seal and timing.
/// Timing metadata is not covered by the trajectory seal.
fn load_trial_document(trial_dir: &Path) -> Result<Option<TrialDocument>, InspectError> {
    let bytes = match read_metadata_file(trial_dir, "trial.json", MAX_METADATA_BYTES) {
        Ok(bytes) => bytes,
        Err(TrajectoryReadError::Io(std::io::ErrorKind::NotFound)) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let document: TrialDocument = serde_json::from_slice(&bytes)
        .map_err(|_| InspectError::InvalidMetadata("trial.json".to_owned()))?;
    Ok(Some(document))
}

/// The descriptor-relative trial-document read (the evidence route's
/// custody): `trial.json` resolves beneath the held trial descriptor.
#[cfg(unix)]
fn load_trial_document_at(
    trial_dir: &std::fs::File,
) -> Result<Option<TrialDocument>, InspectError> {
    let bytes = match read_metadata_file_at(trial_dir, "trial.json", MAX_METADATA_BYTES) {
        Ok(bytes) => bytes,
        Err(TrajectoryReadError::Io(std::io::ErrorKind::NotFound)) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let document: TrialDocument = serde_json::from_slice(&bytes)
        .map_err(|_| InspectError::InvalidMetadata("trial.json".to_owned()))?;
    Ok(Some(document))
}

/// A per-invocation redaction key from OS entropy, for targets with no run
/// key (a bare trial directory). Pseudonyms then hold within one render.
fn ephemeral_key() -> Result<[u8; 32], InspectError> {
    use rand::TryRngCore as _;
    let mut key = [0u8; 32];
    rand::rngs::OsRng
        .try_fill_bytes(&mut key)
        .map_err(|_| InspectError::EntropyUnavailable)?;
    Ok(key)
}

/// Resolve the trial directory within a run directory, honoring the
/// selector or the single-trial default. No component from `trials/`
/// downward may be a symlink.
fn select_trial(
    run_root: &Path,
    selector: Option<&str>,
    redactor: Option<&TrajectoryRedactor>,
) -> Result<(PathBuf, String), InspectError> {
    // Trial identities quoted in error hints are terminal-sanitized always
    // and pseudonymized when redacting — the hints are where private task ids
    // would otherwise leak into a Protected render's failure path.
    let hint = |identity: &str| {
        // Redact first, then sanitize: the identity's kept profile segment is
        // still untrusted text, and a hostile name can carry control
        // characters either arm would otherwise print raw.
        let identity = match redactor {
            Some(redactor) => redactor.redact_identity(identity),
            None => identity.to_owned(),
        };
        terminal_safe(&identity)
    };
    reject_symlink(&run_root.join("trials"))?;
    match selector {
        Some(selector) => {
            let segments = parse_selector(selector)?;
            let dir = checked_trial_dir(run_root, &segments)?;
            if !dir.is_dir() {
                return Err(InspectError::NoSuchTrial(
                    segments.join("/"),
                    list_trials(run_root)?
                        .first()
                        .map(|identity| format!("; available: {}", hint(identity)))
                        .unwrap_or_default(),
                ));
            }
            Ok((dir, segments.join("/")))
        }
        None => {
            let trials = list_trials(run_root)?;
            match trials.len() {
                0 => Err(InspectError::NoTrials),
                1 => {
                    let identity = trials.into_iter().next().ok_or(InspectError::NoTrials)?;
                    let segments: Vec<String> = identity.split('/').map(str::to_owned).collect();
                    let dir = checked_trial_dir(run_root, &segments)?;
                    Ok((dir, identity))
                }
                many => Err(InspectError::MultipleTrials(many as u64, hint(&trials[0]))),
            }
        }
    }
}

/// Build `run_root/trials/<segments...>` refusing any symlinked component
/// on the way down. A missing component is not an I/O error: it means the
/// selected trial does not exist.
fn checked_trial_dir(run_root: &Path, segments: &[String]) -> Result<PathBuf, InspectError> {
    let mut dir = run_root.join("trials");
    for segment in segments {
        dir.push(segment);
        match std::fs::symlink_metadata(&dir) {
            Ok(metadata) if metadata.file_type().is_symlink() => {
                return Err(InspectError::SymlinkedPath(dir));
            }
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => break,
            Err(error) => return Err(InspectError::Io(error.kind())),
        }
    }
    Ok(dir)
}

/// Reject one path if it is a symlink. A missing path is not an error: the
/// caller decides whether its absence is meaningful.
fn reject_symlink(path: &Path) -> Result<(), InspectError> {
    match std::fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            Err(InspectError::SymlinkedPath(path.to_path_buf()))
        }
        Ok(_) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(InspectError::Io(error.kind())),
    }
}

/// Parse `PROFILE/TASK[/ord-N]/rep-N[/trial-M]` into safe single path segments.
fn parse_selector(selector: &str) -> Result<Vec<String>, InspectError> {
    let segments: Vec<&str> = selector.split('/').collect();
    let has_ordinal = segments
        .get(2)
        .is_some_and(|segment| segment.starts_with("ord-"));
    let repetition_index = if has_ordinal { 3 } else { 2 };
    if segments.len() != repetition_index + 1 && segments.len() != repetition_index + 2 {
        return Err(InspectError::InvalidSelector(selector.to_owned()));
    }
    for (index, segment) in segments.iter().enumerate() {
        let valid_shape = if has_ordinal && index == 2 {
            segment
                .strip_prefix("ord-")
                .and_then(|rest| rest.parse::<u32>().ok())
                .is_some_and(|ordinal| *segment == format!("ord-{ordinal}"))
        } else if index == repetition_index {
            segment
                .strip_prefix("rep-")
                .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
        } else if index == repetition_index + 1 {
            segment
                .strip_prefix("trial-")
                .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
        } else {
            true
        };
        // split('/') leaves no separators; what remains to exclude is the
        // empty segment, the dot names, and the Windows separator.
        let safe =
            !segment.is_empty() && *segment != "." && *segment != ".." && !segment.contains('\\');
        if !valid_shape || !safe {
            return Err(InspectError::InvalidSelector(selector.to_owned()));
        }
    }
    let mut segments: Vec<String> = segments.into_iter().map(str::to_owned).collect();
    if segments.len() == repetition_index + 1 {
        segments.push("trial-0".to_owned());
    }
    Ok(segments)
}

/// Every trial identity (`profile/task[/ord-N]/rep-N/trial-M`) under a run
/// directory whose directory holds a trajectory, in sorted order. Symlinked
/// entries are skipped in the listing (the selection walk refuses them when
/// named); the enumeration is bounded and errors instead of truncating
/// silently.
fn list_trials(run_root: &Path) -> Result<Vec<String>, InspectError> {
    let mut found = Vec::new();
    let trials = run_root.join("trials");
    let profiles = match std::fs::read_dir(&trials) {
        Ok(profiles) => profiles,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(found),
        Err(error) => return Err(InspectError::Io(error.kind())),
    };
    let mut stack: Vec<(PathBuf, String)> = profiles
        .map(|entry| entry.map_err(|error| InspectError::Io(error.kind())))
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        // Only real directories are profiles: a stray regular file such as
        // `.DS_Store` is not a trial container and must not abort the listing,
        // and a symlink is refused (`DirEntry::file_type` does not follow it).
        .filter(|entry| entry.file_type().map(|kind| kind.is_dir()).unwrap_or(false))
        .map(|entry| (entry.path(), String::new()))
        .collect();
    while let Some((dir, prefix)) = stack.pop() {
        if stack.len() + found.len() > MAX_LISTED_TRIALS {
            return Err(InspectError::TooManyTrials);
        }
        let name = dir
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        let identity = if prefix.is_empty() {
            name
        } else {
            format!("{prefix}/{name}")
        };
        if dir.join("trajectory.jsonl").is_file() {
            found.push(identity);
            continue;
        }
        let children = match std::fs::read_dir(&dir) {
            Ok(children) => children,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(InspectError::Io(error.kind())),
        };
        for child in children {
            let child = child.map_err(|error| InspectError::Io(error.kind()))?;
            let kind = child
                .file_type()
                .map_err(|error| InspectError::Io(error.kind()))?;
            if kind.is_dir() {
                stack.push((child.path(), identity.clone()));
            }
        }
    }
    found.sort();
    Ok(found)
}

/// Verify the trial seal when it exists: the sealed digest and record count
/// must equal the log's exact-bytes SHA-256 and line count. An absent
/// `trial.json` renders unsealed (a bare trial, or a run still in
/// flight). The seal is an unkeyed accident guard, not adversarial integrity.
///
/// The seal arm is schema-aware. The flat writer (`run.rs`) always writes
/// the top-level `trajectory` key; it is null when no seal was recorded (no
/// agent outcome, or the sink close failed with the log on disk) — a present
/// log then contradicts the document, so the null arm fails closed. The
/// suite writer (`aiperf.eval.trial/1`) seals at `agent.trajectory`: a
/// present agent arm with no seal fails closed the same way; a suite
/// document with no agent arm (the agent never ran, or the trial was
/// interrupted before the outcome) renders unsealed, matching the
/// absent-document case.
fn verify_seal(
    trial_label: &str,
    read: &aiperf_engine::kernel::agent::read::ReadTrajectory,
    document: Option<&TrialDocument>,
) -> Result<bool, InspectError> {
    let Some(document) = document else {
        return Ok(false);
    };
    let seal = if document.schema.as_deref() == Some(crate::model::core::TRIAL_SCHEMA) {
        match &document.agent {
            Some(arm) => match &arm.trajectory {
                Some(seal) => Some(seal),
                None => {
                    return Err(InspectError::InvalidMetadata(format!(
                        "{trial_label}: the agent outcome records no trajectory seal while trajectory.jsonl exists",
                    )));
                }
            },
            // No agent arm: the agent never ran (or was interrupted before
            // the outcome) — the same honest unsealed as an absent document.
            None => None,
        }
    } else {
        match &document.trajectory {
            Some(seal) => Some(seal),
            None => {
                return Err(InspectError::InvalidMetadata(format!(
                    "{trial_label}: no trajectory seal was recorded while trajectory.jsonl exists",
                )));
            }
        }
    };
    let Some(seal) = seal else {
        return Ok(false);
    };
    let valid_digest = seal.sha256.len() == 64
        && seal
            .sha256
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    if !valid_digest {
        return Err(InspectError::InvalidMetadata(format!(
            "{trial_label}: trajectory.sha256 is not a lowercase hex SHA-256",
        )));
    }
    if seal.sha256 != read.sha256 || seal.records != read.records.len() as u64 {
        return Err(InspectError::SealMismatch);
    }
    Ok(true)
}

/// Load the run's Protected report hash key for keyed pseudonyms. Fails
/// closed on any defect — a redaction that silently switches key sources is
/// an implicit downgrade (a missing, unreadable, or malformed `plan.json`
/// included).
fn load_run_key(run_root: &Path) -> Result<[u8; 32], InspectError> {
    let bytes = read_metadata_file(run_root, "plan.json", MAX_METADATA_BYTES).map_err(|error| {
        InspectError::RedactionKeyUnavailable(match error {
            TrajectoryReadError::Io(std::io::ErrorKind::NotFound) => {
                "plan.json is missing".to_owned()
            }
            other => format!("plan.json: {other}"),
        })
    })?;
    parse_run_key(&bytes)
}

/// The descriptor-relative run-key read (the evidence route's custody): the
/// run's `plan.json` resolves beneath the held run descriptor, never through
/// its pathname.
#[cfg(unix)]
fn load_run_key_at(run_root: &std::fs::File) -> Result<[u8; 32], InspectError> {
    let bytes =
        read_metadata_file_at(run_root, "plan.json", MAX_METADATA_BYTES).map_err(|error| {
            InspectError::RedactionKeyUnavailable(match error {
                TrajectoryReadError::Io(std::io::ErrorKind::NotFound) => {
                    "plan.json is missing".to_owned()
                }
                other => format!("plan.json: {other}"),
            })
        })?;
    parse_run_key(&bytes)
}

/// The shared run-key parse: the exact `report_hash_key` hex, failing closed
/// on any defect.
fn parse_run_key(bytes: &[u8]) -> Result<[u8; 32], InspectError> {
    let document: PlanDocument = serde_json::from_slice(bytes).map_err(|error| {
        InspectError::RedactionKeyUnavailable(format!("plan.json does not parse: {error}"))
    })?;
    let hex = document.report_hash_key.ok_or_else(|| {
        InspectError::RedactionKeyUnavailable("plan.json holds no report_hash_key".to_owned())
    })?;
    if hex.len() != 64 {
        return Err(InspectError::RedactionKeyUnavailable(
            "report_hash_key is not 64 hex characters".to_owned(),
        ));
    }
    let mut key = [0u8; 32];
    for (index, pair) in hex.as_bytes().as_chunks::<2>().0.iter().enumerate() {
        let (Some(high), Some(low)) = (
            (pair[0] as char).to_digit(16),
            (pair[1] as char).to_digit(16),
        ) else {
            return Err(InspectError::RedactionKeyUnavailable(
                "report_hash_key is not 64 hex characters".to_owned(),
            ));
        };
        key[index] = (high * 16 + low) as u8;
    }
    Ok(key)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal validated-read stand-in: seal verification reads only the
    /// digest and the record count (the empty log's count is zero).
    fn read_stand_in(sha256: &str) -> aiperf_engine::kernel::agent::read::ReadTrajectory {
        aiperf_engine::kernel::agent::read::ReadTrajectory {
            records: Vec::new(),
            sha256: sha256.to_owned(),
            payload_bytes: 0,
            redacted: false,
            has_store: false,
        }
    }

    #[test]
    fn selector_grammar() {
        assert!(parse_selector("p/t/rep-0").is_ok());
        assert_eq!(
            parse_selector("p/t/rep-0").expect("valid").len(),
            4,
            "the trial index defaults"
        );
        assert!(parse_selector("p/t/rep-0/trial-3").is_ok());
        assert_eq!(
            parse_selector("p/t/ord-7/rep-0").unwrap(),
            ["p", "t", "ord-7", "rep-0", "trial-0"]
        );
        assert!(parse_selector("p/t/ord-7/rep-0/trial-3").is_ok());
        for bad in [
            "p/t/ord-x/rep-0",
            "p/t/ord-01/rep-0",
            "p/t/ord-4294967296/rep-0",
            "p/t/ord-7/trial-0",
            "p/t/ord-7/rep-0/trial-0/extra",
        ] {
            assert!(parse_selector(bad).is_err(), "{bad}");
        }
        assert!(parse_selector("p/t").is_err(), "too few segments");
        assert!(parse_selector("p/t/rep-0/trial-0/extra").is_err());
        assert!(
            parse_selector("../t/rep-0").is_err(),
            "dot-segment guard fires"
        );
        assert!(parse_selector("p/../rep-0").is_err());
        assert!(parse_selector("./t/rep-0").is_err());
        assert!(parse_selector("p/t/rep-x").is_err(), "rep- needs digits");
        assert!(parse_selector("p/t/rep-0/trial-x").is_err());
        assert!(parse_selector("p//rep-0").is_err(), "empty segment");
        assert!(parse_selector("p\\t/rep-0").is_err(), "backslash");
    }

    #[test]
    fn load_run_key_variants() {
        let root = tempfile::tempdir().expect("tempdir");
        let run = root.path();
        assert!(
            matches!(
                load_run_key(run),
                Err(InspectError::RedactionKeyUnavailable(_))
            ),
            "missing plan.json fails closed"
        );
        std::fs::write(run.join("plan.json"), "not json").expect("write");
        assert!(load_run_key(run).is_err(), "unparseable fails closed");
        std::fs::write(run.join("plan.json"), "{\"report_hash_key\":\"zz\"}").expect("write");
        assert!(load_run_key(run).is_err(), "bad hex fails closed");
        std::fs::write(run.join("plan.json"), "{\"report_hash_key\":null}").expect("write");
        assert!(load_run_key(run).is_err(), "absent arm fails closed");
        std::fs::write(
            run.join("plan.json"),
            "{\"report_hash_key\":\"000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f\"}",
        )
        .expect("write");
        let key = load_run_key(run).expect("valid key loads");
        assert_eq!(key[0], 0x00);
        assert_eq!(key[31], 0x1f);
    }

    #[test]
    fn verify_seal_arms() {
        let root = tempfile::tempdir().expect("tempdir");
        let trial = root.path().join("trial");
        std::fs::create_dir(&trial).expect("mkdir");
        let digest = "a".repeat(64);
        let read = read_stand_in(&digest);
        let verify = || {
            let document = load_trial_document(&trial)?;
            verify_seal(&trial.display().to_string(), &read, document.as_ref())
        };

        // Absent document: unsealed.
        assert!(!verify().expect("absent"));

        // Flat sealed.
        std::fs::write(
            trial.join("trial.json"),
            serde_json::json!({"trajectory": {"sha256": digest, "records": 0}}).to_string(),
        )
        .expect("write");
        assert!(verify().expect("sealed"));

        // Flat null arm with a present log: fails closed.
        std::fs::write(
            trial.join("trial.json"),
            serde_json::json!({"trajectory": null}).to_string(),
        )
        .expect("write");
        assert!(matches!(verify(), Err(InspectError::InvalidMetadata(_))));

        // Suite sealed (schema tag + agent arm).
        std::fs::write(
            trial.join("trial.json"),
            serde_json::json!({
                "schema": crate::model::core::TRIAL_SCHEMA,
                "agent": {"trajectory": {"sha256": digest, "records": 0}}
            })
            .to_string(),
        )
        .expect("write");
        assert!(verify().expect("suite sealed"));

        // Suite agent arm with no seal: fails closed.
        std::fs::write(
            trial.join("trial.json"),
            serde_json::json!({
                "schema": crate::model::core::TRIAL_SCHEMA,
                "agent": {"trajectory": null}
            })
            .to_string(),
        )
        .expect("write");
        assert!(matches!(verify(), Err(InspectError::InvalidMetadata(_))));

        // Suite with no agent arm: unsealed.
        std::fs::write(
            trial.join("trial.json"),
            serde_json::json!({
                "schema": crate::model::core::TRIAL_SCHEMA,
                "agent": null
            })
            .to_string(),
        )
        .expect("write");
        assert!(!verify().expect("no arm"));

        // Count mismatch fails closed in either shape.
        std::fs::write(
            trial.join("trial.json"),
            serde_json::json!({"trajectory": {"sha256": digest, "records": 1}}).to_string(),
        )
        .expect("write");
        assert!(matches!(verify(), Err(InspectError::SealMismatch)));
    }

    #[test]
    fn client_capture_metadata_is_optional_and_no_follow() {
        let root = tempfile::tempdir().expect("tempdir");
        let trial = root.path();
        let capture = || {
            load_trial_document(trial)
                .map(|document| document.and_then(|document| document.client_capture))
        };
        assert_eq!(capture().expect("absent document"), None);
        std::fs::write(trial.join("trial.json"), "{}").expect("write");
        assert_eq!(capture().expect("absent block"), None);
        std::fs::write(
            trial.join("trial.json"),
            "{\"client_capture\":{\"plane\":\"client\"}}",
        )
        .expect("write");
        assert_eq!(
            capture().expect("block"),
            Some(serde_json::json!({"plane":"client"}))
        );
        #[cfg(unix)]
        {
            std::fs::remove_file(trial.join("trial.json")).expect("remove fixture");
            std::os::unix::fs::symlink("/etc/passwd", trial.join("trial.json")).expect("symlink");
            assert!(capture().is_err());
        }
    }

    #[test]
    fn seal_and_metadata_share_one_snapshot() {
        let root = tempfile::tempdir().expect("tempdir");
        let digest = "a".repeat(64);
        let path = root.path().join("trial.json");
        std::fs::write(
            &path,
            serde_json::json!({
                "trajectory": {"sha256": digest, "records": 0},
                "client_capture": {"plane": "client"}
            })
            .to_string(),
        )
        .expect("write");
        let document = load_trial_document(root.path()).expect("metadata");
        std::fs::write(&path, "malformed replacement").expect("replace fixture");
        assert!(
            verify_seal(
                &root.path().display().to_string(),
                &read_stand_in(&digest),
                document.as_ref()
            )
            .expect("same snapshot seal")
        );
        assert_eq!(
            document.unwrap().client_capture,
            Some(serde_json::json!({"plane": "client"}))
        );
        assert!(
            load_trial_document(root.path()).is_err(),
            "a new read would differ"
        );
    }

    #[test]
    fn the_trial_listing_bound_errors_instead_of_truncating() {
        let root = tempfile::tempdir().expect("tempdir");
        let run = root.path();
        let trials = run.join("trials/p/t");
        // More directories than the bound, none holding a trajectory: the
        // walk must error, not silently report a subset.
        for index in 0..=MAX_LISTED_TRIALS + 1 {
            std::fs::create_dir_all(trials.join(format!("rep-{index}"))).expect("mkdir");
        }
        assert!(matches!(list_trials(run), Err(InspectError::TooManyTrials)));
    }

    #[test]
    fn a_stray_file_beside_the_profiles_does_not_hide_the_trials() {
        let root = tempfile::tempdir().expect("tempdir");
        let run = root.path();
        let trial = run.join("trials/p/t/rep-0/trial-0");
        std::fs::create_dir_all(&trial).expect("mkdir");
        std::fs::write(trial.join("trajectory.jsonl"), b"").expect("trajectory");
        // Regular files next to the profile directories (a Finder `.DS_Store`,
        // an editor backup) are not trial containers and must be ignored.
        std::fs::write(run.join("trials/.DS_Store"), b"x").expect("stray file");
        std::fs::write(run.join("trials/p/notes.txt"), b"x").expect("stray file");

        assert_eq!(
            list_trials(run).expect("the listing succeeds"),
            vec!["p/t/rep-0/trial-0".to_owned()]
        );
    }
}
