// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf eval export --format atif`: the lossy, labelled ATIF v1.8
//! projection of one eval trial's `aiperf.trajectory/1` trajectory.
//!
//! The writer is the exact inverse of the importer's accepted
//! grammar (the DTOs live in the workloads crate's recorded-agent export
//! module, beside the reader). One ATIF step is written per completed model call
//! (the RFC's one-LLM-per-step convention), with the provider's
//! `tool_call_id`s and each call's tool observations — the rendered text the
//! model read, recomputed through the preset's observation policy —
//! correlated by `source_call_id`. Before anything is written, the projection replays the
//! importer's window reconstruction against the trajectory's recorded
//! per-call request windows (the unsettled final call's recorded prefix
//! included; the last agent step is the one step no recorded window covers)
//! and refuses the export on any divergence, so a
//! written document always round-trips: export -> import reproduces the
//! native request windows on the fields the RFC defines. The reader's
//! aggregate acceptance budgets are labels, not refusals: an over-budget
//! document is written with `exceeds_import_budgets` naming each exceeded
//! budget, and the importer refuses it on its own terms.
//!
//! Losses, all labelled in `extra.aiperf_results::export`: the stop detail beyond its
//! stable kind, record linkage, format-error and provider-failed calls (their
//! rejected or absent completions never entered the request history; a format
//! error's feedback observation did, and reconstructs as the user step the
//! model read, labelled `aiperf_format_feedback` with the kind), and
//! delegated child sessions (a
//! child's exchanges never enter the parent's windows; the parent's
//! `delegate` observations carry the answers). Timing follows the
//! run-clock gate: when the trial's `trial.json` records a real clock
//! with a well-formed UTC anchor, every step carries an RFC3339 `timestamp`
//! (model-call steps anchor the call's `model_call_planned.at_ns` turn start,
//! seed steps the trial's `started.at_ns`, a format-error feedback step the
//! `format_error` record's), per-call TTFT/ITL/latency
//! scalars join from the trial's `records.jsonl` into `metrics.extra`, and
//! tool calls carry `extra.aiperf_duration_ms` — otherwise the document
//! carries no timestamps and no timing extras at all (all-or-nothing; a
//! missing stamp reads as epoch 0 in the atif2otel derivation, so a mixed
//! document is the poison). A run directory written before clock persistence
//! (no `clock` member) exports with no step timestamps and the `omitted_timing` inventory.
//! `aiperf.trajectory/1` remains the source of truth.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use chrono::{DateTime, SecondsFormat};
use serde::de::DeserializeSeed as _;
use serde_json::{Map, Value};
use sha2::{Digest as _, Sha256};

use aiperf_core::clock::UtcMonotonicAnchor;
use aiperf_core::model::agent::tool::DenyReason;
use aiperf_core::model::agent::tool::ToolTermination;
use aiperf_core::model::agent::trajectory::BlobRef;
use aiperf_core::model::agent::trajectory::ContextCompactionEvent;
use aiperf_core::model::agent::trajectory::FormatErrorKind;
use aiperf_core::model::agent::trajectory::ModelCallCompletedEvent;
use aiperf_core::model::agent::trajectory::TrajectoryEvent;
use aiperf_core::model::agent::trajectory::TrajectoryRecord;
use aiperf_core::model::exchange::wire::ChatMessage;
use aiperf_core::model::exchange::wire::ChatRole;
use aiperf_workloads::agent::blobs::{BlobResolveErrorKind, BlobResolver, FileBlobResolver};
use aiperf_workloads::agent::observation::ObservationRenderer;
use aiperf_workloads::graph::recorded_agent::export::atif::{
    self, Agent, FinalMetrics, Metrics, Observation, ObservationResult, Step, StepSource, ToolCall,
    Trajectory,
};
use aiperf_workloads::graph::recorded_agent::{
    ATIF_MAX_BYTES, MAX_ATIF_DEPTH, MAX_ATIF_REPLAY_BYTES, MAX_ATIF_STEPS,
};

use super::timing::{
    PersistedClock, RecordCallTiming, RecordsCallTiming, RecordsTimingError, persisted_clock,
    read_records_call_timing,
};
use super::{OutputWriteError, ensure_exports_dir, read_bounded, write_file_create_new};
use crate::model::wire::trial::clock::TrialClockDomain;

impl From<OutputWriteError> for AtifExportError {
    fn from(error: OutputWriteError) -> Self {
        match error {
            OutputWriteError::NotCreateNew(path) => Self::OutputNotCreateNew(path),
            OutputWriteError::Io(path, kind) => Self::OutputIo(path, kind),
        }
    }
}

/// The export never reads more than this from `plan.json` or `trial.json`.
const MAX_PLAN_BYTES: u64 = 1024 * 1024;
/// The export never reads more than this from `trajectory.jsonl` (the log
/// holds blob references only; payloads come from the digest-verified store).
const MAX_TRAJECTORY_LOG_BYTES: u64 = 256 * 1024 * 1024;
/// The export's own per-line read bound for `trajectory.jsonl`. The
/// trajectory writer's inline record cap is larger (16 MiB,
/// `MAX_INLINE_RECORD_BYTES` in the core crate's trajectory model).
const MAX_RECORD_LINE_BYTES: usize = 128 * 1024;
/// Discovery visits at most this many `trials/` entries before refusing.
const MAX_DISCOVERY_ENTRIES: usize = 4_096;
/// The ATIF function-name bound the importer enforces (1..=64 bytes).
const MAX_FUNCTION_NAME_BYTES: usize = 64;
/// The importer's model-name bound (`agent.model_name` and per-step).
const MAX_MODEL_NAME_BYTES: usize = 256;

/// The projection's run-clock gate: what the trial's persisted
/// clock identity allows this document to say.
enum TimingGate {
    /// The trial predates clock persistence: the export is byte-identical
    /// to the pre-gate output (the frozen 15-entry inventory, no stamps, no
    /// timing labels).
    Unrecorded,
    /// The clock was recorded but the gate stays closed — a virtual clock, a
    /// real clock whose run-open anchor capture failed, or a member that
    /// does not decode or fails anchor validation: the current registries
    /// and the `timing` label name the domain and the omission, and no step
    /// is stamped.
    Closed {
        /// The recorded domain, when one decoded.
        clock_domain: Option<&'static str>,
        /// Why nothing is stamped.
        omission_reason: &'static str,
    },
    /// A real clock with a well-formed UTC anchor: every step is stamped and
    /// the records-plane join runs.
    Open {
        /// The run's UTC anchor, captured at run open.
        anchor: UtcMonotonicAnchor,
    },
}

/// Resolve the persisted clock identity into the projection's gate. The
/// recorded domain is the authority: an anchor's presence never proves a
/// real clock (a virtual clock can carry an authored-epoch anchor), and a
/// real clock may carry none.
fn timing_gate(clock: &PersistedClock) -> TimingGate {
    match clock {
        PersistedClock::Unrecorded => TimingGate::Unrecorded,
        PersistedClock::Malformed => TimingGate::Closed {
            clock_domain: None,
            omission_reason: "the trial's clock member does not decode or fails anchor validation",
        },
        PersistedClock::Recorded(clock) => match clock.domain {
            TrialClockDomain::Virtual => TimingGate::Closed {
                clock_domain: Some("virtual"),
                omission_reason: "the run clock is virtual; wall-clock-looking timestamps would be fabricated",
            },
            TrialClockDomain::Real => match &clock.utc_anchor {
                Some(anchor) => TimingGate::Open { anchor: *anchor },
                None => TimingGate::Closed {
                    clock_domain: Some("real"),
                    omission_reason: "the run clock's UTC anchor was never captured",
                },
            },
        },
    }
}

/// The root `extra.aiperf_results::export.timing` label block for a clock-recording
/// run: the clock domain, what the step stamps mean (and what inter-step
/// deltas are not), the anchor's disclosed uncertainty, the records plane
/// named as the per-call timing authority, and — for an open gate — the
/// join's outcome (`records_join`), so a step without an `aiperf_workloads::timing`
/// block reads as "not measured", never as zero. Never written for a
/// pre-persistence trial (that era's output is byte-identical to the
/// pre-gate writer).
#[expect(
    clippy::expect_used,
    clippy::unreachable,
    reason = "invariant: callers label only recorded gates, and the projection always computes an open gate's join outcome"
)]
fn timing_label(gate: &TimingGate, open_gate_join: Option<&str>) -> Value {
    match gate {
        TimingGate::Unrecorded => unreachable!("the unrecorded era writes no timing label"),
        TimingGate::Closed {
            clock_domain,
            omission_reason,
        } => {
            let mut label = Map::new();
            if let Some(domain) = clock_domain {
                label.insert(
                    "clock_domain".to_owned(),
                    Value::String((*domain).to_owned()),
                );
            }
            label.insert(
                "step_timestamps".to_owned(),
                Value::String("omitted".to_owned()),
            );
            label.insert(
                "omission_reason".to_owned(),
                Value::String((*omission_reason).to_owned()),
            );
            label.insert(
                "per_call_timing_authority".to_owned(),
                Value::String("records.jsonl".to_owned()),
            );
            Value::Object(label)
        }
        TimingGate::Open { anchor } => serde_json::json!({
            "clock_domain": "real",
            "step_timestamps": "emitted",
            "anchor_source": "trial.json clock.utc_anchor",
            "utc_anchor_uncertainty_ns": anchor.uncertainty_ns,
            "step_timestamp_meaning": "model-call turn start (model_call_planned) on the run clock; seed steps anchor the trial's started record",
            "inter_step_delta_warning": "inter-step deltas include tool execution and harness waits; they are not model latency",
            "per_call_timing_authority": "records.jsonl",
            // Invariant: the projection always computes the open gate's join
            // outcome (the counter runs beside the projection loop).
            "records_join": open_gate_join.expect("the open gate names its join outcome"),
        }),
    }
}

/// The gate-open step stamper: projects each step's anchor `at_ns` onto UTC
/// through the persisted anchor at millisecond precision. A step predating
/// the anchor's monotonic arm (the pairing belongs to another incarnation,
/// not this run), a regression across the anchored sequence, or an instant
/// that leaves the anchor's representable range, is a corrupt recording and
/// refuses the export — all are impossible on an honest log, whose anchor is
/// captured at run open before the first anchored event on the same
/// non-decreasing clock.
struct StepStamper {
    anchor: UtcMonotonicAnchor,
    last_ns: Option<i64>,
}

impl StepStamper {
    fn stamp(&mut self, at_ns: i64) -> Result<String, AtifExportError> {
        if at_ns < self.anchor.monotonic_ns {
            return Err(AtifExportError::Corrupt(
                "a step anchor precedes the run clock's UTC anchor",
            ));
        }
        if self.last_ns.is_some_and(|last| at_ns < last) {
            return Err(AtifExportError::Corrupt(
                "the trajectory's step anchors regressed",
            ));
        }
        self.last_ns = Some(at_ns);
        let utc_ns = self.anchor.utc_ns_at(at_ns).map_err(|_| {
            AtifExportError::Corrupt("a step anchor does not project onto the run's UTC anchor")
        })?;
        // i64 nanoseconds is always inside chrono's representable range.
        Ok(DateTime::from_timestamp_nanos(utc_ns).to_rfc3339_opts(SecondsFormat::Millis, true))
    }
}

/// The gate's per-step timing input: the step's stamp, the records-plane
/// per-call timing joined to this call, and whether tool durations emit.
/// Every member is empty when the gate is closed, so a closed-gate document
/// carries no timing members at all.
#[derive(Default)]
struct StepTiming {
    /// The step's RFC3339 stamp (gate open).
    timestamp: Option<String>,
    /// The per-call scalars joined from `records.jsonl` (gate open and the
    /// call's row exists), with absent measurements still absent.
    call_timing: Option<RecordCallTiming>,
    /// Whether `tool_calls[].extra.aiperf_duration_ms` emits (gate open).
    tool_durations: bool,
}

/// Why an ATIF export could not be written. Failures are typed and never
/// echo payload content; the refused/unprojectable split distinguishes a
/// valid trajectory outside the v1 projection from an integrity violation.
#[derive(Debug, thiserror::Error)]
pub enum AtifExportError {
    /// The input directory is not an eval run directory.
    #[error("not an eval run directory (plan.json is missing or invalid)")]
    NotARunDirectory,
    /// The run plan exceeds the bounded export read budget.
    #[error("{0} exceeds the 1 MiB export read budget")]
    PlanTooLarge(String),
    /// The run directory holds no trial.
    #[error("the run directory holds no trial under trials/")]
    NoTrial,
    /// v1 exports one trial; a multi-trial run is refused whole rather
    /// than silently partial.
    #[error(
        "the run directory holds {0} trials; `eval export --format atif` exports a \
         single-trial run"
    )]
    MultiTrial(usize),
    /// The trial recorded no trajectory (it failed before the agent ran).
    #[error("the trial recorded no trajectory")]
    NoTrajectory,
    /// The trajectory has no payload store (only Full trajectories export).
    #[error("the trajectory is not a Full trajectory (no digest-verified payload store)")]
    NotFullTrajectory,
    /// The trajectory's integrity checks failed (canonical form, dense
    /// sequence, the trial manifest's digest and count, blob digests, or
    /// the export's own window-identity proof). The detail names the
    /// violated invariant, never payload content.
    #[error("trajectory integrity: {0}")]
    Corrupt(&'static str),
    /// The trajectory is valid but outside the export's v1 projection.
    #[error("unexportable trajectory: {0}")]
    Unprojectable(&'static str),
    /// The output path already exists or is a symlink; exports are
    /// create-new and no-follow, so nothing was written.
    #[error("the output path {0} exists or is a symlink; export writes are create-new, no-follow")]
    OutputNotCreateNew(String),
    /// The output could not be written.
    #[error("writing the export to {0} failed: {1}")]
    OutputIo(String, std::io::ErrorKind),
    /// A run-directory read failed. The first field names the path involved:
    /// the run directory (`canonicalize`), the `trials/` seed, the walked
    /// directory whose listing failed, the directory entry whose file type
    /// could not be read, an unreadable (but present) trajectory log, or the
    /// records log. A missing trajectory log stays `NoTrajectory`.
    #[error("reading {0} failed: {1}")]
    ReadIo(String, std::io::ErrorKind),
}

/// What one export wrote.
#[derive(Debug)]
pub struct AtifExportSummary {
    /// The file the export wrote.
    pub output_path: PathBuf,
    /// The number of ATIF steps written.
    pub steps: u64,
    /// The number of model calls projected (one step each).
    pub model_calls: u64,
    /// The number of tool invocations projected.
    pub tool_calls: u64,
    /// The written byte count.
    pub bytes: u64,
    /// The reader acceptance budgets the written document exceeds (empty when
    /// it is within all of them); mirrors the document's
    /// `extra.aiperf_results::export.exceeds_import_budgets`.
    pub exceeds_import_budgets: Vec<String>,
}

/// The discovered trial: its directory and its profile id.
struct TrialLocation {
    directory: PathBuf,
    profile_id: String,
}

/// Find the one trial under `<run>/trials/<profile>/<task>/rep-N/trial-M`.
///
/// The walk refuses a symlink anywhere in the tree (no-follow cannot prove
/// the target is in scope) and any non-directory above the trial level;
/// both are fail-closed readings of the run directory's own layout.
fn discover_trial(run_dir: &Path) -> Result<TrialLocation, AtifExportError> {
    let seed = run_dir.join("trials");
    // The seed itself is not an entry of any walked parent: check it before
    // the descent (a symlinked `trials/` cannot be proven in scope).
    match fs::symlink_metadata(&seed) {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            return Err(AtifExportError::Corrupt("symlink in the trials tree"));
        }
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(AtifExportError::NoTrial);
        }
        Err(error) => {
            return Err(AtifExportError::ReadIo(
                seed.display().to_string(),
                error.kind(),
            ));
        }
    }
    let mut level = vec![seed];
    let mut visited = 0_usize;
    // The walk returns at depth 3, so it is bounded.
    let mut depth = 0;
    loop {
        let mut next = Vec::new();
        for directory in &level {
            let entries = match fs::read_dir(directory) {
                Ok(entries) => entries,
                Err(error) => {
                    return Err(AtifExportError::ReadIo(
                        directory.display().to_string(),
                        error.kind(),
                    ));
                }
            };
            for entry in entries {
                let entry = entry.map_err(|error| {
                    AtifExportError::ReadIo(directory.display().to_string(), error.kind())
                })?;
                visited += 1;
                if visited > MAX_DISCOVERY_ENTRIES {
                    return Err(AtifExportError::Corrupt(
                        "trials tree exceeds its walk budget",
                    ));
                }
                let file_type = entry.file_type().map_err(|error| {
                    AtifExportError::ReadIo(entry.path().display().to_string(), error.kind())
                })?;
                if file_type.is_symlink() {
                    return Err(AtifExportError::Corrupt("symlink in the trials tree"));
                }
                if !file_type.is_dir() {
                    return Err(AtifExportError::Corrupt(
                        "unexpected file in the trials tree",
                    ));
                }
                next.push(entry.path());
            }
        }
        next.sort();
        if depth == 3 {
            return match next.len() {
                0 => Err(AtifExportError::NoTrial),
                1 => {
                    let directory = next.remove(0);
                    let profile_id = directory
                        .components()
                        .nth_back(3)
                        .and_then(|component| component.as_os_str().to_str())
                        .ok_or(AtifExportError::Corrupt("unreadable profile segment"))?
                        .to_owned();
                    Ok(TrialLocation {
                        directory,
                        profile_id,
                    })
                }
                many => Err(AtifExportError::MultiTrial(many)),
            };
        }
        level = next;
        depth += 1;
    }
}

/// The trial manifest's trajectory binding and its persisted clock
/// identity.
struct TrialManifest {
    /// The trajectory log's recorded SHA-256.
    sha256: String,
    /// The trajectory log's recorded record count.
    records: u64,
    /// The run clock's persisted identity (the timing gate's input).
    clock: PersistedClock,
}

/// Read `trial.json`'s trajectory reference (the `{sha256, records}`
/// pair) for the cross-check against the log on disk, plus its `clock`
/// member for the run-clock gate. Both landed trial records carry the
/// trajectory reference: the single-trial form at the top level, the
/// suite's `aiperf.eval.trial/1` document nested under the agent outcome.
fn read_manifest_binding(trial_dir: &Path) -> Result<TrialManifest, AtifExportError> {
    let bytes = read_bounded(
        &trial_dir.join("trial.json"),
        MAX_PLAN_BYTES,
        AtifExportError::Corrupt("trial manifest exceeds its byte budget"),
        |_| AtifExportError::Corrupt("trial manifest unreadable"),
    )?;
    let value: Value = serde_json::from_slice(&bytes)
        .map_err(|_| AtifExportError::Corrupt("trial manifest is not JSON"))?;
    let clock = persisted_clock(&value);
    // A present-but-null reference (either shape) is a trial whose agent
    // produced no trajectory: NoTrajectory, not corruption. A record with
    // neither key is not a trial manifest at all.
    let trajectory = match value.get("trajectory") {
        Some(Value::Null) => return Err(AtifExportError::NoTrajectory),
        Some(trajectory) => trajectory,
        None => match value.get("agent") {
            Some(Value::Null) => return Err(AtifExportError::NoTrajectory),
            Some(agent) => match agent.get("trajectory") {
                Some(Value::Null) => return Err(AtifExportError::NoTrajectory),
                Some(trajectory) => trajectory,
                None => {
                    return Err(AtifExportError::Corrupt(
                        "trial manifest has no trajectory key",
                    ));
                }
            },
            None => {
                return Err(AtifExportError::Corrupt(
                    "the record is not a trial manifest",
                ));
            }
        },
    };
    let sha256 =
        trajectory
            .get("sha256")
            .and_then(Value::as_str)
            .ok_or(AtifExportError::Corrupt(
                "trial manifest has no trajectory digest",
            ))?;
    let records =
        trajectory
            .get("records")
            .and_then(Value::as_u64)
            .ok_or(AtifExportError::Corrupt(
                "trial manifest has no trajectory record count",
            ))?;
    Ok(TrialManifest {
        sha256: sha256.to_owned(),
        records,
        clock,
    })
}

/// Read the run plan's projection inputs for the trial's profile: the
/// model name and the authored `agent` block (preset id and sampling). Both
/// landed plan shapes are read: the single-trial form keeps
/// `endpoint_profiles`/`agent` at the top level, while a suite's
/// `kind: "scheduled"` plan nests them under `config`.
fn read_plan(run_dir: &Path, profile_id: &str) -> Result<(Option<String>, Value), AtifExportError> {
    let path = run_dir.join("plan.json");
    let bytes = read_bounded(
        &path,
        MAX_PLAN_BYTES,
        AtifExportError::PlanTooLarge(path.display().to_string()),
        |kind| {
            if kind == std::io::ErrorKind::NotFound {
                AtifExportError::NotARunDirectory
            } else {
                AtifExportError::ReadIo(path.display().to_string(), kind)
            }
        },
    )?;
    let plan: Value =
        serde_json::from_slice(&bytes).map_err(|_| AtifExportError::NotARunDirectory)?;
    // Both schemas the plan writers emit are readable here: `aiperf.eval/1`
    // and the `aiperf.eval/2` task-runtime disclosure plan (`write_task_plan`
    // writes the latter for a task run). The projection below reads only
    // `endpoint_profiles`/`agent`, which both shapes carry identically, so
    // refusing `/2` would reject a run directory this product itself wrote
    // and report it as "plan.json is missing or invalid". Every other eval
    // reader (`reporting::reader`, `run_plan::classification`,
    // `run_plan::terminal`) already accepts both tags.
    let schema = plan.get("schema").and_then(Value::as_str);
    if schema != Some(crate::capture::run_config::EVAL_SCHEMA_ID)
        && schema != Some(crate::capture::run_config::EVAL_SCHEMA_V2_ID)
    {
        return Err(AtifExportError::NotARunDirectory);
    }
    let effective = if plan.get("kind").and_then(Value::as_str) == Some("scheduled") {
        plan.get("config").cloned().unwrap_or(Value::Null)
    } else {
        plan.clone()
    };
    let model = effective
        .get("endpoint_profiles")
        .and_then(|profiles| profiles.get(profile_id))
        .and_then(|profile| profile.get("model"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    let agent = effective.get("agent").cloned().unwrap_or(Value::Null);
    Ok((model, agent))
}

/// Read and strictly decode the trajectory log, verifying the dense
/// trial-wide sequence, and return the records plus the log's SHA-256.
fn read_records(trial_dir: &Path) -> Result<(Vec<TrajectoryRecord>, String), AtifExportError> {
    let log = trial_dir.join("trajectory.jsonl");
    let bytes = match read_bounded(
        &log,
        MAX_TRAJECTORY_LOG_BYTES,
        AtifExportError::Unprojectable(
            "the trajectory log exceeds the export's 256 MiB read budget",
        ),
        |kind| AtifExportError::ReadIo(log.display().to_string(), kind),
    ) {
        Ok(bytes) => bytes,
        Err(AtifExportError::ReadIo(_, std::io::ErrorKind::NotFound)) => {
            return Err(AtifExportError::NoTrajectory);
        }
        Err(error) => return Err(error),
    };
    let digest = format!("{:x}", Sha256::digest(&bytes));
    let mut records = Vec::new();
    for line in bytes.split(|byte| *byte == b'\n') {
        if line.is_empty() {
            continue;
        }
        if line.len() > MAX_RECORD_LINE_BYTES {
            return Err(AtifExportError::Corrupt(
                "trajectory record exceeds its byte cap",
            ));
        }
        let record: TrajectoryRecord = serde_json::from_slice(line)
            .map_err(|_| AtifExportError::Corrupt("trajectory record is not canonical JSON"))?;
        if record.persistence.is_some() {
            return Err(AtifExportError::Unprojectable(
                "env-sourced redacted persistence cannot prove the original conversation wire projection",
            ));
        }
        if record.seq != records.len() as u64 {
            return Err(AtifExportError::Corrupt("trajectory sequence is not dense"));
        }
        records.push(record);
    }
    if records.is_empty() {
        return Err(AtifExportError::Corrupt("trajectory log is empty"));
    }
    Ok((records, digest))
}

/// A tool completion as recorded, in trajectory order.
struct ToolCompletion {
    output: bytes::Bytes,
    raw_output_bytes: u64,
    duration_ns: u64,
    termination: ToolTermination,
}

/// A planned model call's projection inputs: the messages it appended to the
/// request history and its write-ahead anchor on the run clock (the step
/// timestamp's turn start when the clock gate is open).
struct PlannedCall {
    appended: Vec<ChatMessage>,
    at_ns: i64,
}

/// The per-call settlement the projection distinguishes. A format-error or
/// provider-failed call's completion never entered the request history (the
/// rejected or absent completion is not appended), so the call projects as
/// no agent step; a format error's feedback observation DID enter the
/// history (the runner appends it before re-calling the model), and the next
/// planned call's recorded growth reconstructs it as a user step. A
/// completed call under the shell presets' no-op wait turn (an empty,
/// tool-call-less completion) projects the same way: the runner appended the
/// wait observation instead of the empty assembly. A provider-rejected
/// context overflow settles as `Compaction`: the session recovered by
/// summarization and continued (as Harbor does), so no
/// completion step exists and the replacement boundary is applied before
/// the next call. An unsettled final call was in flight when the log ended,
/// or settled as a stop that records no settlement event (context overflow
/// with summarization disabled, cancellation).
enum Settlement {
    /// The event, and the record's anchor (a wait turn's user-step stamp
    /// under an open clock gate).
    Completed(Box<ModelCallCompletedEvent>, i64),
    Failed,
    /// The error kind (the feedback step's `aiperf_format_feedback` label)
    /// and the record's anchor (the feedback step's stamp under an open
    /// clock gate).
    FormatError(FormatErrorKind, i64),
    /// The provider rejected the call for context length; the
    /// `context_compaction` record settled it and carries the replacement.
    Compaction,
}

/// Resolve a blob payload through the digest-verified store.
fn resolve_blob(blobs: &FileBlobResolver, reference: &BlobRef) -> Result<Vec<u8>, AtifExportError> {
    blobs
        .resolve(reference)
        .map(|bytes| bytes.to_vec())
        .map_err(|error| match error.kind {
            BlobResolveErrorKind::Elided => {
                AtifExportError::Unprojectable("redacted trajectories hold elided payloads")
            }
            _ => AtifExportError::Corrupt("blob resolution failed"),
        })
}

/// Resolve a blob payload as UTF-8 text.
fn resolve_text(blobs: &FileBlobResolver, reference: &BlobRef) -> Result<String, AtifExportError> {
    String::from_utf8(resolve_blob(blobs, reference)?)
        .map_err(|_| AtifExportError::Corrupt("blob payload is not UTF-8"))
}

/// Decode a history-message blob as the canonical chat message.
fn resolve_message(
    blobs: &FileBlobResolver,
    reference: &BlobRef,
) -> Result<ChatMessage, AtifExportError> {
    let bytes = resolve_blob(blobs, reference)?;
    serde_json::from_slice(&bytes)
        .map_err(|_| AtifExportError::Corrupt("history message blob is not a chat message"))
}

/// The request-wire projection of one history message, normalized the way
/// the importer's rebuild and the writer's steps both express it: absent
/// content is the empty string (ATIF cannot distinguish the two), and
/// tool-call arguments compare as parsed JSON (the RFC types `arguments` as
/// an object; key order and whitespace inside it are not RFC-defined), with
/// a non-representable payload in its labelled empty-object substitution on
/// both sides of the proof.
#[derive(Debug, Clone, PartialEq)]
struct WireProjection {
    role: ChatRole,
    content: String,
    tool_calls: Vec<(String, String, Value)>,
    tool_call_id: Option<String>,
}

/// Project one recorded history message.
fn project_message(message: &ChatMessage) -> WireProjection {
    let mut tool_calls = Vec::with_capacity(message.tool_calls.len());
    for call in &message.tool_calls {
        // The same normalization the writer applies: a payload the RFC
        // cannot represent (arguments is an object there) compares in its
        // substituted empty-object form on both sides of the proof, and the
        // written step carries the label.
        let arguments: Value = match serde_json::from_str(&call.function.arguments) {
            Ok(value @ Value::Object(_)) => value,
            _ => Value::Object(Map::new()),
        };
        tool_calls.push((
            call.id.as_str().to_owned(),
            call.function.name.clone(),
            arguments,
        ));
    }
    WireProjection {
        role: message.role,
        content: message.content.clone().unwrap_or_default(),
        tool_calls,
        tool_call_id: message
            .tool_call_id
            .as_ref()
            .map(|id| id.as_str().to_owned()),
    }
}

/// Whether every retained message appears in `window`, in order.
///
/// A compaction record carries the retained COUNT and the complete replacement
/// history, but not the selected indices. Oracle recovery retains a prefix; a
/// host-supplied policy may retain an interior selection. An ordered-subset
/// check is therefore the strongest statement the record supports, and it
/// accepts both shapes. A prefix check would reject a legitimate interior
/// selection as corrupt.
fn retained_are_an_ordered_subset(window: &[WireProjection], retained: &[ChatMessage]) -> bool {
    let mut window = window.iter();
    retained.iter().all(|message| {
        let projected = project_message(message);
        window.any(|recorded| *recorded == projected)
    })
}

/// The importer-side reconstruction of one written step's history messages:
/// the step's own dialogue message, then its correlated tool results in
/// order — exactly the importer's projection rules.
fn project_step(step: &Step) -> Vec<WireProjection> {
    let role = match step.source {
        StepSource::System => ChatRole::System,
        StepSource::User => ChatRole::User,
        StepSource::Agent => ChatRole::Assistant,
    };
    let tool_calls = step
        .tool_calls
        .as_ref()
        .map(|calls| {
            calls
                .iter()
                .map(|call| {
                    (
                        call.tool_call_id.clone(),
                        call.function_name.clone(),
                        Value::Object(call.arguments.clone()),
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    let mut out = vec![WireProjection {
        role,
        content: step.message.clone(),
        tool_calls,
        tool_call_id: None,
    }];
    if let Some(observation) = &step.observation {
        for result in &observation.results {
            let (Some(id), Some(content)) = (&result.source_call_id, &result.content) else {
                continue;
            };
            out.push(WireProjection {
                role: ChatRole::Tool,
                content: content.clone(),
                tool_calls: Vec::new(),
                tool_call_id: Some(id.clone()),
            });
        }
    }
    out
}

/// The byte length of one reconstructed history message serialized exactly
/// as the importer serializes it for its replay-budget accounting
/// (`import/atif.rs`'s `json!` shapes through `serde_json::to_vec`), so the
/// export's budget pre-check matches the reader's arithmetic byte for byte.
fn importer_wire_bytes(message: &WireProjection) -> Result<usize, AtifExportError> {
    let wire = match message.role {
        ChatRole::System => serde_json::json!({"role": "system", "content": message.content}),
        ChatRole::User => serde_json::json!({"role": "user", "content": message.content}),
        ChatRole::Assistant => {
            let mut wire = serde_json::json!({"role": "assistant", "content": message.content});
            if !message.tool_calls.is_empty() {
                let mut projected = Vec::with_capacity(message.tool_calls.len());
                for (id, name, arguments) in &message.tool_calls {
                    let arguments = serde_json::to_string(arguments).map_err(|_| {
                        AtifExportError::Corrupt("tool arguments did not reserialize")
                    })?;
                    projected.push(serde_json::json!({
                        "id": id, "type": "function",
                        "function": {"name": name, "arguments": arguments}
                    }));
                }
                wire["tool_calls"] = Value::Array(projected);
            }
            wire
        }
        ChatRole::Tool => serde_json::json!({
            "role": "tool",
            "tool_call_id": message.tool_call_id,
            "content": message.content
        }),
        _ => {
            return Err(AtifExportError::Corrupt(
                "a projected message has an unexpected role",
            ));
        }
    };
    let mut counter = ByteCounter::default();
    serde_json::to_writer(&mut counter, &wire)
        .map_err(|_| AtifExportError::Corrupt("a projected message did not serialize"))?;
    Ok(counter.0)
}

/// Counts the bytes a serializer writes without retaining them. It is the
/// `serde_json::to_writer` sink for a length that is needed but the encoded
/// message is not.
#[derive(Default)]
struct ByteCounter(usize);

impl std::io::Write for ByteCounter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0 += buf.len();
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// The stable termination label carried in a result's `extra` when the call
/// did not exit successfully (`Exited{0}` is the one success form; the shell
/// presets' confirmation-answered submit is labelled, never reported as that
/// success form).
fn termination_label(termination: ToolTermination) -> Option<String> {
    match termination {
        ToolTermination::Exited { code: 0 } => None,
        ToolTermination::Exited { code } => Some(format!("exited:{code}")),
        ToolTermination::TimedOut { .. } => Some("timed_out".to_owned()),
        ToolTermination::Running { .. } => Some("running".to_owned()),
        ToolTermination::ConfirmationAnswered => Some("confirmation_answered".to_owned()),
        ToolTermination::Denied { reason } => {
            let reason = match reason {
                DenyReason::AfterSubmit => "after_submit",
                DenyReason::CommandActive => "command_active",
                DenyReason::ChildDepth => "child_depth",
                DenyReason::ChildTotal => "child_total",
                DenyReason::ChildLive => "child_live",
                DenyReason::ChildBudget => "child_budget",
            };
            Some(format!("denied:{reason}"))
        }
        ToolTermination::Interrupted => Some("interrupted".to_owned()),
        ToolTermination::SandboxLost => Some("sandbox_lost".to_owned()),
    }
}

/// The stable terminal-kind label for `extra.aiperf_results::export.terminal`; the
/// stop's detail stays in the trial record (a labelled loss).
fn terminal_label(stop: &aiperf_core::model::agent::stop::AgentStopReason) -> String {
    use aiperf_core::model::agent::stop::AgentStopReason::*;
    let kind = match stop {
        Submitted => "submitted",
        Limit { .. } => "limit",
        ContextOverflow => "context_overflow",
        FormatErrors { .. } => "format_errors",
        ProviderFailed { .. } => "provider_failed",
        SandboxLost => "sandbox_lost",
        Cancelled { .. } => "cancelled",
        HarnessFault { .. } => "harness_fault",
    };
    format!("stopped:{kind}")
}

/// Assign the sequential step id and append one step.
fn push_step(steps: &mut Vec<Step>, mut step: Step) {
    step.step_id = steps.len() as u64 + 1;
    steps.push(step);
}

/// Whether a settled call is the shell presets' legal no-op wait turn
/// (the agent runner's `is_empty_wait_turn`, gated on the same
/// preset's turn protocol): an empty, tool-call-less assistant completion.
/// The runner appends the wait observation — a user message — to the request
/// history instead of the empty assembly, so the call projects as no agent
/// step and the next planned call's recorded growth reconstructs the
/// observation as a labelled user step.
fn is_recorded_wait_turn(
    preset: aiperf_core::model::agent::spec::AgentPresetId,
    event: &ModelCallCompletedEvent,
    blobs: &FileBlobResolver,
) -> Result<bool, AtifExportError> {
    if !event.tool_calls.is_empty()
        || !aiperf_workloads::agent::presets::shell_turn_protocol(preset)
    {
        return Ok(false);
    }
    let message = resolve_message(blobs, &event.message.reference())?;
    Ok(message.role == ChatRole::Assistant
        && message.tool_calls.is_empty()
        && message
            .content
            .as_deref()
            .is_none_or(|content| content.trim().is_empty()))
}

/// The window-identity proof: the importer-side reconstruction must equal
/// the trajectory's recorded request window message for message. A
/// divergence means the writer is not the exact inverse of the reader; the
/// export fails before anything is written.
fn prove_window(
    native_window: &[WireProjection],
    reconstructed: &[WireProjection],
) -> Result<(), AtifExportError> {
    if native_window != reconstructed {
        return Err(AtifExportError::Corrupt(
            "the ATIF projection diverges from the recorded request window",
        ));
    }
    Ok(())
}

/// Build one agent step from a completed model call and its tool
/// completions (in trajectory order), enforcing the importer's bounds so a
/// written document is always importable. `timing` carries the run-clock
/// gate's per-step inputs: all empty when the gate is closed, so a
/// closed-gate step carries no timing members.
fn completed_step(
    blobs: &FileBlobResolver,
    renderer: &ObservationRenderer,
    event: &ModelCallCompletedEvent,
    completions: &[(String, ToolCompletion)],
    declared: &mut HashSet<String>,
    timing: StepTiming,
) -> Result<Step, AtifExportError> {
    let message = resolve_message(blobs, &event.message.reference())?;
    if message.role != ChatRole::Assistant {
        return Err(AtifExportError::Corrupt(
            "a completed call's message is not an assistant message",
        ));
    }
    let message_ids: HashSet<&str> = message
        .tool_calls
        .iter()
        .map(|call| call.id.as_str())
        .collect();
    let header_ids: HashSet<&str> = event
        .tool_calls
        .iter()
        .map(|header| header.call_id.as_str())
        .collect();
    // Sets then counts: a duplicate id collapses in the set, so the count
    // check is what refuses a duplicated header or wire call.
    if message_ids != header_ids || event.tool_calls.len() != message.tool_calls.len() {
        return Err(AtifExportError::Corrupt(
            "a completed call's message and header tool calls disagree",
        ));
    }
    // The step's tool calls follow the message's order (the order the model
    // emitted them). The header set was proven equal above; each wire call's
    // header must agree on name and on the argument bytes (the producer
    // builds the header's args blob from the wire arguments verbatim, so the
    // two are one payload in the honest log; a divergence is a corrupt
    // recording).
    let mut calls = Vec::with_capacity(event.tool_calls.len());
    for wire in &message.tool_calls {
        let id = wire.id.as_str();
        let Some(header) = event
            .tool_calls
            .iter()
            .find(|header| header.call_id.as_str() == id)
        else {
            return Err(AtifExportError::Corrupt(
                "a completed call's message and header tool calls disagree",
            ));
        };
        if header.name != wire.function.name {
            return Err(AtifExportError::Corrupt(
                "a tool call's header name disagrees with its message",
            ));
        }
        if header.name.is_empty() || header.name.len() > MAX_FUNCTION_NAME_BYTES {
            return Err(AtifExportError::Unprojectable(
                "tool function name outside 1..=64 bytes",
            ));
        }
        if !declared.insert(id.to_owned()) {
            return Err(AtifExportError::Unprojectable(
                "duplicate provider tool_call_id in the trajectory",
            ));
        }
        let raw = resolve_text(blobs, &header.args.reference())?;
        if raw != wire.function.arguments {
            return Err(AtifExportError::Corrupt(
                "a tool call's header arguments disagree with its message",
            ));
        }
        // A non-object argument payload is not RFC-representable (the RFC
        // types `arguments` as an object): it is substituted with `{}` and
        // labelled on the call, never silently rewritten to something
        // meaningful. A payload too deeply nested to parse is labelled for
        // what it is, distinctly from malformed JSON.
        let (arguments, label) = match serde_json::from_str::<Value>(&raw) {
            Ok(Value::Object(arguments)) => (arguments, None),
            Ok(_) => (Map::new(), Some("not_an_object")),
            Err(error) if error.to_string().starts_with("recursion limit exceeded") => {
                (Map::new(), Some("exceeds_json_depth"))
            }
            Err(_) => (Map::new(), Some("invalid_json")),
        };
        let mut extra_map = Map::new();
        if let Some(label) = label {
            extra_map.insert(
                "aiperf_arguments".to_owned(),
                Value::String(label.to_owned()),
            );
        }
        // The tool's measured wall duration, gated with the rest of the
        // document's timing; a call with no recorded completion (still in
        // flight when the log ended) carries no duration, never a zero.
        if timing.tool_durations
            && let Some((_, completion)) = completions.iter().find(|(cid, _)| cid == id)
        {
            extra_map.insert(
                "aiperf_duration_ms".to_owned(),
                serde_json::json!(completion.duration_ns as f64 / 1e6),
            );
        }
        let extra = (!extra_map.is_empty()).then_some(extra_map);
        calls.push(ToolCall {
            tool_call_id: id.to_owned(),
            function_name: wire.function.name.clone(),
            arguments,
            extra,
        });
    }
    let mut results = Vec::new();
    for (id, completion) in completions {
        if !message_ids.contains(id.as_str()) {
            continue;
        }
        // The observation content is what the model read: the preset's
        // rendered observation, recomputed from the recorded outcome through
        // the same renderer the runner used (the rendered form of a final
        // turn's observations is recorded nowhere, so recomputation is the
        // only honest source). The window-identity proof verifies the result
        // against the recorded history.
        let outcome = aiperf_core::model::agent::tool::ToolOutcome {
            call_id: aiperf_core::model::exchange::wire::ToolCallId::new(id.clone())
                .map_err(|_| AtifExportError::Corrupt("recorded tool call id is invalid"))?,
            termination: completion.termination,
            output: completion.output.clone(),
            raw_output_bytes: completion.raw_output_bytes,
            duration_ns: completion.duration_ns,
        };
        let rendered = renderer.render(&outcome);
        let extra = termination_label(completion.termination).map(|label| {
            let mut map = Map::new();
            map.insert("aiperf_termination".to_owned(), Value::String(label));
            map
        });
        results.push(ObservationResult {
            source_call_id: Some(id.clone()),
            content: rendered.content,
            extra,
        });
    }
    // The records-plane per-call scalars, joined by the call's record_uuid:
    // present members only (absent measurements stay absent, never
    // zero-filled), and no member at all when the gate is closed or the
    // call's row carries none of them.
    let metrics_extra = timing
        .call_timing
        .filter(|timing| !timing.is_empty())
        .map(|timing| {
            let mut block = Map::new();
            block.insert(
                "source".to_owned(),
                Value::String("records.jsonl".to_owned()),
            );
            block.insert("clock".to_owned(), Value::String("real".to_owned()));
            for (tag, scalar) in [
                ("time_to_first_token", timing.time_to_first_token),
                ("inter_token_latency", timing.inter_token_latency),
                ("request_latency", timing.request_latency),
            ] {
                if let Some(scalar) = scalar {
                    block.insert(
                        tag.to_owned(),
                        serde_json::json!({ "value": scalar.value, "unit": scalar.unit }),
                    );
                }
            }
            Map::from_iter([("aiperf_timing".to_owned(), Value::Object(block))])
        });
    Ok(Step {
        step_id: 0,
        source: StepSource::Agent,
        message: message.content.clone().unwrap_or_default(),
        llm_call_count: Some(1),
        model_name: None,
        tool_calls: if calls.is_empty() { None } else { Some(calls) },
        observation: if results.is_empty() {
            None
        } else {
            Some(Observation { results })
        },
        metrics: Some(Metrics {
            prompt_tokens: Some(u64::from(event.usage.prompt_tokens)),
            completion_tokens: Some(u64::from(event.usage.completion_tokens)),
            cached_tokens: Some(u64::from(event.usage.cached_prompt_tokens)),
            extra: metrics_extra,
        }),
        reasoning_content: message.reasoning.clone(),
        timestamp: timing.timestamp,
        extra: None,
    })
}

/// Export the one trial of an eval run directory as ATIF v1.8.
///
/// `output` absent writes `<run>/exports/atif.json`; every write is
/// create-new, no-follow, owner-only and fsync'd, and nothing is written
/// anywhere else. The projection and its window-identity proof complete
/// before the output file is created, so a refused export writes nothing.
pub fn export_atif(
    run_dir: &Path,
    output: Option<&Path>,
) -> Result<AtifExportSummary, AtifExportError> {
    // The trajectory store's descriptor-bound no-follow reads are Unix-only
    // (as is every producer of a Full trajectory), so there is no valid input
    // elsewhere; refuse rather than mislabel the storage failure. A runtime
    // `cfg!` test (not a cfg-gated block) keeps the rest of the function
    // reachable to the compiler on non-Unix targets, so -D warnings builds
    // stay clean there.
    if cfg!(not(unix)) {
        return Err(AtifExportError::Unprojectable(
            "eval export --format atif requires a Unix platform",
        ));
    }
    let export_started = std::time::Instant::now();
    tracing::info!(
        format = "atif",
        run_dir = %run_dir.display(),
        "eval export: starting"
    );
    let run_dir = &run_dir
        .canonicalize()
        .map_err(|error| AtifExportError::ReadIo(run_dir.display().to_string(), error.kind()))?;
    if !run_dir.join("plan.json").is_file() {
        return Err(AtifExportError::NotARunDirectory);
    }
    let trial = discover_trial(run_dir)?;
    let manifest = read_manifest_binding(&trial.directory)?;
    let (records, digest) = read_records(&trial.directory)?;
    if digest != manifest.sha256 || records.len() as u64 != manifest.records {
        return Err(AtifExportError::Corrupt(
            "trajectory log disagrees with the trial manifest",
        ));
    }
    tracing::debug!(
        format = "atif",
        trial_dir = %trial.directory.display(),
        records = records.len(),
        "eval export: trajectory records read"
    );
    // The run-clock gate: a real clock with a well-formed anchor
    // stamps every step and joins the records plane; anything else stamps
    // none, and a trial predating clock persistence exports byte-identical
    // to the pre-gate writer.
    let gate = timing_gate(&manifest.clock);
    let mut stamper = match &gate {
        TimingGate::Open { anchor } => Some(StepStamper {
            anchor: *anchor,
            last_ns: None,
        }),
        _ => None,
    };
    let call_timing = match &gate {
        TimingGate::Open { .. } => match read_records_call_timing(&trial.directory) {
            Ok(RecordsCallTiming::Absent) => None,
            Ok(RecordsCallTiming::Present(rows)) => Some(rows),
            Err(RecordsTimingError::Io(path, kind)) => {
                return Err(AtifExportError::ReadIo(path.display().to_string(), kind));
            }
            Err(RecordsTimingError::OverBudget) => {
                return Err(AtifExportError::Unprojectable(
                    "the records log exceeds the export's 64 MiB read budget",
                ));
            }
            Err(RecordsTimingError::MalformedRow) => {
                return Err(AtifExportError::Corrupt(
                    "a records row is not the writer's shape, or duplicates another row's request id",
                ));
            }
        },
        _ => None,
    };
    let blobs = FileBlobResolver::open(&trial.directory).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            AtifExportError::NotFullTrajectory
        } else {
            AtifExportError::Corrupt("trajectory payload store failed validation")
        }
    })?;
    let (model_name, agent_plan) = read_plan(run_dir, &trial.profile_id)?;
    // The preset's observation policy re-renders each recorded tool outcome
    // into what the model read (the rendered text is what the request history
    // carries, and it is what the ATIF observation must hold for the
    // round-trip). An unknown or absent preset in the plan refuses the export.
    // The preset id also gates the no-op wait turn's recognition below (the
    // runner scopes the allowance to the shell presets' turn protocol).
    let preset_id;
    let renderer = {
        let name = agent_plan.get("preset").and_then(Value::as_str).ok_or(
            AtifExportError::Unprojectable("the run plan names no agent preset"),
        )?;
        let preset: crate::capture::run_config::AgentPreset =
            serde_json::from_value(Value::String(name.to_owned())).map_err(|_| {
                AtifExportError::Unprojectable("the run plan's agent preset is unknown")
            })?;
        preset_id = preset.id();
        ObservationRenderer(aiperf_workloads::agent::presets::observation_spec(
            preset_id,
        ))
    };

    // Partition the root session's events from delegated child sessions'
    // (a child's records interleave into the trial's one sequence but
    // never enter the parent's request windows). The root session's start
    // anchor and each plan's anchor ride alongside for the clock gate.
    let mut started: Option<(String, i64)> = None;
    let mut planned: BTreeMap<u32, PlannedCall> = BTreeMap::new();
    let mut settlements: BTreeMap<u32, Settlement> = BTreeMap::new();
    let mut completions: Vec<(String, ToolCompletion)> = Vec::new();
    let mut completion_ids: HashSet<String> = HashSet::new();
    let mut tools_blob: Option<Vec<Value>> = None;
    // The first tools blob's raw bytes, for the between-calls immutability
    // check (tracked even when the catalog is empty and nothing is exported).
    let mut tools_catalog: Option<Vec<u8>> = None;
    // The runner records a tools blob on every plan; a plan without one in a
    // log that has one is a corrupt recording.
    let mut saw_tools_none = false;
    let mut terminal: Option<String> = None;
    let mut child_sessions: u64 = 0;
    let mut records_seen = 0_usize;
    let mut context_compactions = 0_u64;
    // Compaction boundaries keyed by the call index they precede: the event,
    // its resolved appended messages, and the record's anchor (the marker
    // step's stamp under an open clock gate).
    let mut boundaries: BTreeMap<u32, (ContextCompactionEvent, Vec<ChatMessage>, i64)> =
        BTreeMap::new();
    for record in &records {
        records_seen += 1;
        // Record projection is fast: batch the progress line for very large
        // trajectories instead of logging every record.
        if records_seen.is_multiple_of(1000) {
            tracing::debug!(
                format = "atif",
                records_read = records_seen,
                records_total = records.len(),
                "eval export: projecting records"
            );
        }
        if !record.path.is_root() {
            // Each delegated child session writes its own `Started` on its
            // own path; counting those counts every omitted session once.
            if matches!(record.event, TrajectoryEvent::Started(_)) {
                child_sessions += 1;
            }
            continue;
        }
        if terminal.is_some() {
            // The replay reader's per-session rule, mirrored: nothing follows
            // the terminal stop.
            return Err(AtifExportError::Corrupt(
                "records follow the session's terminal stop",
            ));
        }
        match &record.event {
            TrajectoryEvent::Started(event) => {
                if started
                    .replace((event.session_id.clone(), record.at_ns))
                    .is_some()
                {
                    return Err(AtifExportError::Corrupt("duplicate session start"));
                }
            }
            TrajectoryEvent::ModelCallPlanned(event) => {
                let call = event.call.get();
                let mut appended = Vec::with_capacity(event.appended.len());
                for blob in &event.appended {
                    appended.push(resolve_message(&blobs, &blob.reference())?);
                }
                if planned
                    .insert(
                        call,
                        PlannedCall {
                            appended,
                            at_ns: record.at_ns,
                        },
                    )
                    .is_some()
                {
                    return Err(AtifExportError::Corrupt("duplicate model call plan"));
                }
                if event.tools.is_none() {
                    saw_tools_none = true;
                }
                if let Some(tools) = &event.tools {
                    let bytes = resolve_blob(&blobs, &tools.reference())?;
                    match &tools_catalog {
                        // The preset's tool registry is fixed for the run; a
                        // catalog that changes between calls means the log
                        // recorded two runs' worth of tools.
                        Some(first) if *first != bytes => {
                            return Err(AtifExportError::Corrupt(
                                "the tool catalog changed between model calls",
                            ));
                        }
                        Some(_) => {}
                        None => {
                            let definitions: Vec<Value> =
                                serde_json::from_slice(&bytes).map_err(|_| {
                                    AtifExportError::Corrupt(
                                        "tool catalog blob is not a JSON array",
                                    )
                                })?;
                            if definitions.iter().any(|tool| !tool.is_object()) {
                                return Err(AtifExportError::Corrupt(
                                    "tool catalog entry is not an object",
                                ));
                            }
                            if !definitions.is_empty() {
                                tools_blob = Some(definitions);
                            }
                            tools_catalog = Some(bytes);
                        }
                    }
                }
            }
            TrajectoryEvent::ModelCallCompleted(event) => {
                if settlements
                    .insert(
                        event.call.get(),
                        Settlement::Completed(Box::new(event.clone()), record.at_ns),
                    )
                    .is_some()
                {
                    return Err(AtifExportError::Corrupt("duplicate model call settlement"));
                }
            }
            TrajectoryEvent::ModelCallFailed(event) => {
                if settlements
                    .insert(event.call.get(), Settlement::Failed)
                    .is_some()
                {
                    return Err(AtifExportError::Corrupt("duplicate model call settlement"));
                }
            }
            TrajectoryEvent::FormatError(event) => {
                if settlements
                    .insert(
                        event.call.get(),
                        Settlement::FormatError(event.kind, record.at_ns),
                    )
                    .is_some()
                {
                    return Err(AtifExportError::Corrupt("duplicate model call settlement"));
                }
            }
            TrajectoryEvent::ContextCompaction(event) => {
                context_compactions += 1;
                let mut history = Vec::with_capacity(event.history.len());
                for blob in &event.history {
                    history.push(resolve_message(&blobs, &blob.reference())?);
                }
                if let Some(call) = event.call
                    && settlements
                        .insert(call.get(), Settlement::Compaction)
                        .is_some()
                {
                    return Err(AtifExportError::Corrupt("duplicate model call settlement"));
                }
                // The replacement applies before the next planned call: a
                // reactive compaction follows the overflowed call's plan;
                // a projected/proactive one precedes the plan of the call
                // index that would have been next.
                let next = event
                    .call
                    .map_or(planned.len() as u32, |call| call.get() + 1);
                if boundaries
                    .insert(next, (event.clone(), history, record.at_ns))
                    .is_some()
                {
                    return Err(AtifExportError::Corrupt(
                        "duplicate context compaction before one call",
                    ));
                }
            }
            TrajectoryEvent::ToolCallCompleted(event) => {
                if !completion_ids.insert(event.call_id.as_str().to_owned()) {
                    return Err(AtifExportError::Corrupt("duplicate tool completion"));
                }
                completions.push((
                    event.call_id.as_str().to_owned(),
                    ToolCompletion {
                        output: bytes::Bytes::from(resolve_blob(
                            &blobs,
                            &event.output.reference(),
                        )?),
                        raw_output_bytes: event.raw_output_bytes,
                        duration_ns: event.duration_ns,
                        termination: event.termination,
                    },
                ));
            }
            TrajectoryEvent::Stopped(event) => {
                if terminal.replace(terminal_label(&event.stop)).is_some() {
                    return Err(AtifExportError::Corrupt("duplicate session stop"));
                }
            }
            // The source trajectory retains the refusal diagnostics; ATIF has
            // no request settlement or history transition to project for it.
            TrajectoryEvent::BudgetRefused(_)
            | TrajectoryEvent::ModelCallFirstToken(_)
            | TrajectoryEvent::ToolCallPlanned(_)
            | TrajectoryEvent::ChildStarted(_)
            | TrajectoryEvent::ChildStopped(_)
            | TrajectoryEvent::Waited(_) => {}
        }
    }
    // The root session's start anchor stamps the seed steps when the clock
    // gate is open.
    let Some((started_session, started_at_ns)) = started else {
        return Err(AtifExportError::Corrupt("the root session never started"));
    };
    if saw_tools_none && tools_catalog.is_some() {
        return Err(AtifExportError::Corrupt(
            "a planned model call carries no tool catalog where another records one",
        ));
    }
    if settlements.keys().any(|call| !planned.contains_key(call)) {
        return Err(AtifExportError::Corrupt("a settled call was never planned"));
    }
    let declared_all: HashSet<String> = {
        let mut ids = HashSet::new();
        for settlement in settlements.values() {
            if let Settlement::Completed(event, _) = settlement {
                ids.extend(
                    event
                        .tool_calls
                        .iter()
                        .map(|header| header.call_id.as_str().to_owned()),
                );
            }
        }
        ids
    };
    if completions.iter().any(|(id, _)| !declared_all.contains(id)) {
        return Err(AtifExportError::Corrupt(
            "a tool completion answers no declared call",
        ));
    }
    // The trajectory-wide duplicate check starts empty; `declared_all` is the
    // leftover-completion check, not the seen set.
    let mut seen_ids: HashSet<String> = HashSet::new();

    // The tool catalog's per-call cost in the importer's replay budget is
    // the forwarded (compact) serialization of the recorded definitions.
    let tools_wire_len = match &tools_blob {
        Some(definitions) => serde_json::to_vec(definitions)
            .map_err(|_| AtifExportError::Corrupt("tool catalog did not reserialize"))?
            .len(),
        None => 0,
    };

    // Project: seed steps, then one agent step per completed call (plus one
    // user step per format-error feedback observation), proving window
    // identity against the recorded per-call windows as we go.
    let Some((&first_call, _)) = planned.first_key_value() else {
        return Err(AtifExportError::Corrupt("no model call was planned"));
    };
    if first_call != 0 {
        return Err(AtifExportError::Corrupt(
            "the first model call is not call 0",
        ));
    }
    let mut steps: Vec<Step> = Vec::new();
    let mut native_window: Vec<WireProjection> = Vec::new();
    let mut reconstructed: Vec<WireProjection> = Vec::new();
    let mut model_calls = 0_u64;
    let mut tool_calls = 0_u64;
    // The open gate's join disclosure: how many projected calls joined a
    // records row carrying at least one measured scalar.
    let mut joined_calls = 0_u64;
    let mut format_error_calls = 0_u64;
    let mut wait_turn_calls = 0_u64;
    let mut failed_calls = 0_u64;
    let mut no_settlement_record_calls = 0_u64;
    let mut prompt_tokens = 0_u64;
    let mut cached_tokens = 0_u64;
    let mut completion_tokens = 0_u64;
    // The importer's cumulative replay budget, tracked exactly: each agent
    // call step is charged its request window's serialized bytes plus the
    // forwarded tool definitions. `window_bytes` mirrors `reconstructed`
    // per message so a compaction boundary can recompute the cumulative
    // total after the truncation (a compaction shrinks the history later
    // calls are charged for).
    let mut history_bytes = 0_usize;
    let mut window_bytes: Vec<usize> = Vec::new();
    let mut replay_bytes = 0_usize;
    // A format-error settlement owed to the next call's reconstruction: the
    // runner appends the rejection's feedback observation (and nothing else)
    // to the request history before re-calling the model, so the next planned
    // call's recorded growth IS that observation, reconstructing as a user
    // step. A trailing format error (no later plan) records no growth and
    // projects no step; the `format_error_calls` label still counts it. The
    // shell presets' no-op wait turn owes the same reconstruction: the runner
    // appends the wait observation (and nothing else) after the empty
    // completion, and a trailing wait turn is counted by `wait_turn_calls`.
    let mut pending_feedback: Option<(FormatErrorKind, i64)> = None;
    let mut pending_wait: Option<i64> = None;
    // `planned` is non-empty past the first-key check above.
    let last_planned = planned.keys().next_back().copied().unwrap_or(first_call);
    for (call, planned_call) in &planned {
        if let Some((event, history, boundary_at_ns)) = boundaries.remove(call) {
            // A context-compaction boundary before this call (Harbor
            // records the system marker step and the handoff user step). The
            // feedback/wait observation owed by the
            // previous settlement was compacted away before it reached the
            // model — the compaction record is its truthful fate, so no
            // feedback/wait step is owed for it.
            pending_feedback = None;
            pending_wait = None;
            let retained = event.retained as usize;
            if retained > history.len() {
                return Err(AtifExportError::Corrupt(
                    "a context compaction's retained prefix exceeds its recorded history",
                ));
            }
            // A provider-overflow boundary has the complete pre-window in the
            // overflowed call's plan. Every retained message must match that
            // window byte for byte, in order. It need not be a PREFIX: a
            // host-supplied policy may keep an interior selection, so an
            // ordered-subsequence check is the strongest statement the event
            // supports (it carries no selected indices).
            //
            // Proactive and projected boundaries have no overflowing call and
            // no complete recorded pre-window. They can retain a seed before
            // call 0, or the latest completion and tool observations before the
            // next plan has recorded them. The replacement's length and message
            // structure are still validated below, but absence from the last
            // planned window is not evidence of corruption at these boundaries.
            if event.call.is_some()
                && !retained_are_an_ordered_subset(&native_window, &history[..retained])
            {
                return Err(AtifExportError::Corrupt(
                    "a context compaction's retained messages are not an ordered subset of the recorded window",
                ));
            }
            // Clear and rebuild both windows from the complete replacement
            // history — retaining and re-appending would duplicate messages and
            // overcharge replay-byte accounting on a second compaction.
            native_window.clear();
            reconstructed.clear();
            window_bytes.clear();
            history_bytes = 0;
            // The oracle's system marker step, with the RFC boundary marker
            // the ATIF importer honors.
            push_step(
                &mut steps,
                Step {
                    step_id: 0,
                    source: StepSource::System,
                    message: "Performed context summarization and handoff to continue task."
                        .to_owned(),
                    llm_call_count: None,
                    model_name: None,
                    tool_calls: None,
                    observation: None,
                    metrics: None,
                    reasoning_content: None,
                    timestamp: match &mut stamper {
                        Some(stamper) => Some(stamper.stamp(boundary_at_ns)?),
                        None => None,
                    },
                    extra: Some(Map::from_iter([
                        (
                            "context_management".to_owned(),
                            serde_json::json!({"type": "compaction", "boundary": "replace"}),
                        ),
                        (
                            "aiperf_context_compaction".to_owned(),
                            serde_json::json!({
                                "trigger": event.trigger,
                                "tier": event.tier,
                                "retained": event.retained,
                                "dropped": event.dropped,
                            }),
                        ),
                    ])),
                },
            );
            // The whole post-compaction history is the model-visible
            // post-boundary context, and the ATIF importer's replace rule
            // discards every pre-boundary step — so the retained prefix is
            // REEMITTED as steps after the marker (a re-imported document
            // reconstructs exactly the recorded window). An assistant message
            // with tool calls groups with its answering tool-result messages
            // into one agent step carrying the observation; every such step
            // is a deterministic dispatch (`llm_call_count: 0`, no session
            // model call — the content is context, not new model work),
            // exactly as the importer's zero-call rule requires. A retained
            // tool message without its declaring assistant is a corrupt
            // record.
            let mut index = 0;
            while index < history.len() {
                let projection = project_message(&history[index]);
                let message_bytes = importer_wire_bytes(&projection)?;
                history_bytes =
                    history_bytes
                        .checked_add(message_bytes)
                        .ok_or(AtifExportError::Corrupt(
                            "replay budget accounting overflow",
                        ))?;
                window_bytes.push(message_bytes);
                reconstructed.push(projection.clone());
                native_window.push(projection.clone());
                let timestamp = match &mut stamper {
                    Some(stamper) => Some(stamper.stamp(boundary_at_ns)?),
                    None => None,
                };
                match projection.role {
                    ChatRole::System | ChatRole::Developer => push_step(
                        &mut steps,
                        Step {
                            step_id: 0,
                            source: StepSource::System,
                            message: projection.content.clone(),
                            llm_call_count: None,
                            model_name: None,
                            tool_calls: None,
                            observation: None,
                            metrics: None,
                            reasoning_content: None,
                            timestamp,
                            extra: None,
                        },
                    ),
                    ChatRole::User => push_step(
                        &mut steps,
                        Step {
                            step_id: 0,
                            source: StepSource::User,
                            message: projection.content.clone(),
                            llm_call_count: None,
                            model_name: None,
                            tool_calls: None,
                            observation: None,
                            metrics: None,
                            reasoning_content: None,
                            timestamp,
                            extra: None,
                        },
                    ),
                    ChatRole::Assistant => {
                        let declared: Vec<String> = projection
                            .tool_calls
                            .iter()
                            .map(|(id, _, _)| id.clone())
                            .collect();
                        let tool_calls: Vec<ToolCall> = projection
                            .tool_calls
                            .iter()
                            .map(|(id, name, arguments)| ToolCall {
                                tool_call_id: id.clone(),
                                function_name: name.clone(),
                                arguments: arguments.as_object().cloned().unwrap_or_default(),
                                extra: None,
                            })
                            .collect();
                        // The answering tool results follow the assistant
                        // message in the recorded history.
                        let mut results = Vec::new();
                        while index + 1 < history.len() && history[index + 1].role == ChatRole::Tool
                        {
                            let tool_projection = project_message(&history[index + 1]);
                            let Some(id) = tool_projection.tool_call_id.clone() else {
                                return Err(AtifExportError::Corrupt(
                                    "a context compaction's tool message carries no call id",
                                ));
                            };
                            if !declared.contains(&id) {
                                return Err(AtifExportError::Corrupt(
                                    "a context compaction's tool message has no declaring assistant call",
                                ));
                            }
                            let tool_bytes = importer_wire_bytes(&tool_projection)?;
                            history_bytes = history_bytes.checked_add(tool_bytes).ok_or(
                                AtifExportError::Corrupt("replay budget accounting overflow"),
                            )?;
                            window_bytes.push(tool_bytes);
                            reconstructed.push(tool_projection.clone());
                            native_window.push(tool_projection.clone());
                            results.push(ObservationResult {
                                source_call_id: Some(id),
                                content: Some(tool_projection.content),
                                extra: None,
                            });
                            index += 1;
                        }
                        push_step(
                            &mut steps,
                            Step {
                                step_id: 0,
                                source: StepSource::Agent,
                                message: projection.content.clone(),
                                llm_call_count: Some(0),
                                model_name: None,
                                tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
                                observation: (!results.is_empty())
                                    .then_some(Observation { results }),
                                metrics: None,
                                reasoning_content: None,
                                timestamp,
                                extra: None,
                            },
                        );
                    }
                    ChatRole::Tool => {
                        return Err(AtifExportError::Corrupt(
                            "a context compaction's tool message has no declaring assistant",
                        ));
                    }
                }
                index += 1;
            }
        }
        let feedback = pending_feedback.take();
        let wait = pending_wait.take();
        for message in &planned_call.appended {
            let projection = project_message(message);
            if *call == 0 {
                // Seed history: only system/user messages are projectable
                // context steps; anything else has no ATIF home.
                let source = match projection.role {
                    ChatRole::System => StepSource::System,
                    ChatRole::User => StepSource::User,
                    _ => {
                        return Err(AtifExportError::Unprojectable(
                            "seed history holds a non-system, non-user message",
                        ));
                    }
                };
                push_step(
                    &mut steps,
                    Step {
                        step_id: 0,
                        source,
                        message: projection.content.clone(),
                        llm_call_count: None,
                        model_name: None,
                        tool_calls: None,
                        observation: None,
                        metrics: None,
                        reasoning_content: None,
                        timestamp: match &mut stamper {
                            Some(stamper) => Some(stamper.stamp(started_at_ns)?),
                            None => None,
                        },
                        extra: None,
                    },
                );
                let message_bytes = importer_wire_bytes(&projection)?;
                history_bytes =
                    history_bytes
                        .checked_add(message_bytes)
                        .ok_or(AtifExportError::Corrupt(
                            "replay budget accounting overflow",
                        ))?;
                window_bytes.push(message_bytes);
                reconstructed.push(projection.clone());
            } else if let Some((kind, at_ns)) = feedback {
                // The previous call's format-error feedback: the one
                // observation the runner appended after the rejection (the
                // rejected assistant assembly never entered the history and
                // never exports). It reconstructs as the user step the model
                // read, labelled with the error kind so the recovery turn is
                // distinguishable from an authored user turn.
                if projection.role != ChatRole::User {
                    return Err(AtifExportError::Corrupt(
                        "a format error's history growth is not the feedback observation",
                    ));
                }
                let kind_label = match kind {
                    FormatErrorKind::Length => "length",
                    FormatErrorKind::NoToolCall => "no_tool_call",
                    FormatErrorKind::TooManyToolCalls => "too_many_tool_calls",
                    FormatErrorKind::DuplicateToolCallId => "duplicate_tool_call_id",
                };
                push_step(
                    &mut steps,
                    Step {
                        step_id: 0,
                        source: StepSource::User,
                        message: projection.content.clone(),
                        llm_call_count: None,
                        model_name: None,
                        tool_calls: None,
                        observation: None,
                        metrics: None,
                        reasoning_content: None,
                        timestamp: match &mut stamper {
                            Some(stamper) => Some(stamper.stamp(at_ns)?),
                            None => None,
                        },
                        extra: Some(Map::from_iter([(
                            "aiperf_format_feedback".to_owned(),
                            Value::String(kind_label.to_owned()),
                        )])),
                    },
                );
                let message_bytes = importer_wire_bytes(&projection)?;
                history_bytes =
                    history_bytes
                        .checked_add(message_bytes)
                        .ok_or(AtifExportError::Corrupt(
                            "replay budget accounting overflow",
                        ))?;
                window_bytes.push(message_bytes);
                reconstructed.push(projection.clone());
            } else if let Some(at_ns) = wait {
                // The previous call's no-op wait turn: the one observation
                // the runner appended after the empty completion (the empty
                // assistant assembly never entered the history and never
                // exports). It reconstructs as the user step the model read,
                // labelled so the wait turn is distinguishable from an
                // authored user turn.
                if projection.role != ChatRole::User {
                    return Err(AtifExportError::Corrupt(
                        "a wait turn's history growth is not the wait observation",
                    ));
                }
                push_step(
                    &mut steps,
                    Step {
                        step_id: 0,
                        source: StepSource::User,
                        message: projection.content.clone(),
                        llm_call_count: None,
                        model_name: None,
                        tool_calls: None,
                        observation: None,
                        metrics: None,
                        reasoning_content: None,
                        timestamp: match &mut stamper {
                            Some(stamper) => Some(stamper.stamp(at_ns)?),
                            None => None,
                        },
                        extra: Some(Map::from_iter([(
                            "aiperf_wait".to_owned(),
                            Value::String("empty_completion".to_owned()),
                        )])),
                    },
                );
                let message_bytes = importer_wire_bytes(&projection)?;
                history_bytes =
                    history_bytes
                        .checked_add(message_bytes)
                        .ok_or(AtifExportError::Corrupt(
                            "replay budget accounting overflow",
                        ))?;
                window_bytes.push(message_bytes);
                reconstructed.push(projection.clone());
            }
            native_window.push(projection);
        }
        match settlements.get(call) {
            None if *call == last_planned => {
                // A planned call with no settlement record: in flight when
                // the log ended, or a stop that records none. Its recorded
                // request window is still proven against the exported steps
                // (the prefix must be consistent; the call's answer is what
                // no record holds).
                prove_window(&native_window, &reconstructed)?;
                no_settlement_record_calls += 1;
            }
            None => {
                return Err(AtifExportError::Corrupt(
                    "a non-final model call never settled",
                ));
            }
            Some(Settlement::Failed) => {
                failed_calls += 1;
                prove_window(&native_window, &reconstructed)?;
            }
            Some(Settlement::Compaction) => {
                // The provider rejected this call for context length: its
                // recorded request window is still proved, but there is no
                // completion to project — the recovery's marker and exchange
                // steps were written when the boundary applied above.
                prove_window(&native_window, &reconstructed)?;
            }
            Some(Settlement::FormatError(kind, at_ns)) => {
                format_error_calls += 1;
                prove_window(&native_window, &reconstructed)?;
                // The runner appended the rejection's feedback observation
                // to the history before re-calling the model; the next
                // planned call's recorded growth reconstructs it above.
                pending_feedback = Some((*kind, *at_ns));
            }
            Some(Settlement::Completed(event, at_ns)) => {
                prove_window(&native_window, &reconstructed)?;
                if reconstructed.is_empty() {
                    // The importer refuses a model call with an empty request
                    // window; never write a document it cannot accept.
                    return Err(AtifExportError::Unprojectable(
                        "a model call has an empty request history",
                    ));
                }
                // The shell presets' no-op wait turn: the empty assembly
                // never entered the history — the runner appended the wait
                // observation instead — so the call projects as no agent
                // step and the next planned call's recorded growth
                // reconstructs the observation above as a labelled user
                // step, exactly the format-feedback shape. The call's usage
                // is omitted from the totals with the step; the
                // `wait_turn_calls` label discloses the omission.
                if is_recorded_wait_turn(preset_id, event, &blobs)? {
                    wait_turn_calls += 1;
                    pending_wait = Some(*at_ns);
                    continue;
                }
                // The step anchors the call's write-ahead plan (turn start).
                let timing = match &mut stamper {
                    Some(stamper) => {
                        let joined = call_timing
                            .as_ref()
                            .and_then(|rows| rows.get(&event.record_uuid.to_string()));
                        if joined.is_some_and(|row| !row.is_empty()) {
                            joined_calls += 1;
                        }
                        StepTiming {
                            timestamp: Some(stamper.stamp(planned_call.at_ns)?),
                            call_timing: joined.cloned(),
                            tool_durations: true,
                        }
                    }
                    None => StepTiming::default(),
                };
                let step = completed_step(
                    &blobs,
                    &renderer,
                    event,
                    &completions,
                    &mut seen_ids,
                    timing,
                )?;
                prompt_tokens = prompt_tokens.saturating_add(u64::from(event.usage.prompt_tokens));
                cached_tokens =
                    cached_tokens.saturating_add(u64::from(event.usage.cached_prompt_tokens));
                completion_tokens =
                    completion_tokens.saturating_add(u64::from(event.usage.completion_tokens));
                model_calls += 1;
                tool_calls += step.tool_calls.as_ref().map_or(0, Vec::len) as u64;
                replay_bytes = replay_bytes
                    .checked_add(history_bytes)
                    .and_then(|total| total.checked_add(tools_wire_len))
                    .ok_or(AtifExportError::Corrupt(
                        "replay budget accounting overflow",
                    ))?;
                for message in project_step(&step) {
                    let message_bytes = importer_wire_bytes(&message)?;
                    history_bytes = history_bytes.checked_add(message_bytes).ok_or(
                        AtifExportError::Corrupt("replay budget accounting overflow"),
                    )?;
                    window_bytes.push(message_bytes);
                    reconstructed.push(message);
                }
                push_step(&mut steps, step);
            }
        }
    }
    if model_calls == 0 {
        return Err(AtifExportError::Unprojectable(
            "the trajectory completed no model call",
        ));
    }

    // The reader's aggregate acceptance budgets are pre-write LABELS, not
    // refusals: they bound the size of honest work, not its integrity, so an
    // over-budget document is written and marked with every budget it
    // exceeds (`exceeds_import_budgets`; an importer still refuses it).
    // Integrity failures — window-identity divergence, malformed records, a
    // tool catalog mutating between calls — still refuse.
    let mut exceeds: Vec<&str> = Vec::new();
    if steps.len() > MAX_ATIF_STEPS {
        exceeds.push("steps");
    }
    if model_name
        .as_ref()
        .is_some_and(|name| name.len() > MAX_MODEL_NAME_BYTES)
    {
        exceeds.push("model_name");
    }
    if replay_bytes > MAX_ATIF_REPLAY_BYTES {
        exceeds.push("replay_bytes");
    }

    let mut omitted = Map::new();
    omitted.insert(
        "format_error_calls".to_owned(),
        json_u64(format_error_calls),
    );
    omitted.insert(
        "context_compactions".to_owned(),
        json_u64(context_compactions),
    );
    omitted.insert("wait_turn_calls".to_owned(), json_u64(wait_turn_calls));
    omitted.insert("failed_calls".to_owned(), json_u64(failed_calls));
    omitted.insert(
        "no_settlement_record_calls".to_owned(),
        json_u64(no_settlement_record_calls),
    );
    omitted.insert("child_sessions".to_owned(), json_u64(child_sessions));
    let mut export_label = Map::new();
    export_label.insert(
        "projection".to_owned(),
        Value::String(atif::LOSSY_PROJECTION_LABEL.to_owned()),
    );
    export_label.insert(
        "format".to_owned(),
        Value::String(atif::EXPORT_FORMAT_ID.to_owned()),
    );
    export_label.insert(
        "source_schema".to_owned(),
        Value::String(atif::SOURCE_SCHEMA_ID.to_owned()),
    );
    export_label.insert("source_sha256".to_owned(), Value::String(digest.clone()));
    export_label.insert(
        "terminal".to_owned(),
        Value::String(terminal.unwrap_or_else(|| "missing".to_owned())),
    );
    export_label.insert("omitted".to_owned(), Value::Object(omitted));
    match &gate {
        // A run directory written before clock persistence reproduces the
        // pre-gate output exactly: the frozen inventory, and no other timing
        // member.
        TimingGate::Unrecorded => {
            export_label.insert(
                "omitted_timing".to_owned(),
                atif::omitted_timing_pre_clock_gate(),
            );
        }
        TimingGate::Closed { .. } | TimingGate::Open { .. } => {
            export_label.insert("omitted_timing".to_owned(), atif::omitted_timing());
            export_label.insert("emitted_timing".to_owned(), atif::emitted_timing());
            // The open gate names its records-plane join outcome, so a step
            // without an `aiperf_timing` block reads as "not measured",
            // never as zero.
            let open_gate_join = match (&gate, &call_timing) {
                (TimingGate::Open { .. }, None) => {
                    Some("absent: no records.jsonl — per-call timing unavailable".to_owned())
                }
                (TimingGate::Open { .. }, Some(_)) if joined_calls == model_calls => {
                    Some("complete: every model call carries its records-plane timing".to_owned())
                }
                (TimingGate::Open { .. }, Some(_)) => Some(format!(
                    "partial: {joined_calls} of {model_calls} model calls carry records-plane \
                     timing; a step without the block was not measured, never zero-filled"
                )),
                (TimingGate::Closed { .. } | TimingGate::Unrecorded, _) => None,
            };
            export_label.insert(
                "timing".to_owned(),
                timing_label(&gate, open_gate_join.as_deref()),
            );
        }
    }
    export_label.insert(
        "exceeds_import_budgets".to_owned(),
        Value::Array(
            exceeds
                .iter()
                .map(|budget| Value::String((*budget).to_owned()))
                .collect(),
        ),
    );
    let mut root_extra = Map::new();
    root_extra.insert("aiperf_export".to_owned(), Value::Object(export_label));

    let mut agent_extra = Map::new();
    if let Some(preset) = agent_plan.get("preset").and_then(Value::as_str) {
        agent_extra.insert("aiperf_preset".to_owned(), Value::String(preset.to_owned()));
    }
    if let Some(sampling) = agent_plan.get("sampling") {
        agent_extra.insert("aiperf_sampling".to_owned(), sampling.clone());
    }

    let step_count = steps.len();
    let mut document = Trajectory {
        schema_version: atif::ATIF_SCHEMA_VERSION,
        session_id: Some(started_session),
        trajectory_id: Some(format!("aiperf-{}", &digest[..16])),
        agent: Agent {
            name: "aiperf".to_owned(),
            version: env!("CARGO_PKG_VERSION").to_owned(),
            model_name,
            tool_definitions: tools_blob,
            extra: if agent_extra.is_empty() {
                None
            } else {
                Some(agent_extra)
            },
        },
        steps,
        notes: Some(atif::NOTES_LABEL.to_owned()),
        final_metrics: Some(FinalMetrics {
            total_prompt_tokens: Some(prompt_tokens),
            total_completion_tokens: Some(completion_tokens),
            total_cached_tokens: Some(cached_tokens),
            total_steps: Some(step_count as u64),
        }),
        extra: Some(root_extra),
    };
    let mut bytes = document
        .to_json_bytes()
        .map_err(|_| AtifExportError::Corrupt("the ATIF document did not serialize"))?;
    // The serialized-form budgets (document bytes, nesting depth) are
    // measurable only on the bytes, and extending the label grows the
    // document — a depth-only label could itself push the document over the
    // byte budget. Re-measure until the written label matches the written
    // bytes: the label set is monotone and holds five entries at most, so
    // this converges in two updates.
    let mut label = exceeds;
    for _ in 0..4 {
        let mut wanted = label.clone();
        if bytes.len() as u64 > ATIF_MAX_BYTES && !wanted.contains(&"document_bytes") {
            wanted.push("document_bytes");
        }
        if document_exceeds_depth(&bytes)? && !wanted.contains(&"depth") {
            wanted.push("depth");
        }
        if wanted == label {
            break;
        }
        label = wanted;
        match document
            .extra
            .as_mut()
            .and_then(|extra| extra.get_mut("aiperf_export"))
        {
            // The document is built above with `extra.aiperf_export` an
            // object; anything else is a writer bug.
            Some(Value::Object(export)) => {
                export.insert(
                    "exceeds_import_budgets".to_owned(),
                    Value::Array(
                        label
                            .iter()
                            .map(|budget| Value::String((*budget).to_owned()))
                            .collect(),
                    ),
                );
            }
            _ => return Err(AtifExportError::Corrupt("the export label lost its shape")),
        }
        bytes = document
            .to_json_bytes()
            .map_err(|_| AtifExportError::Corrupt("the ATIF document did not serialize"))?;
    }
    if (bytes.len() as u64 > ATIF_MAX_BYTES) != label.contains(&"document_bytes")
        || document_exceeds_depth(&bytes)? != label.contains(&"depth")
    {
        return Err(AtifExportError::Corrupt(
            "the export budget label did not converge",
        ));
    }
    let summary = AtifExportSummary {
        steps: document.steps.len() as u64,
        model_calls,
        tool_calls,
        bytes: bytes.len() as u64,
        exceeds_import_budgets: label.iter().map(|budget| (*budget).to_owned()).collect(),
        output_path: write_output(run_dir, output, &bytes)?,
    };
    tracing::info!(
        format = "atif",
        output = %summary.output_path.display(),
        steps = summary.steps,
        model_calls = summary.model_calls,
        tool_calls = summary.tool_calls,
        bytes = summary.bytes,
        elapsed_ms = export_started.elapsed().as_millis(),
        "eval export: export written"
    );
    Ok(summary)
}

// One finite u64 as a JSON number.
fn json_u64(value: u64) -> Value {
    Value::Number(value.into())
}

/// Whether the serialized document's nesting exceeds the reader's depth
/// budget. A document too deeply nested to re-parse at all counts as over.
///
/// The probe streams the bytes and measures the deepest value depth without
/// building the `serde_json::Value` tree the verdict does not need. Its
/// accounting is the reader's (`aiperf_workloads::graph::recorded_agent`'s
/// `refuse_beyond_depth`): the root value is depth 1, and a container's
/// children are one deeper, so a scalar counts at the depth of the container
/// holding it plus one.
fn document_exceeds_depth(bytes: &[u8]) -> Result<bool, AtifExportError> {
    let mut deserializer = serde_json::Deserializer::from_slice(bytes);
    let depth = match DepthProbe.deserialize(&mut deserializer) {
        Ok(depth) => depth,
        Err(error) if error.to_string().starts_with("recursion limit exceeded") => {
            return Ok(true);
        }
        Err(_) => {
            return Err(AtifExportError::Corrupt(
                "the ATIF document did not reparse",
            ));
        }
    };
    Ok(depth > MAX_ATIF_DEPTH)
}

/// Measures one JSON document's deepest value depth (root = 1) as a
/// [`serde::de::DeserializeSeed`], so the walk never materializes a value.
struct DepthProbe;

impl<'de> serde::de::DeserializeSeed<'de> for DepthProbe {
    type Value = usize;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(DepthVisitor)
    }
}

/// The [`DepthProbe`] visitor: a scalar is depth 1, a container is one deeper
/// than its deepest child (an empty container is depth 1).
struct DepthVisitor;

impl<'de> serde::de::Visitor<'de> for DepthVisitor {
    type Value = usize;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("any JSON value")
    }

    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
        Ok(1)
    }

    fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
        Ok(1)
    }

    fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
        Ok(1)
    }

    fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
        Ok(1)
    }

    fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
        Ok(1)
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(1)
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(1)
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: serde::de::SeqAccess<'de>,
    {
        let mut deepest = 0usize;
        while let Some(depth) = seq.next_element_seed(DepthProbe)? {
            deepest = deepest.max(depth);
        }
        Ok(1 + deepest)
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: serde::de::MapAccess<'de>,
    {
        let mut deepest = 0usize;
        while map.next_key_seed(IgnoreKey)?.is_some() {
            deepest = deepest.max(map.next_value_seed(DepthProbe)?);
        }
        Ok(1 + deepest)
    }
}

/// Ignores one object key: a key is not a value and carries no depth.
struct IgnoreKey;

impl<'de> serde::de::DeserializeSeed<'de> for IgnoreKey {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer
            .deserialize_ignored_any(serde::de::IgnoredAny)
            .map(|_| ())
    }
}

/// Write the document create-new and no-follow, then fsync. The default
/// target is `<run>/exports/atif.json`; the `exports/` directory is created
/// when absent and refused when it is a symlink.
fn write_output(
    run_dir: &Path,
    output: Option<&Path>,
    bytes: &[u8],
) -> Result<PathBuf, AtifExportError> {
    let path = match output {
        Some(path) => path.to_owned(),
        None => ensure_exports_dir(run_dir)?.0.join("atif.json"),
    };
    write_file_create_new(&path, bytes)?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    //! Structural coverage for the export's discipline; the projection
    //! itself is proven by the CLI e2e (`test_eval_export_atif.rs`) over a
    //! real eval run.

    use super::*;

    /// The depth verdict the pre-streaming implementation produced: parse the
    /// bytes into a `Value` and walk it. Kept as the oracle the streaming
    /// probe must agree with, so the export's `exceeds_import_budgets` label
    /// cannot drift.
    fn reference_exceeds_depth(bytes: &[u8]) -> Result<bool, AtifExportError> {
        let parsed: Value = match serde_json::from_slice(bytes) {
            Ok(parsed) => parsed,
            Err(error) if error.to_string().starts_with("recursion limit exceeded") => {
                return Ok(true);
            }
            Err(_) => {
                return Err(AtifExportError::Corrupt(
                    "the ATIF document did not reparse",
                ));
            }
        };
        let mut pending = vec![(&parsed, 1_usize)];
        while let Some((item, depth)) = pending.pop() {
            if depth > MAX_ATIF_DEPTH {
                return Ok(true);
            }
            match item {
                Value::Array(items) => pending.extend(items.iter().map(|item| (item, depth + 1))),
                Value::Object(items) => {
                    pending.extend(items.values().map(|item| (item, depth + 1)));
                }
                _ => {}
            }
        }
        Ok(false)
    }

    #[test]
    fn the_streaming_depth_probe_agrees_with_the_value_walk_at_every_depth() {
        // A chain of nested arrays around a scalar, at every depth from a
        // bare scalar to well past the budget, plus the sibling shapes that
        // make a container's own depth differ from its children's.
        for depth in 0..(MAX_ATIF_DEPTH + 6) {
            let mut document = serde_json::json!(1);
            for _ in 0..depth {
                document = Value::Array(vec![document]);
            }
            let bytes = serde_json::to_vec(&document).expect("a probe document serializes");
            assert_eq!(
                document_exceeds_depth(&bytes).expect("the probe reads its own bytes"),
                reference_exceeds_depth(&bytes).expect("the oracle reads the same bytes"),
                "nested arrays at depth {depth}"
            );
        }
        for document in [
            serde_json::json!({}),
            serde_json::json!([]),
            serde_json::json!({"a": 1}),
            serde_json::json!({"a": {"b": [1, {"c": null}]}}),
            serde_json::json!([[[[[]]]]]),
            serde_json::json!({"a": [true, false, "s", 1.5]}),
            serde_json::json!(null),
            serde_json::json!("scalar"),
        ] {
            let bytes = serde_json::to_vec(&document).expect("a probe document serializes");
            assert_eq!(
                document_exceeds_depth(&bytes).expect("the probe reads its own bytes"),
                reference_exceeds_depth(&bytes).expect("the oracle reads the same bytes"),
                "document {document}"
            );
        }
        // A document past serde_json's own recursion limit is over, not an
        // error, exactly as the value walk reported it.
        let deep = format!("{}1{}", "[".repeat(200), "]".repeat(200));
        assert!(reference_exceeds_depth(deep.as_bytes()).expect("the oracle reads it"));
        assert!(document_exceeds_depth(deep.as_bytes()).expect("the probe reads it"));
    }

    /// `read_plan` must read every plan schema the writers emit. A
    /// single-trial `aiperf.eval/2` task plan (the runtime-disclosure shape
    /// `write_task_plan` writes for a bound task) is a run directory this
    /// product created, so refusing it would make `eval export --format atif`
    /// impossible for it and misreport the plan as missing or invalid.
    #[test]
    fn read_plan_accepts_every_written_plan_schema() {
        let root = tempfile::tempdir().expect("tempdir");
        for schema in [
            crate::capture::run_config::EVAL_SCHEMA_ID,
            crate::capture::run_config::EVAL_SCHEMA_V2_ID,
        ] {
            let run = root.path().join(schema.replace('/', "_"));
            fs::create_dir_all(&run).expect("create run dir");
            fs::write(
                run.join("plan.json"),
                serde_json::to_vec(&serde_json::json!({
                    "schema": schema,
                    "endpoint_profiles": {"echo": {"model": "echo-model"}},
                    "agent": {"preset": "echo"},
                }))
                .expect("the plan serializes"),
            )
            .expect("write plan.json");
            let (model, agent) =
                read_plan(&run, "echo").expect("a written plan schema must be readable");
            assert_eq!(model.as_deref(), Some("echo-model"), "schema {schema}");
            assert_eq!(
                agent["preset"],
                serde_json::json!("echo"),
                "schema {schema}"
            );
        }
    }

    /// A minimal run-directory shape: `plan.json` plus one trial leaf.
    fn run_dir_with_trial(root: &Path) -> PathBuf {
        let run = root.join("run");
        let trial = run
            .join("trials")
            .join("echo")
            .join("instruction")
            .join("rep-0")
            .join("trial-0");
        fs::create_dir_all(&trial).expect("create trial tree");
        fs::write(run.join("plan.json"), b"{}").expect("write plan.json");
        run
    }

    #[test]
    fn selective_persistence_cannot_claim_original_wire_projection() {
        let root = tempfile::tempdir().expect("tempdir");
        std::fs::write(root.path().join("trajectory.jsonl"),
            b"{\"seq\":0,\"path\":[],\"at_ns\":0,\"persistence\":\"env_sourced_redacted\",\"event\":{\"waited\":{\"kind\":\"queue\",\"ns\":1}}}\n")
            .expect("log");
        let error = read_records(root.path()).expect_err("original projection must refuse");
        assert!(matches!(error, AtifExportError::Unprojectable(_)));
    }

    #[test]
    fn default_output_is_create_new_no_follow_under_exports() {
        let root = tempfile::tempdir().expect("temporary directory");
        let run = run_dir_with_trial(root.path());
        let path = write_output(&run, None, b"one").expect("first write");
        assert_eq!(path, run.join("exports").join("atif.json"));
        assert_eq!(fs::read(&path).expect("read back"), b"one");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = fs::metadata(&path).expect("metadata").permissions();
            assert_eq!(mode.mode() & 0o777, 0o600, "owner-only artifact");
        }
        // A second write to the same path fails without writing.
        let error = write_output(&run, None, b"two").expect_err("the second write refuses");
        assert!(
            matches!(error, AtifExportError::OutputNotCreateNew(_)),
            "{error:?}"
        );
        assert_eq!(fs::read(&path).expect("read back"), b"one");
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_output_and_exports_dir_refuse_without_writing() {
        use std::os::unix::fs::symlink;
        let root = tempfile::tempdir().expect("temporary directory");
        let run = run_dir_with_trial(root.path());

        // A symlinked explicit target.
        let real = root.path().join("real.json");
        fs::write(&real, b"untouched").expect("write real file");
        let link = root.path().join("link.json");
        symlink(&real, &link).expect("symlink");
        let error =
            write_output(&run, Some(&link), b"payload").expect_err("the symlinked target refuses");
        assert!(
            matches!(error, AtifExportError::OutputNotCreateNew(_)),
            "{error:?}"
        );
        assert_eq!(fs::read(&real).expect("the target"), b"untouched");

        // A symlinked `exports/` directory.
        let elsewhere = root.path().join("elsewhere");
        fs::create_dir(&elsewhere).expect("create elsewhere");
        symlink(&elsewhere, run.join("exports")).expect("symlink exports");
        let error = write_output(&run, None, b"payload").expect_err("a symlinked exports refuses");
        assert!(
            matches!(error, AtifExportError::OutputNotCreateNew(_)),
            "{error:?}"
        );
        assert!(
            fs::read_dir(&elsewhere)
                .expect("read elsewhere")
                .next()
                .is_none(),
            "nothing was written through the symlink"
        );
    }

    #[cfg(unix)]
    #[test]
    fn discovery_refuses_symlinks_and_files_and_counts_trials() {
        use std::os::unix::fs::symlink;
        let root = tempfile::tempdir().expect("temporary directory");

        // No trials directory at all.
        let empty = root.path().join("empty");
        fs::create_dir(&empty).expect("create empty");
        assert!(matches!(
            discover_trial(&empty),
            Err(AtifExportError::NoTrial)
        ));

        // A file inside the trials tree.
        let stray = root.path().join("stray");
        fs::create_dir_all(stray.join("trials")).expect("create trials");
        fs::write(stray.join("trials").join("note"), b"x").expect("write stray file");
        assert!(matches!(
            discover_trial(&stray),
            Err(AtifExportError::Corrupt(_))
        ));

        // A symlink inside the trials tree.
        let linked = root.path().join("linked");
        let target = root.path().join("target");
        fs::create_dir_all(&target).expect("create target");
        fs::create_dir_all(linked.join("trials")).expect("create trials");
        symlink(&target, linked.join("trials").join("profile")).expect("symlink profile");
        assert!(matches!(
            discover_trial(&linked),
            Err(AtifExportError::Corrupt(_))
        ));

        // Two trials refuse whole with the count.
        let multi = root.path().join("multi");
        for profile in ["a", "b"] {
            fs::create_dir_all(
                multi
                    .join("trials")
                    .join(profile)
                    .join("task")
                    .join("rep-0")
                    .join("trial-0"),
            )
            .expect("create trial");
        }
        assert!(matches!(
            discover_trial(&multi),
            Err(AtifExportError::MultiTrial(2))
        ));
    }

    #[test]
    fn termination_labels_are_stable() {
        assert_eq!(termination_label(ToolTermination::Exited { code: 0 }), None);
        assert_eq!(
            termination_label(ToolTermination::Exited { code: 2 }),
            Some("exited:2".to_owned())
        );
        assert_eq!(
            termination_label(ToolTermination::TimedOut { after_ns: 5 }),
            Some("timed_out".to_owned())
        );
        assert_eq!(
            termination_label(ToolTermination::Running { after_ns: 5 }),
            Some("running".to_owned())
        );
        assert_eq!(
            termination_label(ToolTermination::Denied {
                reason: DenyReason::AfterSubmit
            }),
            Some("denied:after_submit".to_owned())
        );
        assert_eq!(
            termination_label(ToolTermination::ConfirmationAnswered),
            Some("confirmation_answered".to_owned())
        );
        assert_eq!(
            termination_label(ToolTermination::Interrupted),
            Some("interrupted".to_owned())
        );
        assert_eq!(
            termination_label(ToolTermination::SandboxLost),
            Some("sandbox_lost".to_owned())
        );
    }

    #[test]
    fn step_reconstruction_matches_the_importers_projection() {
        let mut arguments = Map::new();
        arguments.insert("key".to_owned(), Value::String("answer".to_owned()));
        let step = Step {
            step_id: 1,
            source: StepSource::Agent,
            message: "working".to_owned(),
            llm_call_count: Some(1),
            model_name: None,
            tool_calls: Some(vec![ToolCall {
                tool_call_id: "call_1".to_owned(),
                function_name: "lookup".to_owned(),
                arguments,
                extra: None,
            }]),
            observation: Some(Observation {
                results: vec![ObservationResult {
                    source_call_id: Some("call_1".to_owned()),
                    content: Some("42".to_owned()),
                    extra: None,
                }],
            }),
            metrics: None,
            reasoning_content: None,
            timestamp: None,
            extra: None,
        };
        let projected = project_step(&step);
        assert_eq!(projected.len(), 2);
        assert_eq!(projected[0].role, ChatRole::Assistant);
        assert_eq!(projected[0].content, "working");
        assert_eq!(
            projected[0].tool_calls,
            vec![(
                "call_1".to_owned(),
                "lookup".to_owned(),
                serde_json::json!({"key": "answer"})
            )]
        );
        assert_eq!(projected[1].role, ChatRole::Tool);
        assert_eq!(projected[1].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(projected[1].content, "42");
    }

    /// One real on-disk Full trajectory through the export: the Tagged SWE
    /// observation render (a non-zero exit is not the raw output), the
    /// labelled omissions (a format error and a provider failure), and the
    /// submit turn, with the trial manifest cross-checked.
    #[cfg(unix)]
    #[tokio::test]
    async fn export_renders_observations_and_labels_omissions() {
        use aiperf_core::model::agent::limits::AgentCounters;
        use aiperf_core::model::agent::limits::AgentLimits;
        use aiperf_core::model::agent::limits::AgentTimeLedger;
        use aiperf_core::model::agent::stop::AgentStopReason;
        use aiperf_core::model::agent::tool::ToolOutcome;
        use aiperf_core::model::agent::trajectory::AgentDefinitionDigest;
        use aiperf_core::model::agent::trajectory::AgentPath;
        use aiperf_core::model::agent::trajectory::FormatErrorEvent;
        use aiperf_core::model::agent::trajectory::FormatErrorKind;
        use aiperf_core::model::agent::trajectory::ModelCallCompletedEvent;
        use aiperf_core::model::agent::trajectory::ModelCallFailedEvent;
        use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;
        use aiperf_core::model::agent::trajectory::StartedEvent;
        use aiperf_core::model::agent::trajectory::StoppedEvent;
        use aiperf_core::model::agent::trajectory::ToolCallCompletedEvent;
        use aiperf_core::model::agent::trajectory::ToolCallHeader;
        use aiperf_core::model::agent::trajectory::ToolCallPlannedEvent;
        use aiperf_core::model::agent::trajectory::Usage;
        use aiperf_core::model::exchange::measure::FinishReason;
        use aiperf_core::model::exchange::wire::ChatMessage;
        use aiperf_core::model::exchange::wire::ChatRole;
        use aiperf_core::model::exchange::wire::ToolCallFunction;
        use aiperf_core::model::exchange::wire::ToolCallId;
        use aiperf_core::model::exchange::wire::ToolCallWire;
        use aiperf_engine::kernel::agent::trajectory::TrajectoryStore;
        use std::num::{NonZeroU8, NonZeroU32, NonZeroU64};

        let root = tempfile::tempdir().expect("temporary directory");
        let run = root.path().join("run");
        let trial = run
            .join("trials")
            .join("swe")
            .join("task")
            .join("rep-0")
            .join("trial-0");
        fs::create_dir_all(&trial).expect("create trial tree");
        fs::write(
            run.join("plan.json"),
            serde_json::to_vec(&serde_json::json!({
                "schema": "aiperf.eval/1",
                "endpoint_profiles": { "swe": { "model": "swe-model" } },
                "agent": { "kind": "native", "preset": "aiperf-shell-v1",
                    "sampling": { "temperature": 0.7, "max_output_tokens": 128 } }
            }))
            .expect("plan serializes"),
        )
        .expect("write plan.json");

        let store = TrajectoryStore::new();
        let sink = store
            .open(
                &trial,
                aiperf_core::model::agent::spec::TrajectoryMode::Full,
                Default::default(),
                None,
            )
            .await
            .expect("open the sink");
        let blob = |payload: &[u8]| {
            sink.blob(bytes::Bytes::copy_from_slice(payload))
                .expect("blob")
        };
        let message_blob =
            |message: &ChatMessage| blob(&serde_json::to_vec(message).expect("message"));
        let record = |event: TrajectoryEvent| TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: AgentPath::root(),
            at_ns: 0,
            event,
        };
        let limits = AgentLimits {
            max_parallel_tool_calls: std::num::NonZeroU8::MIN,
            model_calls: NonZeroU32::new(4).expect("nonzero"),
            tool_calls: None,
            max_tool_calls_per_turn: Some(NonZeroU32::new(32).expect("nonzero")),
            command_timeout_ns: NonZeroU64::new(60_000_000_000).expect("nonzero"),
            tokens: Default::default(),
            context_tokens: None,
            enable_summarize: false,
            proactive_summarization_threshold: None,
            wall_time_ns: None,
            working_time_ns: None,
            history_bytes: Some(NonZeroU32::new(8 * 1024 * 1024).expect("nonzero")),
            max_response_bytes: NonZeroU32::new(8 * 1024 * 1024).expect("nonzero"),
            consecutive_format_errors: Some(NonZeroU8::new(3).expect("nonzero")),
            children: Default::default(),
        };
        let usage = |prompt: u32| Usage {
            prompt_tokens: prompt,
            cached_prompt_tokens: 1,
            completion_tokens: 4,
        };

        let system = ChatMessage {
            role: ChatRole::System,
            content: Some("Follow the task.".to_owned()),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        };
        let user = ChatMessage {
            role: ChatRole::User,
            content: Some("Fix it.".to_owned()),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        };
        sink.submit(record(TrajectoryEvent::Started(Box::new(StartedEvent {
            program: AgentDefinitionDigest::new("0".repeat(64)).expect("digest"),
            limits,
            parent_call: None,
            session_id: "session-1".to_owned(),
        }))))
        .await
        .expect("started");

        // Call 0: a bash call whose command fails (Tagged render).
        let bash_args = br#"{"command":"false"}"#;
        let assistant0 = ChatMessage {
            role: ChatRole::Assistant,
            content: Some("Running the check.".to_owned()),
            tool_calls: vec![ToolCallWire {
                id: ToolCallId::new("call_bash_1").expect("id"),
                kind: aiperf_core::model::exchange::wire::ToolCallKind::Function,
                function: ToolCallFunction {
                    name: "bash".to_owned(),
                    arguments: "{\"command\":\"false\"}".to_owned(),
                },
            }],
            tool_call_id: None,
            reasoning: None,
        };
        sink.submit(record(TrajectoryEvent::ModelCallPlanned(
            ModelCallPlannedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(0),
                appended: vec![message_blob(&system), message_blob(&user)],
                policy_records: Vec::new(),
                tools: None,
                sampling: blob(br#"{"temperature":0.7}"#),
                max_output_tokens: Some(128),
            },
        )))
        .await
        .expect("plan 0");
        sink.submit(record(TrajectoryEvent::ModelCallCompleted(
            ModelCallCompletedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(0),
                message: message_blob(&assistant0),
                tool_calls: vec![ToolCallHeader {
                    call_id: ToolCallId::new("call_bash_1").expect("id"),
                    name: "bash".to_owned(),
                    args: blob(bash_args),
                }],
                finish: FinishReason::ToolCalls,
                usage: usage(10),
                record_uuid: uuid::Uuid::new_v4(),
            },
        )))
        .await
        .expect("completed 0");
        sink.submit(record(TrajectoryEvent::ToolCallPlanned(
            ToolCallPlannedEvent {
                call_id: ToolCallId::new("call_bash_1").expect("id"),
                tool: "bash".to_owned(),
                args: blob(bash_args),
            },
        )))
        .await
        .expect("tool planned");
        sink.submit(record(TrajectoryEvent::ToolCallCompleted(
            ToolCallCompletedEvent {
                call_id: ToolCallId::new("call_bash_1").expect("id"),
                termination: ToolTermination::Exited { code: 1 },
                output: blob(b"permission denied"),
                raw_output_bytes: 17,
                duration_ns: 5,
            },
        )))
        .await
        .expect("tool completed");

        // Call 1: planned with call 0's growth, then a format error (nothing
        // enters history); call 2: planned with no growth, then a provider
        // failure. Both are omitted with labels.
        let rendered0 = ObservationRenderer(aiperf_workloads::agent::presets::observation_spec(
            aiperf_core::model::agent::spec::AgentPresetId::AiperfShellV1,
        ))
        .render(&ToolOutcome {
            call_id: ToolCallId::new("call_bash_1").expect("id"),
            termination: ToolTermination::Exited { code: 1 },
            output: bytes::Bytes::from_static(b"permission denied"),
            raw_output_bytes: 17,
            duration_ns: 5,
        });
        sink.submit(record(TrajectoryEvent::ModelCallPlanned(
            ModelCallPlannedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(1),
                appended: vec![message_blob(&assistant0), message_blob(&rendered0)],
                policy_records: Vec::new(),
                tools: None,
                sampling: blob(br#"{"temperature":0.7}"#),
                max_output_tokens: Some(128),
            },
        )))
        .await
        .expect("plan 1");
        sink.submit(record(TrajectoryEvent::FormatError(FormatErrorEvent {
            call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(1),
            kind: FormatErrorKind::NoToolCall,
            usage: usage(12),
            message: None,
            tool_calls: Vec::new(),
            finish: None,
            record_uuid: None,
        })))
        .await
        .expect("format error");
        sink.submit(record(TrajectoryEvent::ModelCallPlanned(
            ModelCallPlannedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(2),
                appended: vec![],
                policy_records: Vec::new(),
                tools: None,
                sampling: blob(br#"{"temperature":0.7}"#),
                max_output_tokens: Some(128),
            },
        )))
        .await
        .expect("plan 2");
        sink.submit(record(TrajectoryEvent::ModelCallFailed(
            ModelCallFailedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(2),
                class: aiperf_core::model::agent::stop::ProviderFailureClass::Unavailable,
            },
        )))
        .await
        .expect("failed");

        // Call 3: submit (its synthetic completion is rendered too).
        let assistant3 = ChatMessage {
            role: ChatRole::Assistant,
            content: Some("Done.".to_owned()),
            tool_calls: vec![ToolCallWire {
                id: ToolCallId::new("call_submit").expect("id"),
                kind: aiperf_core::model::exchange::wire::ToolCallKind::Function,
                function: ToolCallFunction {
                    name: "submit".to_owned(),
                    arguments: "{}".to_owned(),
                },
            }],
            tool_call_id: None,
            reasoning: None,
        };
        sink.submit(record(TrajectoryEvent::ModelCallPlanned(
            ModelCallPlannedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(3),
                appended: vec![],
                policy_records: Vec::new(),
                tools: None,
                sampling: blob(br#"{"temperature":0.7}"#),
                max_output_tokens: Some(128),
            },
        )))
        .await
        .expect("plan 3");
        sink.submit(record(TrajectoryEvent::ModelCallCompleted(
            ModelCallCompletedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(3),
                message: message_blob(&assistant3),
                tool_calls: vec![ToolCallHeader {
                    call_id: ToolCallId::new("call_submit").expect("id"),
                    name: "submit".to_owned(),
                    args: blob(b"{}"),
                }],
                finish: FinishReason::ToolCalls,
                usage: usage(14),
                record_uuid: uuid::Uuid::new_v4(),
            },
        )))
        .await
        .expect("completed 3");
        sink.submit(record(TrajectoryEvent::ToolCallCompleted(
            ToolCallCompletedEvent {
                call_id: ToolCallId::new("call_submit").expect("id"),
                termination: ToolTermination::Exited { code: 0 },
                output: blob(b"submitted"),
                raw_output_bytes: 9,
                duration_ns: 1,
            },
        )))
        .await
        .expect("submit completed");
        sink.submit(record(TrajectoryEvent::Stopped(Box::new(StoppedEvent {
            stop: AgentStopReason::Submitted,
            ledger: AgentTimeLedger::default(),
            counters: AgentCounters::default(),
        }))))
        .await
        .expect("stopped");
        let reference = sink.close().await.expect("close the sink");

        fs::write(
            trial.join("trial.json"),
            serde_json::to_vec(&serde_json::json!({
                "trajectory": { "sha256": reference.sha256, "records": reference.records }
            }))
            .expect("manifest serializes"),
        )
        .expect("write trial.json");

        let summary = export_atif(&run, None).expect("export succeeds");
        assert_eq!(summary.model_calls, 2, "two completed calls");
        assert_eq!(summary.steps, 4, "two seeds + two call steps");
        let document: Value =
            serde_json::from_slice(&fs::read(summary.output_path).expect("read the export"))
                .expect("the export parses");
        let steps = document["steps"].as_array().expect("steps");
        let sources: Vec<&str> = steps
            .iter()
            .map(|step| step["source"].as_str().expect("source"))
            .collect();
        assert_eq!(sources, ["system", "user", "agent", "agent"]);
        // The bash step's observation is the Tagged render the model read,
        // not the raw dispatcher output.
        let content = steps[2]["observation"]["results"][0]["content"]
            .as_str()
            .expect("observation content");
        assert!(
            content.contains("<returncode>1</returncode>") && content.contains("permission denied"),
            "the Tagged render, not the raw output: {content:?}"
        );
        // The final submit step's observation is the one no later recorded
        // window proves (nothing drains the history after it), so assert its
        // recomputed content directly: the Tagged render of the synthetic
        // "submitted" completion.
        let submit_content = steps[3]["observation"]["results"][0]["content"]
            .as_str()
            .expect("submit observation content");
        assert_eq!(
            submit_content, "<returncode>0</returncode>\n<output>\nsubmitted</output>",
            "the submit observation is the recomputed Tagged render: {submit_content:?}"
        );
        assert_eq!(
            steps[2]["observation"]["results"][0]["extra"]["aiperf_termination"],
            serde_json::json!("exited:1")
        );
        let omitted = &document["extra"]["aiperf_export"]["omitted"];
        assert_eq!(omitted["format_error_calls"], serde_json::json!(1));
        assert_eq!(omitted["failed_calls"], serde_json::json!(1));
        assert_eq!(omitted["no_settlement_record_calls"], serde_json::json!(0));
        assert_eq!(omitted["child_sessions"], serde_json::json!(0));
        assert_eq!(
            document["extra"]["aiperf_export"]["terminal"],
            serde_json::json!("stopped:submitted")
        );
        assert_eq!(
            document["extra"]["aiperf_export"]["exceeds_import_budgets"],
            serde_json::json!([]),
            "an in-budget export carries the empty label"
        );
        assert_eq!(
            document["final_metrics"]["total_steps"],
            serde_json::json!(4),
            "total_steps is the step count"
        );
    }

    #[test]
    fn a_compaction_may_retain_an_interior_selection_not_only_a_prefix() {
        use aiperf_core::model::exchange::wire::{ChatMessage, ChatRole};

        let message = |content: &str| ChatMessage {
            role: ChatRole::User,
            content: Some(content.to_owned()),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        };
        let window: Vec<WireProjection> = ["system", "task", "e1", "tool1", "e2", "tool2"]
            .into_iter()
            .map(|content| project_message(&message(content)))
            .collect();

        // A prefix is still accepted: oracle recovery retains one.
        assert!(retained_are_an_ordered_subset(
            &window,
            &[message("system"), message("task")]
        ));
        // An interior selection is accepted: the retained messages keep their
        // original order but are not the window's leading messages. This is the
        // shape a host-supplied policy produces, and a prefix check rejected it.
        assert!(retained_are_an_ordered_subset(
            &window,
            &[
                message("system"),
                message("task"),
                message("e2"),
                message("tool2"),
            ]
        ));
        // Out of order is refused.
        assert!(!retained_are_an_ordered_subset(
            &window,
            &[message("e2"), message("system")]
        ));
        // A message that was never in the window is refused.
        assert!(!retained_are_an_ordered_subset(
            &window,
            &[message("absent")]
        ));
        // Retaining nothing is trivially a subset.
        assert!(retained_are_an_ordered_subset(&window, &[]));
    }

    #[cfg(unix)]
    #[tokio::test(flavor = "current_thread")]
    async fn proactive_compaction_reemits_unplanned_retention_and_round_trips() {
        // A proactive boundary can retain the latest completion and its tool
        // observation before any later plan records them. The export writes the
        // context_management replace marker and reemits that interior selection
        // plus the handoff, so re-importing reconstructs exactly the recorded
        // post-compaction request window.
        use aiperf_core::config::model::dataset::{
            AtifAggregatedStepPolicy, RecordedAgentSourceFormat,
        };
        use aiperf_core::model::agent::limits::AgentCounters;
        use aiperf_core::model::agent::limits::AgentLimits;
        use aiperf_core::model::agent::limits::AgentTimeLedger;
        use aiperf_core::model::agent::stop::AgentStopReason;
        use aiperf_core::model::agent::tool::ToolOutcome;
        use aiperf_core::model::agent::trajectory::AgentDefinitionDigest;
        use aiperf_core::model::agent::trajectory::AgentPath;
        use aiperf_core::model::agent::trajectory::ModelCallCompletedEvent;
        use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;
        use aiperf_core::model::agent::trajectory::StartedEvent;
        use aiperf_core::model::agent::trajectory::StoppedEvent;
        use aiperf_core::model::agent::trajectory::ToolCallCompletedEvent;
        use aiperf_core::model::agent::trajectory::ToolCallHeader;
        use aiperf_core::model::agent::trajectory::ToolCallPlannedEvent;
        use aiperf_core::model::agent::trajectory::Usage;
        use aiperf_core::model::exchange::measure::FinishReason;
        use aiperf_core::model::exchange::wire::ChatMessage;
        use aiperf_core::model::exchange::wire::ChatRole;
        use aiperf_core::model::exchange::wire::ToolCallFunction;
        use aiperf_core::model::exchange::wire::ToolCallId;
        use aiperf_core::model::exchange::wire::ToolCallWire;
        use aiperf_engine::kernel::agent::trajectory::TrajectoryStore;
        use aiperf_workloads::agent::observation::ObservationRenderer;
        use aiperf_workloads::graph::recorded_agent::{
            discover_imported_agent_read_set, parse_imported_agent_sessions,
        };
        use std::num::{NonZeroU8, NonZeroU32, NonZeroU64};

        let root = tempfile::tempdir().expect("tempdir");
        let run = root.path().join("run");
        let trial = run
            .join("trials")
            .join("swe")
            .join("task")
            .join("rep-0")
            .join("trial-0");
        fs::create_dir_all(&trial).expect("create trial tree");
        fs::write(
            run.join("plan.json"),
            serde_json::to_vec(&serde_json::json!({
                "schema": "aiperf.eval/1",
                "endpoint_profiles": { "swe": { "model": "m" } },
                "agent": { "kind": "native", "preset": "aiperf-shell-v1",
                    "sampling": { "temperature": 0.7, "max_output_tokens": 128 } }
            }))
            .expect("plan serializes"),
        )
        .expect("write plan.json");
        let store = TrajectoryStore::new();
        let sink = store
            .open(
                &trial,
                aiperf_core::model::agent::spec::TrajectoryMode::Full,
                Default::default(),
                None,
            )
            .await
            .expect("open the sink");
        let blob = |payload: &[u8]| {
            sink.blob(bytes::Bytes::copy_from_slice(payload))
                .expect("blob")
        };
        let message_blob =
            |message: &ChatMessage| blob(&serde_json::to_vec(message).expect("message"));
        let record = |event: TrajectoryEvent| TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: AgentPath::root(),
            at_ns: 0,
            event,
        };
        let user_message = |content: &str| ChatMessage {
            role: ChatRole::User,
            content: Some(content.to_owned()),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        };
        let system = ChatMessage {
            role: ChatRole::System,
            content: Some("Follow the task.".to_owned()),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        };
        let user = user_message("Fix it.");
        sink.submit(record(TrajectoryEvent::Started(Box::new(StartedEvent {
            program: AgentDefinitionDigest::new("0".repeat(64)).expect("digest"),
            limits: AgentLimits {
                max_parallel_tool_calls: std::num::NonZeroU8::MIN,
                model_calls: NonZeroU32::new(4).expect("nonzero"),
                tool_calls: None,
                max_tool_calls_per_turn: Some(NonZeroU32::new(32).expect("nonzero")),
                command_timeout_ns: NonZeroU64::new(60_000_000_000).expect("nonzero"),
                tokens: Default::default(),
                context_tokens: None,
                enable_summarize: false,
                proactive_summarization_threshold: None,
                wall_time_ns: None,
                working_time_ns: None,
                history_bytes: Some(NonZeroU32::new(8 * 1024 * 1024).expect("nonzero")),
                max_response_bytes: NonZeroU32::new(8 * 1024 * 1024).expect("nonzero"),
                consecutive_format_errors: Some(NonZeroU8::new(3).expect("nonzero")),
                children: Default::default(),
            },
            parent_call: None,
            session_id: "session-1".to_owned(),
        }))))
        .await
        .expect("started");
        // Call 0 completes with a bash call whose observation enters history.
        let bash_args = br#"{"command":"false"}"#;
        let assistant0 = ChatMessage {
            role: ChatRole::Assistant,
            content: Some("Running the check.".to_owned()),
            tool_calls: vec![ToolCallWire {
                id: ToolCallId::new("call_bash_1").expect("id"),
                kind: aiperf_core::model::exchange::wire::ToolCallKind::Function,
                function: ToolCallFunction {
                    name: "bash".to_owned(),
                    arguments: "{\"command\":\"false\"}".to_owned(),
                },
            }],
            tool_call_id: None,
            reasoning: None,
        };
        sink.submit(record(TrajectoryEvent::ModelCallPlanned(
            ModelCallPlannedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(0),
                appended: vec![message_blob(&system), message_blob(&user)],
                policy_records: Vec::new(),
                tools: None,
                sampling: blob(br#"{"temperature":0.7}"#),
                max_output_tokens: Some(128),
            },
        )))
        .await
        .expect("plan 0");
        sink.submit(record(TrajectoryEvent::ModelCallCompleted(
            ModelCallCompletedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(0),
                message: message_blob(&assistant0),
                tool_calls: vec![ToolCallHeader {
                    call_id: ToolCallId::new("call_bash_1").expect("id"),
                    name: "bash".to_owned(),
                    args: blob(bash_args),
                }],
                finish: FinishReason::ToolCalls,
                usage: Usage {
                    prompt_tokens: 10,
                    cached_prompt_tokens: 1,
                    completion_tokens: 4,
                },
                record_uuid: uuid::Uuid::new_v4(),
            },
        )))
        .await
        .expect("completed 0");
        sink.submit(record(TrajectoryEvent::ToolCallPlanned(
            ToolCallPlannedEvent {
                call_id: ToolCallId::new("call_bash_1").expect("id"),
                tool: "bash".to_owned(),
                args: blob(bash_args),
            },
        )))
        .await
        .expect("tool planned");
        sink.submit(record(TrajectoryEvent::ToolCallCompleted(
            ToolCallCompletedEvent {
                call_id: ToolCallId::new("call_bash_1").expect("id"),
                termination: ToolTermination::Exited { code: 1 },
                output: blob(b"permission denied"),
                raw_output_bytes: 17,
                duration_ns: 5,
            },
        )))
        .await
        .expect("tool completed");
        let rendered0 = ObservationRenderer(aiperf_workloads::agent::presets::observation_spec(
            aiperf_core::model::agent::spec::AgentPresetId::AiperfShellV1,
        ))
        .render(&ToolOutcome {
            call_id: ToolCallId::new("call_bash_1").expect("id"),
            termination: ToolTermination::Exited { code: 1 },
            output: bytes::Bytes::from_static(b"permission denied"),
            raw_output_bytes: 17,
            duration_ns: 5,
        });
        // Before call 1 is planned, a host policy retains an interior selection:
        // the seed, call 0's completion, and its rendered observation. The last
        // planned window contains only the seed and task, so a clamped prefix
        // comparison would reject this valid replacement.
        let handoff = user_message("task\n\nSummary: SHORT");
        sink.submit(record(TrajectoryEvent::ContextCompaction(
            aiperf_core::model::agent::trajectory::ContextCompactionEvent {
                call: None,
                trigger:
                    aiperf_core::model::agent::trajectory::CompactionTrigger::ProactiveThreshold,
                tier: aiperf_core::model::agent::trajectory::CompactionTier::ShortSummary,
                retained: 3,
                dropped: 1,
                history: vec![
                    message_blob(&system),
                    message_blob(&assistant0),
                    message_blob(&rendered0),
                    message_blob(&handoff),
                ],
                policy_records: vec![],
                usage: Usage {
                    prompt_tokens: 12,
                    cached_prompt_tokens: 0,
                    completion_tokens: 4,
                },
            },
        )))
        .await
        .expect("compaction");
        // Call 1 plans with no growth: the compaction record carries the whole
        // post-boundary window.
        sink.submit(record(TrajectoryEvent::ModelCallPlanned(
            ModelCallPlannedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(1),
                appended: vec![],
                policy_records: Vec::new(),
                tools: None,
                sampling: blob(br#"{"temperature":0.7}"#),
                max_output_tokens: Some(128),
            },
        )))
        .await
        .expect("plan 1");
        let assistant1 = ChatMessage {
            role: ChatRole::Assistant,
            content: Some("Done.".to_owned()),
            tool_calls: vec![ToolCallWire {
                id: ToolCallId::new("call_submit").expect("id"),
                kind: aiperf_core::model::exchange::wire::ToolCallKind::Function,
                function: ToolCallFunction {
                    name: "submit".to_owned(),
                    arguments: "{}".to_owned(),
                },
            }],
            tool_call_id: None,
            reasoning: None,
        };
        sink.submit(record(TrajectoryEvent::ModelCallCompleted(
            ModelCallCompletedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(1),
                message: message_blob(&assistant1),
                tool_calls: vec![ToolCallHeader {
                    call_id: ToolCallId::new("call_submit").expect("id"),
                    name: "submit".to_owned(),
                    args: blob(b"{}"),
                }],
                finish: FinishReason::ToolCalls,
                usage: Usage {
                    prompt_tokens: 60,
                    cached_prompt_tokens: 30,
                    completion_tokens: 4,
                },
                record_uuid: uuid::Uuid::new_v4(),
            },
        )))
        .await
        .expect("completed 1");
        sink.submit(record(TrajectoryEvent::ToolCallCompleted(
            ToolCallCompletedEvent {
                call_id: ToolCallId::new("call_submit").expect("id"),
                termination: ToolTermination::Exited { code: 0 },
                output: blob(b"submitted"),
                raw_output_bytes: 9,
                duration_ns: 1,
            },
        )))
        .await
        .expect("submit completed");
        sink.submit(record(TrajectoryEvent::Stopped(Box::new(StoppedEvent {
            stop: AgentStopReason::Submitted,
            ledger: AgentTimeLedger::default(),
            counters: AgentCounters::default(),
        }))))
        .await
        .expect("stopped");
        let reference = sink.close().await.expect("close the sink");
        fs::write(
            trial.join("trial.json"),
            serde_json::to_vec(&serde_json::json!({
                "trajectory": { "sha256": reference.sha256, "records": reference.records }
            }))
            .expect("manifest serializes"),
        )
        .expect("write trial.json");

        let summary = export_atif(&run, None).expect("export succeeds");
        assert_eq!(summary.model_calls, 2, "the two completed calls");
        let document: Value =
            serde_json::from_slice(&fs::read(&summary.output_path).expect("read the export"))
                .expect("the export parses");
        let steps = document["steps"].as_array().expect("steps");
        let sources: Vec<&str> = steps
            .iter()
            .map(|step| step["source"].as_str().expect("source"))
            .collect();
        assert_eq!(
            sources,
            [
                "system", // seed
                "user",   // seed
                "agent",  // call 0 (bash)
                "system", // the compaction boundary marker
                "system", // retained system message, reemitted
                "agent",  // retained assistant + its observation (llm_call_count 0)
                "user",   // the handoff
                "agent",  // call 1 (submit)
            ]
        );
        let marker = &steps[3];
        assert_eq!(
            marker["message"].as_str().expect("marker message"),
            "Performed context summarization and handoff to continue task."
        );
        assert_eq!(
            marker["extra"]["context_management"],
            serde_json::json!({"type": "compaction", "boundary": "replace"})
        );
        // The retained assistant step is a deterministic dispatch carrying
        // its tool call and the observation.
        let retained_agent = &steps[5];
        assert_eq!(retained_agent["llm_call_count"], serde_json::json!(0));
        assert_eq!(
            retained_agent["tool_calls"][0]["tool_call_id"],
            serde_json::json!("call_bash_1")
        );
        assert_eq!(
            retained_agent["observation"]["results"][0]["source_call_id"],
            serde_json::json!("call_bash_1")
        );
        assert_eq!(
            document["extra"]["aiperf_export"]["omitted"]["context_compactions"],
            serde_json::json!(1)
        );

        // Round-trip: the exported document re-imports with the post-boundary
        // call's request window equal to the recorded post-compaction history.
        let read_set = discover_imported_agent_read_set(
            &summary.output_path,
            None,
            RecordedAgentSourceFormat::HarborAtif,
            None,
        )
        .expect("discover the exported document");
        let sessions = parse_imported_agent_sessions(&read_set, AtifAggregatedStepPolicy::Refuse)
            .expect("the exported ATIF re-imports");
        assert_eq!(sessions.len(), 1);
        let session = &sessions[0];
        // Two model calls: the pre-boundary call 0 and the post-boundary
        // call 1 (the retained assistant reemission is a zero-call dispatch).
        assert_eq!(session.calls.len(), 2);
        let expected: Vec<Value> = [&system, &assistant0, &rendered0, &handoff]
            .into_iter()
            .map(|message| serde_json::to_value(message).expect("message"))
            .collect();
        let imported: Vec<Value> = session
            .request_messages(1)
            .expect("post-boundary request window")
            .iter()
            .map(|message| serde_json::from_slice(&message.wire).expect("wire"))
            .collect();
        assert_eq!(
            imported, expected,
            "the re-imported window is the recorded post-compaction history"
        );
    }

    #[cfg(unix)]
    #[tokio::test(flavor = "current_thread")]
    async fn two_compactions_keep_the_tracked_window_intact() {
        // Two compactions in one session: the second boundary's retained
        // prefix is drawn from the first replacement. The exporter must
        // CLEAR and rebuild its tracking windows at each boundary —
        // retaining-and-appending would duplicate the prefix, fail the
        // second boundary's prefix comparison, and overcharge the
        // replay-byte accounting.
        use aiperf_core::config::model::dataset::{
            AtifAggregatedStepPolicy, RecordedAgentSourceFormat,
        };
        use aiperf_core::model::agent::limits::AgentCounters;
        use aiperf_core::model::agent::limits::AgentLimits;
        use aiperf_core::model::agent::limits::AgentTimeLedger;
        use aiperf_core::model::agent::stop::AgentStopReason;
        use aiperf_core::model::agent::tool::ToolOutcome;
        use aiperf_core::model::agent::trajectory::AgentDefinitionDigest;
        use aiperf_core::model::agent::trajectory::AgentPath;
        use aiperf_core::model::agent::trajectory::ModelCallCompletedEvent;
        use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;
        use aiperf_core::model::agent::trajectory::StartedEvent;
        use aiperf_core::model::agent::trajectory::StoppedEvent;
        use aiperf_core::model::agent::trajectory::ToolCallCompletedEvent;
        use aiperf_core::model::agent::trajectory::ToolCallHeader;
        use aiperf_core::model::agent::trajectory::ToolCallPlannedEvent;
        use aiperf_core::model::agent::trajectory::Usage;
        use aiperf_core::model::exchange::measure::FinishReason;
        use aiperf_core::model::exchange::wire::ChatMessage;
        use aiperf_core::model::exchange::wire::ChatRole;
        use aiperf_core::model::exchange::wire::ToolCallFunction;
        use aiperf_core::model::exchange::wire::ToolCallId;
        use aiperf_core::model::exchange::wire::ToolCallWire;
        use aiperf_engine::kernel::agent::trajectory::TrajectoryStore;
        use aiperf_workloads::agent::observation::ObservationRenderer;
        use aiperf_workloads::graph::recorded_agent::{
            discover_imported_agent_read_set, parse_imported_agent_sessions,
        };
        use std::num::{NonZeroU8, NonZeroU32, NonZeroU64};

        let root = tempfile::tempdir().expect("tempdir");
        let run = root.path().join("run");
        let trial = run
            .join("trials")
            .join("swe")
            .join("task")
            .join("rep-0")
            .join("trial-0");
        fs::create_dir_all(&trial).expect("create trial tree");
        fs::write(
            run.join("plan.json"),
            serde_json::to_vec(&serde_json::json!({
                "schema": "aiperf.eval/1",
                "endpoint_profiles": { "swe": { "model": "m" } },
                "agent": { "kind": "native", "preset": "aiperf-shell-v1",
                    "sampling": { "temperature": 0.7, "max_output_tokens": 128 } }
            }))
            .expect("plan serializes"),
        )
        .expect("write plan.json");
        let store = TrajectoryStore::new();
        let sink = store
            .open(
                &trial,
                aiperf_core::model::agent::spec::TrajectoryMode::Full,
                Default::default(),
                None,
            )
            .await
            .expect("open the sink");
        let blob = |payload: &[u8]| {
            sink.blob(bytes::Bytes::copy_from_slice(payload))
                .expect("blob")
        };
        let message_blob =
            |message: &ChatMessage| blob(&serde_json::to_vec(message).expect("message"));
        let record = |event: TrajectoryEvent| TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: AgentPath::root(),
            at_ns: 0,
            event,
        };
        let user_message = |content: &str| ChatMessage {
            role: ChatRole::User,
            content: Some(content.to_owned()),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        };
        let system = ChatMessage {
            role: ChatRole::System,
            content: Some("Follow the task.".to_owned()),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        };
        let user = user_message("Fix it.");
        sink.submit(record(TrajectoryEvent::Started(Box::new(StartedEvent {
            program: AgentDefinitionDigest::new("0".repeat(64)).expect("digest"),
            limits: AgentLimits {
                max_parallel_tool_calls: std::num::NonZeroU8::MIN,
                model_calls: NonZeroU32::new(8).expect("nonzero"),
                tool_calls: None,
                max_tool_calls_per_turn: Some(NonZeroU32::new(32).expect("nonzero")),
                command_timeout_ns: NonZeroU64::new(60_000_000_000).expect("nonzero"),
                tokens: Default::default(),
                context_tokens: None,
                enable_summarize: false,
                proactive_summarization_threshold: None,
                wall_time_ns: None,
                working_time_ns: None,
                history_bytes: Some(NonZeroU32::new(8 * 1024 * 1024).expect("nonzero")),
                max_response_bytes: NonZeroU32::new(8 * 1024 * 1024).expect("nonzero"),
                consecutive_format_errors: Some(NonZeroU8::new(3).expect("nonzero")),
                children: Default::default(),
            },
            parent_call: None,
            session_id: "session-1".to_owned(),
        }))))
        .await
        .expect("started");
        let question = user_message("What remains?");
        let answer = ChatMessage {
            role: ChatRole::Assistant,
            content: Some("These facts.".to_owned()),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        };
        let handoff1 = user_message(
            "Here are the answers the other agent provided.\n\nThese facts.\n\nContinue working on this task from where the previous agent left off. You can no longer ask questions. Please follow the spec to interact with the terminal.",
        );
        // Call 0 overflows; the full tier replaces the history.
        sink.submit(record(TrajectoryEvent::ModelCallPlanned(
            ModelCallPlannedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(0),
                appended: vec![message_blob(&system), message_blob(&user)],
                policy_records: Vec::new(),
                tools: None,
                sampling: blob(br#"{"temperature":0.7}"#),
                max_output_tokens: Some(128),
            },
        )))
        .await
        .expect("plan 0");
        sink.submit(record(TrajectoryEvent::ContextCompaction(
            aiperf_core::model::agent::trajectory::ContextCompactionEvent {
                call: Some(aiperf_core::model::agent::trajectory::ModelCallIndex::new(
                    0,
                )),
                trigger: aiperf_core::model::agent::trajectory::CompactionTrigger::ProviderOverflow,
                tier: aiperf_core::model::agent::trajectory::CompactionTier::Summarized,
                retained: 1,
                dropped: 1,
                history: vec![
                    message_blob(&system),
                    message_blob(&question),
                    message_blob(&answer),
                    message_blob(&handoff1),
                ],
                policy_records: vec![],
                usage: Usage::default(),
            },
        )))
        .await
        .expect("compaction 1");
        // Call 1 completes with a bash call; its observation enters history.
        let assistant1 = ChatMessage {
            role: ChatRole::Assistant,
            content: Some("Checking.".to_owned()),
            tool_calls: vec![ToolCallWire {
                id: ToolCallId::new("call_bash_1").expect("id"),
                kind: aiperf_core::model::exchange::wire::ToolCallKind::Function,
                function: ToolCallFunction {
                    name: "bash".to_owned(),
                    arguments: "{\"command\":\"false\"}".to_owned(),
                },
            }],
            tool_call_id: None,
            reasoning: None,
        };
        sink.submit(record(TrajectoryEvent::ModelCallPlanned(
            ModelCallPlannedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(1),
                appended: vec![],
                policy_records: Vec::new(),
                tools: None,
                sampling: blob(br#"{"temperature":0.7}"#),
                max_output_tokens: Some(128),
            },
        )))
        .await
        .expect("plan 1");
        sink.submit(record(TrajectoryEvent::ModelCallCompleted(
            ModelCallCompletedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(1),
                message: message_blob(&assistant1),
                tool_calls: vec![ToolCallHeader {
                    call_id: ToolCallId::new("call_bash_1").expect("id"),
                    name: "bash".to_owned(),
                    args: blob(br#"{"command":"false"}"#),
                }],
                finish: FinishReason::ToolCalls,
                usage: Usage::default(),
                record_uuid: uuid::Uuid::new_v4(),
            },
        )))
        .await
        .expect("completed 1");
        sink.submit(record(TrajectoryEvent::ToolCallPlanned(
            ToolCallPlannedEvent {
                call_id: ToolCallId::new("call_bash_1").expect("id"),
                tool: "bash".to_owned(),
                args: blob(br#"{"command":"false"}"#),
            },
        )))
        .await
        .expect("tool planned");
        sink.submit(record(TrajectoryEvent::ToolCallCompleted(
            ToolCallCompletedEvent {
                call_id: ToolCallId::new("call_bash_1").expect("id"),
                termination: ToolTermination::Exited { code: 1 },
                output: blob(b"permission denied"),
                raw_output_bytes: 17,
                duration_ns: 5,
            },
        )))
        .await
        .expect("tool completed");
        let rendered1 = ObservationRenderer(aiperf_workloads::agent::presets::observation_spec(
            aiperf_core::model::agent::spec::AgentPresetId::AiperfShellV1,
        ))
        .render(&ToolOutcome {
            call_id: ToolCallId::new("call_bash_1").expect("id"),
            termination: ToolTermination::Exited { code: 1 },
            output: bytes::Bytes::from_static(b"permission denied"),
            raw_output_bytes: 17,
            duration_ns: 5,
        });
        // Call 2 overflows; the short-summary tier keeps the whole current
        // history (the first replacement plus call 1's growth) and appends
        // the handoff.
        sink.submit(record(TrajectoryEvent::ModelCallPlanned(
            ModelCallPlannedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(2),
                appended: vec![message_blob(&assistant1), message_blob(&rendered1)],
                policy_records: Vec::new(),
                tools: None,
                sampling: blob(br#"{"temperature":0.7}"#),
                max_output_tokens: Some(128),
            },
        )))
        .await
        .expect("plan 2");
        let handoff2 = user_message("task\n\nSummary: SHORT");
        sink.submit(record(TrajectoryEvent::ContextCompaction(
            aiperf_core::model::agent::trajectory::ContextCompactionEvent {
                call: Some(aiperf_core::model::agent::trajectory::ModelCallIndex::new(
                    2,
                )),
                trigger: aiperf_core::model::agent::trajectory::CompactionTrigger::ProviderOverflow,
                tier: aiperf_core::model::agent::trajectory::CompactionTier::ShortSummary,
                retained: 6,
                dropped: 0,
                history: vec![
                    message_blob(&system),
                    message_blob(&question),
                    message_blob(&answer),
                    message_blob(&handoff1),
                    message_blob(&assistant1),
                    message_blob(&rendered1),
                    message_blob(&handoff2),
                ],
                policy_records: vec![],
                usage: Usage::default(),
            },
        )))
        .await
        .expect("compaction 2");
        sink.submit(record(TrajectoryEvent::ModelCallPlanned(
            ModelCallPlannedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(3),
                appended: vec![],
                policy_records: Vec::new(),
                tools: None,
                sampling: blob(br#"{"temperature":0.7}"#),
                max_output_tokens: Some(128),
            },
        )))
        .await
        .expect("plan 3");
        let assistant3 = ChatMessage {
            role: ChatRole::Assistant,
            content: Some("Done.".to_owned()),
            tool_calls: vec![ToolCallWire {
                id: ToolCallId::new("call_submit").expect("id"),
                kind: aiperf_core::model::exchange::wire::ToolCallKind::Function,
                function: ToolCallFunction {
                    name: "submit".to_owned(),
                    arguments: "{}".to_owned(),
                },
            }],
            tool_call_id: None,
            reasoning: None,
        };
        sink.submit(record(TrajectoryEvent::ModelCallCompleted(
            ModelCallCompletedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(3),
                message: message_blob(&assistant3),
                tool_calls: vec![ToolCallHeader {
                    call_id: ToolCallId::new("call_submit").expect("id"),
                    name: "submit".to_owned(),
                    args: blob(b"{}"),
                }],
                finish: FinishReason::ToolCalls,
                usage: Usage::default(),
                record_uuid: uuid::Uuid::new_v4(),
            },
        )))
        .await
        .expect("completed 3");
        sink.submit(record(TrajectoryEvent::ToolCallCompleted(
            ToolCallCompletedEvent {
                call_id: ToolCallId::new("call_submit").expect("id"),
                termination: ToolTermination::Exited { code: 0 },
                output: blob(b"submitted"),
                raw_output_bytes: 9,
                duration_ns: 1,
            },
        )))
        .await
        .expect("submit completed");
        sink.submit(record(TrajectoryEvent::Stopped(Box::new(StoppedEvent {
            stop: AgentStopReason::Submitted,
            ledger: AgentTimeLedger::default(),
            counters: AgentCounters::default(),
        }))))
        .await
        .expect("stopped");
        let reference = sink.close().await.expect("close the sink");
        fs::write(
            trial.join("trial.json"),
            serde_json::to_vec(&serde_json::json!({
                "trajectory": { "sha256": reference.sha256, "records": reference.records }
            }))
            .expect("manifest serializes"),
        )
        .expect("write trial.json");

        let summary = export_atif(&run, None).expect("export succeeds across two boundaries");
        assert_eq!(summary.model_calls, 2, "calls 1 and 3 completed");
        let document: Value =
            serde_json::from_slice(&fs::read(&summary.output_path).expect("read the export"))
                .expect("the export parses");
        assert_eq!(
            document["extra"]["aiperf_export"]["omitted"]["context_compactions"],
            serde_json::json!(2)
        );

        // Round-trip: the final call's re-imported request window is exactly
        // the second compaction's recorded history — no duplicated prefix.
        let read_set = discover_imported_agent_read_set(
            &summary.output_path,
            None,
            RecordedAgentSourceFormat::HarborAtif,
            None,
        )
        .expect("discover the exported document");
        let sessions = parse_imported_agent_sessions(&read_set, AtifAggregatedStepPolicy::Refuse)
            .expect("the exported ATIF re-imports");
        assert_eq!(sessions.len(), 1);
        let expected: Vec<Value> = [
            &system,
            &question,
            &answer,
            &handoff1,
            &assistant1,
            &rendered1,
            &handoff2,
        ]
        .into_iter()
        .map(|message| serde_json::to_value(message).expect("message"))
        .collect();
        let imported: Vec<Value> = sessions[0]
            .request_messages(1)
            .expect("the post-second-boundary request window")
            .iter()
            .map(|message| serde_json::from_slice(&message.wire).expect("wire"))
            .collect();
        assert_eq!(
            imported, expected,
            "the second boundary rebuilds the window from the replacement, not the prefix twice"
        );
    }

    /// A no-policy proactive compaction fires before call 0 (the replacement
    /// applies at the first boundary): the retained seed was never recorded in
    /// a planned call's window, so the ordered-subset validation has nothing to
    /// compare it against. Those unrecorded retained messages must
    /// export as the boundary's retained prefix — never refused — and the
    /// document must re-import to the recorded post-compaction window.
    #[cfg(unix)]
    #[tokio::test(flavor = "current_thread")]
    async fn before_call0_compaction_exports_previously_unrecorded_retention() {
        use aiperf_core::config::model::dataset::{
            AtifAggregatedStepPolicy, RecordedAgentSourceFormat,
        };
        use aiperf_core::model::agent::limits::AgentCounters;
        use aiperf_core::model::agent::limits::AgentLimits;
        use aiperf_core::model::agent::limits::AgentTimeLedger;
        use aiperf_core::model::agent::stop::AgentStopReason;
        use aiperf_core::model::agent::trajectory::AgentDefinitionDigest;
        use aiperf_core::model::agent::trajectory::AgentPath;
        use aiperf_core::model::agent::trajectory::CompactionTier;
        use aiperf_core::model::agent::trajectory::CompactionTrigger;
        use aiperf_core::model::agent::trajectory::ModelCallCompletedEvent;
        use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;
        use aiperf_core::model::agent::trajectory::StartedEvent;
        use aiperf_core::model::agent::trajectory::StoppedEvent;
        use aiperf_core::model::agent::trajectory::Usage;
        use aiperf_core::model::exchange::measure::FinishReason;
        use aiperf_core::model::exchange::wire::ChatMessage;
        use aiperf_core::model::exchange::wire::ChatRole;
        use aiperf_engine::kernel::agent::trajectory::TrajectoryStore;
        use aiperf_workloads::graph::recorded_agent::{
            discover_imported_agent_read_set, parse_imported_agent_sessions,
        };
        use std::num::{NonZeroU8, NonZeroU32, NonZeroU64};

        let root = tempfile::tempdir().expect("tempdir");
        let run = root.path().join("run");
        let trial = run
            .join("trials")
            .join("swe")
            .join("task")
            .join("rep-0")
            .join("trial-0");
        fs::create_dir_all(&trial).expect("create trial tree");
        fs::write(
            run.join("plan.json"),
            serde_json::to_vec(&serde_json::json!({
                "schema": "aiperf.eval/1",
                "endpoint_profiles": { "swe": { "model": "m" } },
                "agent": { "kind": "native", "preset": "aiperf-shell-v1",
                    "sampling": { "temperature": 0.7, "max_output_tokens": 128 } }
            }))
            .expect("plan serializes"),
        )
        .expect("write plan.json");
        let store = TrajectoryStore::new();
        let sink = store
            .open(
                &trial,
                aiperf_core::model::agent::spec::TrajectoryMode::Full,
                Default::default(),
                None,
            )
            .await
            .expect("open the sink");
        let blob = |payload: &[u8]| {
            sink.blob(bytes::Bytes::copy_from_slice(payload))
                .expect("blob")
        };
        let message_blob =
            |message: &ChatMessage| blob(&serde_json::to_vec(message).expect("message"));
        let record = |event: TrajectoryEvent| TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: AgentPath::root(),
            at_ns: 0,
            event,
        };
        let user_message = |content: &str| ChatMessage {
            role: ChatRole::User,
            content: Some(content.to_owned()),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        };
        let system = ChatMessage {
            role: ChatRole::System,
            content: Some("Follow the task.".to_owned()),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        };
        let handoff = user_message(
            "Here are the answers the other agent provided.\n\nThese facts.\n\nContinue working on this task from where the previous agent left off. You can no longer ask questions. Please follow the spec to interact with the terminal.",
        );
        sink.submit(record(TrajectoryEvent::Started(Box::new(StartedEvent {
            program: AgentDefinitionDigest::new("0".repeat(64)).expect("digest"),
            limits: AgentLimits {
                max_parallel_tool_calls: std::num::NonZeroU8::MIN,
                model_calls: NonZeroU32::new(4).expect("nonzero"),
                tool_calls: None,
                max_tool_calls_per_turn: Some(NonZeroU32::new(32).expect("nonzero")),
                command_timeout_ns: NonZeroU64::new(60_000_000_000).expect("nonzero"),
                tokens: Default::default(),
                context_tokens: None,
                enable_summarize: false,
                proactive_summarization_threshold: None,
                wall_time_ns: None,
                working_time_ns: None,
                history_bytes: Some(NonZeroU32::new(8 * 1024 * 1024).expect("nonzero")),
                max_response_bytes: NonZeroU32::new(8 * 1024 * 1024).expect("nonzero"),
                consecutive_format_errors: Some(NonZeroU8::new(3).expect("nonzero")),
                children: Default::default(),
            },
            parent_call: None,
            session_id: "session-1".to_owned(),
        }))))
        .await
        .expect("started");
        // The proactive compaction fires before call 0: no policy (the oracle
        // summarization tier) retains the seed and appends the handoff, and no
        // planned call precedes it, so nothing was recorded in a request window.
        sink.submit(record(TrajectoryEvent::ContextCompaction(
            aiperf_core::model::agent::trajectory::ContextCompactionEvent {
                call: None,
                trigger: CompactionTrigger::ProactiveThreshold,
                tier: CompactionTier::Summarized,
                retained: 1,
                dropped: 1,
                history: vec![message_blob(&system), message_blob(&handoff)],
                policy_records: vec![],
                usage: Usage::default(),
            },
        )))
        .await
        .expect("compaction before call 0");
        // The runner resets `submitted` at the replacement, so call 0 plans
        // with an empty appended window: the post-compaction history lives
        // only in the compaction record.
        sink.submit(record(TrajectoryEvent::ModelCallPlanned(
            ModelCallPlannedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(0),
                appended: vec![],
                policy_records: Vec::new(),
                tools: None,
                sampling: blob(br#"{"temperature":0.7}"#),
                max_output_tokens: Some(128),
            },
        )))
        .await
        .expect("plan 0");
        let completed = ChatMessage {
            role: ChatRole::Assistant,
            content: Some("Done.".to_owned()),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        };
        sink.submit(record(TrajectoryEvent::ModelCallCompleted(
            ModelCallCompletedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(0),
                message: message_blob(&completed),
                tool_calls: vec![],
                finish: FinishReason::Stop,
                usage: Usage {
                    prompt_tokens: 10,
                    cached_prompt_tokens: 0,
                    completion_tokens: 4,
                },
                record_uuid: uuid::Uuid::new_v4(),
            },
        )))
        .await
        .expect("completed 0");
        sink.submit(record(TrajectoryEvent::Stopped(Box::new(StoppedEvent {
            stop: AgentStopReason::Submitted,
            ledger: AgentTimeLedger::default(),
            counters: AgentCounters::default(),
        }))))
        .await
        .expect("stopped");
        let reference = sink.close().await.expect("close the sink");
        fs::write(
            trial.join("trial.json"),
            serde_json::to_vec(&serde_json::json!({
                "trajectory": { "sha256": reference.sha256, "records": reference.records }
            }))
            .expect("manifest serializes"),
        )
        .expect("write trial.json");

        // The export must not refuse the unrecorded retained seed;
        // it exports the marker plus the reemitted post-compaction history,
        // then the one completed call.
        let summary = export_atif(&run, None).expect("export succeeds");
        assert_eq!(summary.model_calls, 1, "the one completed call");
        let document: Value =
            serde_json::from_slice(&fs::read(&summary.output_path).expect("read the export"))
                .expect("the export parses");
        let steps = document["steps"].as_array().expect("steps");
        let sources: Vec<&str> = steps
            .iter()
            .map(|step| step["source"].as_str().expect("source"))
            .collect();
        assert_eq!(
            sources,
            [
                "system", // the compaction boundary marker
                "system", // the retained seed, reemitted
                "user",   // the handoff, reemitted
                "agent",  // call 0 (completed)
            ],
            "the retained prefix is exported as the boundary's reemission, never duplicated"
        );
        let marker = &steps[0];
        assert_eq!(
            marker["extra"]["context_management"],
            serde_json::json!({"type": "compaction", "boundary": "replace"})
        );
        assert_eq!(
            marker["message"].as_str().expect("marker message"),
            "Performed context summarization and handoff to continue task."
        );
        assert_eq!(document["steps"][3]["llm_call_count"], serde_json::json!(1));
        assert_eq!(
            document["extra"]["aiperf_export"]["omitted"]["context_compactions"],
            serde_json::json!(1)
        );

        // Round-trip: re-importing the exported document rebuilds the
        // post-compaction request window from the reemitted history — the
        // marker's replace rule discards the pre-boundary (empty) context, and
        // call 0's window is exactly the recorded post-compaction history.
        let read_set = discover_imported_agent_read_set(
            &summary.output_path,
            None,
            RecordedAgentSourceFormat::HarborAtif,
            None,
        )
        .expect("discover the exported document");
        let sessions = parse_imported_agent_sessions(&read_set, AtifAggregatedStepPolicy::Refuse)
            .expect("the exported ATIF re-imports");
        assert_eq!(sessions.len(), 1);
        let session = &sessions[0];
        assert_eq!(session.calls.len(), 1, "the one completed call");
        let expected: Vec<Value> = [&system, &handoff]
            .into_iter()
            .map(|message| serde_json::to_value(message).expect("message"))
            .collect();
        let imported: Vec<Value> = session
            .request_messages(0)
            .expect("post-boundary request window")
            .iter()
            .map(|message| serde_json::from_slice(&message.wire).expect("wire"))
            .collect();
        assert_eq!(
            imported, expected,
            "the re-imported window is the recorded post-compaction history"
        );
    }

    /// The malformed-history guard stays: a compaction record whose retained
    /// count exceeds its recorded history is corrupt and refuses the export
    /// whole, even at a before-call-0 boundary where the window is empty.
    #[cfg(unix)]
    #[tokio::test(flavor = "current_thread")]
    async fn export_refuses_a_compaction_retaining_more_than_its_history() {
        use aiperf_core::model::agent::limits::AgentCounters;
        use aiperf_core::model::agent::limits::AgentLimits;
        use aiperf_core::model::agent::limits::AgentTimeLedger;
        use aiperf_core::model::agent::stop::AgentStopReason;
        use aiperf_core::model::agent::trajectory::AgentDefinitionDigest;
        use aiperf_core::model::agent::trajectory::AgentPath;
        use aiperf_core::model::agent::trajectory::CompactionTier;
        use aiperf_core::model::agent::trajectory::CompactionTrigger;
        use aiperf_core::model::agent::trajectory::ModelCallCompletedEvent;
        use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;
        use aiperf_core::model::agent::trajectory::StartedEvent;
        use aiperf_core::model::agent::trajectory::StoppedEvent;
        use aiperf_core::model::agent::trajectory::Usage;
        use aiperf_core::model::exchange::measure::FinishReason;
        use aiperf_core::model::exchange::wire::ChatMessage;
        use aiperf_core::model::exchange::wire::ChatRole;
        use aiperf_engine::kernel::agent::trajectory::TrajectoryStore;
        use std::num::{NonZeroU8, NonZeroU32, NonZeroU64};

        let root = tempfile::tempdir().expect("tempdir");
        let run = root.path().join("run");
        let trial = run
            .join("trials")
            .join("swe")
            .join("task")
            .join("rep-0")
            .join("trial-0");
        fs::create_dir_all(&trial).expect("create trial tree");
        fs::write(
            run.join("plan.json"),
            serde_json::to_vec(&serde_json::json!({
                "schema": "aiperf.eval/1",
                "endpoint_profiles": { "swe": { "model": "m" } },
                "agent": { "kind": "native", "preset": "aiperf-shell-v1",
                    "sampling": { "temperature": 0.7, "max_output_tokens": 128 } }
            }))
            .expect("plan serializes"),
        )
        .expect("write plan.json");
        let store = TrajectoryStore::new();
        let sink = store
            .open(
                &trial,
                aiperf_core::model::agent::spec::TrajectoryMode::Full,
                Default::default(),
                None,
            )
            .await
            .expect("open the sink");
        let blob = |payload: &[u8]| {
            sink.blob(bytes::Bytes::copy_from_slice(payload))
                .expect("blob")
        };
        let message_blob =
            |message: &ChatMessage| blob(&serde_json::to_vec(message).expect("message"));
        let record = |event: TrajectoryEvent| TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: AgentPath::root(),
            at_ns: 0,
            event,
        };
        let user_message = |content: &str| ChatMessage {
            role: ChatRole::User,
            content: Some(content.to_owned()),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        };
        let system = ChatMessage {
            role: ChatRole::System,
            content: Some("Follow the task.".to_owned()),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        };
        let handoff = user_message("Summary: SHORT");
        sink.submit(record(TrajectoryEvent::Started(Box::new(StartedEvent {
            program: AgentDefinitionDigest::new("0".repeat(64)).expect("digest"),
            limits: AgentLimits {
                max_parallel_tool_calls: std::num::NonZeroU8::MIN,
                model_calls: NonZeroU32::new(4).expect("nonzero"),
                tool_calls: None,
                max_tool_calls_per_turn: Some(NonZeroU32::new(32).expect("nonzero")),
                command_timeout_ns: NonZeroU64::new(60_000_000_000).expect("nonzero"),
                tokens: Default::default(),
                context_tokens: None,
                enable_summarize: false,
                proactive_summarization_threshold: None,
                wall_time_ns: None,
                working_time_ns: None,
                history_bytes: Some(NonZeroU32::new(8 * 1024 * 1024).expect("nonzero")),
                max_response_bytes: NonZeroU32::new(8 * 1024 * 1024).expect("nonzero"),
                consecutive_format_errors: Some(NonZeroU8::new(3).expect("nonzero")),
                children: Default::default(),
            },
            parent_call: None,
            session_id: "session-1".to_owned(),
        }))))
        .await
        .expect("started");
        // A retained count beyond the recorded history length is the malformed
        // shape: even at a before-call-0 boundary (empty window), the guard
        // `retained > history.len()` refuses the export whole.
        sink.submit(record(TrajectoryEvent::ContextCompaction(
            aiperf_core::model::agent::trajectory::ContextCompactionEvent {
                call: None,
                trigger: CompactionTrigger::ProactiveThreshold,
                tier: CompactionTier::Summarized,
                retained: 3,
                dropped: 0,
                history: vec![message_blob(&system), message_blob(&handoff)],
                policy_records: vec![],
                usage: Usage::default(),
            },
        )))
        .await
        .expect("malformed compaction");
        sink.submit(record(TrajectoryEvent::ModelCallPlanned(
            ModelCallPlannedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(0),
                appended: vec![],
                policy_records: Vec::new(),
                tools: None,
                sampling: blob(br#"{"temperature":0.7}"#),
                max_output_tokens: Some(128),
            },
        )))
        .await
        .expect("plan 0");
        let completed = ChatMessage {
            role: ChatRole::Assistant,
            content: Some("Done.".to_owned()),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        };
        sink.submit(record(TrajectoryEvent::ModelCallCompleted(
            ModelCallCompletedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(0),
                message: message_blob(&completed),
                tool_calls: vec![],
                finish: FinishReason::Stop,
                usage: Usage {
                    prompt_tokens: 10,
                    cached_prompt_tokens: 0,
                    completion_tokens: 4,
                },
                record_uuid: uuid::Uuid::new_v4(),
            },
        )))
        .await
        .expect("completed 0");
        sink.submit(record(TrajectoryEvent::Stopped(Box::new(StoppedEvent {
            stop: AgentStopReason::Submitted,
            ledger: AgentTimeLedger::default(),
            counters: AgentCounters::default(),
        }))))
        .await
        .expect("stopped");
        let reference = sink.close().await.expect("close the sink");
        fs::write(
            trial.join("trial.json"),
            serde_json::to_vec(&serde_json::json!({
                "trajectory": { "sha256": reference.sha256, "records": reference.records }
            }))
            .expect("manifest serializes"),
        )
        .expect("write trial.json");

        let error = export_atif(&run, None).expect_err("the malformed retention refuses");
        assert!(
            matches!(error, AtifExportError::Corrupt(message) if message.contains("retained prefix")),
            "{error:?}"
        );
        assert!(
            !run.join("exports").join("atif.json").exists(),
            "a refused export writes nothing"
        );
    }

    /// Shared setup for the store-backed export tests: a run directory whose
    /// plan names `model` and whose trial holds a Full trajectory with one
    /// settled, tool-free call (system + user seed, one assistant
    /// completion), left open for the caller to extend and close. `tools0`,
    /// when given, is call 0's recorded tool catalog (a JSON array).
    #[cfg(unix)]
    async fn begin_run(
        root: &Path,
        model: &str,
        tools0: Option<&[u8]>,
    ) -> (
        PathBuf,
        PathBuf,
        std::rc::Rc<aiperf_workloads::agent::trajectory::TrajectorySink>,
        ChatMessage,
    ) {
        use aiperf_core::model::agent::limits::AgentLimits;
        use aiperf_core::model::agent::trajectory::AgentDefinitionDigest;
        use aiperf_core::model::agent::trajectory::AgentPath;
        use aiperf_core::model::agent::trajectory::ModelCallCompletedEvent;
        use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;
        use aiperf_core::model::agent::trajectory::StartedEvent;
        use aiperf_core::model::agent::trajectory::Usage;
        use aiperf_core::model::exchange::measure::FinishReason;
        use aiperf_engine::kernel::agent::trajectory::TrajectoryStore;
        use std::num::{NonZeroU8, NonZeroU32, NonZeroU64};

        let run = root.join("run");
        let trial = run
            .join("trials")
            .join("swe")
            .join("task")
            .join("rep-0")
            .join("trial-0");
        fs::create_dir_all(&trial).expect("create trial tree");
        fs::write(
            run.join("plan.json"),
            serde_json::to_vec(&serde_json::json!({
                "schema": "aiperf.eval/1",
                "endpoint_profiles": { "swe": { "model": model } },
                "agent": { "kind": "native", "preset": "aiperf-shell-v1",
                    "sampling": { "temperature": 0.7, "max_output_tokens": 128 } }
            }))
            .expect("plan serializes"),
        )
        .expect("write plan.json");

        let store = TrajectoryStore::new();
        let sink = store
            .open(
                &trial,
                aiperf_core::model::agent::spec::TrajectoryMode::Full,
                Default::default(),
                None,
            )
            .await
            .expect("open the sink");
        let blob = |payload: &[u8]| {
            sink.blob(bytes::Bytes::copy_from_slice(payload))
                .expect("blob")
        };
        let record = |event: TrajectoryEvent| TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: AgentPath::root(),
            at_ns: 0,
            event,
        };
        let message_blob =
            |message: &ChatMessage| blob(&serde_json::to_vec(message).expect("message"));
        let system = ChatMessage {
            role: ChatRole::System,
            content: Some("Follow the task.".to_owned()),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        };
        let user = ChatMessage {
            role: ChatRole::User,
            content: Some("Fix it.".to_owned()),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        };
        sink.submit(record(TrajectoryEvent::Started(Box::new(StartedEvent {
            program: AgentDefinitionDigest::new("0".repeat(64)).expect("digest"),
            limits: AgentLimits {
                max_parallel_tool_calls: std::num::NonZeroU8::MIN,
                model_calls: NonZeroU32::new(4).expect("nonzero"),
                tool_calls: None,
                max_tool_calls_per_turn: Some(NonZeroU32::new(32).expect("nonzero")),
                command_timeout_ns: NonZeroU64::new(60_000_000_000).expect("nonzero"),
                tokens: Default::default(),
                context_tokens: None,
                enable_summarize: false,
                proactive_summarization_threshold: None,
                wall_time_ns: None,
                working_time_ns: None,
                history_bytes: Some(NonZeroU32::new(8 * 1024 * 1024).expect("nonzero")),
                max_response_bytes: NonZeroU32::new(8 * 1024 * 1024).expect("nonzero"),
                consecutive_format_errors: Some(NonZeroU8::new(3).expect("nonzero")),
                children: Default::default(),
            },
            parent_call: None,
            session_id: "session-1".to_owned(),
        }))))
        .await
        .expect("started");
        let assistant0 = ChatMessage {
            role: ChatRole::Assistant,
            content: Some("Working on it.".to_owned()),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        };
        sink.submit(record(TrajectoryEvent::ModelCallPlanned(
            ModelCallPlannedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(0),
                appended: vec![message_blob(&system), message_blob(&user)],
                policy_records: Vec::new(),
                tools: tools0.map(blob),
                sampling: blob(br#"{"temperature":0.7}"#),
                max_output_tokens: Some(128),
            },
        )))
        .await
        .expect("plan 0");
        sink.submit(record(TrajectoryEvent::ModelCallCompleted(
            ModelCallCompletedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(0),
                message: message_blob(&assistant0),
                tool_calls: vec![],
                finish: FinishReason::Stop,
                usage: Usage {
                    prompt_tokens: 10,
                    cached_prompt_tokens: 1,
                    completion_tokens: 4,
                },
                // A fixed identity: the pinned pre-gate golden digests the
                // trajectory bytes, so the fixture must be deterministic.
                record_uuid: uuid::Uuid::parse_str("00000000-0000-0000-0000-0000000000b1")
                    .expect("fixture uuid"),
            },
        )))
        .await
        .expect("completed 0");
        (run, trial, sink, assistant0)
    }

    /// Close the sink and write the trial manifest binding.
    #[cfg(unix)]
    async fn finish_run(
        trial: &Path,
        sink: std::rc::Rc<aiperf_workloads::agent::trajectory::TrajectorySink>,
    ) {
        let reference = sink.close().await.expect("close the sink");
        fs::write(
            trial.join("trial.json"),
            serde_json::to_vec(&serde_json::json!({
                "trajectory": { "sha256": reference.sha256, "records": reference.records }
            }))
            .expect("manifest serializes"),
        )
        .expect("write trial.json");
    }

    /// A planned final call with no settlement record exports with its
    /// recorded request window still proven, the omission labelled, and the
    /// terminal state "missing".
    #[cfg(unix)]
    #[tokio::test]
    async fn export_proves_and_labels_the_unsettled_tail() {
        use aiperf_core::model::agent::trajectory::AgentPath;
        use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;

        let root = tempfile::tempdir().expect("temporary directory");
        let (run, trial, sink, assistant0) = begin_run(root.path(), "swe-model", None).await;
        let record = |event: TrajectoryEvent| TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: AgentPath::root(),
            at_ns: 0,
            event,
        };
        let assistant_blob = sink
            .blob(bytes::Bytes::from(
                serde_json::to_vec(&assistant0).expect("message"),
            ))
            .expect("blob");
        sink.submit(record(TrajectoryEvent::ModelCallPlanned(
            ModelCallPlannedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(1),
                appended: vec![assistant_blob],
                policy_records: Vec::new(),
                tools: None,
                sampling: sink
                    .blob(bytes::Bytes::from_static(br#"{"temperature":0.7}"#))
                    .expect("blob"),
                max_output_tokens: Some(128),
            },
        )))
        .await
        .expect("plan 1");
        finish_run(&trial, sink).await;

        let summary = export_atif(&run, None).expect("export succeeds");
        assert_eq!(summary.model_calls, 1, "only the settled call projects");
        assert_eq!(summary.steps, 3, "two seeds + one call step");
        let document: Value =
            serde_json::from_slice(&fs::read(summary.output_path).expect("read the export"))
                .expect("the export parses");
        let export = &document["extra"]["aiperf_export"];
        assert_eq!(
            export["omitted"]["no_settlement_record_calls"],
            serde_json::json!(1)
        );
        assert_eq!(export["terminal"], serde_json::json!("missing"));
        assert_eq!(export["exceeds_import_budgets"], serde_json::json!([]));
    }

    /// The unsettled tail's recorded request window is proven like any other:
    /// an appended message that disagrees with the completed call's recorded
    /// answer refuses the export.
    #[cfg(unix)]
    #[tokio::test]
    async fn export_refuses_a_tampered_unsettled_window() {
        use aiperf_core::model::agent::trajectory::AgentPath;
        use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;

        let root = tempfile::tempdir().expect("temporary directory");
        let (run, trial, sink, assistant0) = begin_run(root.path(), "swe-model", None).await;
        let record = |event: TrajectoryEvent| TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: AgentPath::root(),
            at_ns: 0,
            event,
        };
        let tampered = ChatMessage {
            content: Some("a different answer".to_owned()),
            ..assistant0
        };
        let tampered_blob = sink
            .blob(bytes::Bytes::from(
                serde_json::to_vec(&tampered).expect("message"),
            ))
            .expect("blob");
        sink.submit(record(TrajectoryEvent::ModelCallPlanned(
            ModelCallPlannedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(1),
                appended: vec![tampered_blob],
                policy_records: Vec::new(),
                tools: None,
                sampling: sink
                    .blob(bytes::Bytes::from_static(br#"{"temperature":0.7}"#))
                    .expect("blob"),
                max_output_tokens: Some(128),
            },
        )))
        .await
        .expect("plan 1");
        finish_run(&trial, sink).await;

        let error = export_atif(&run, None).expect_err("the tampered window refuses");
        assert!(
            matches!(error, AtifExportError::Corrupt(message) if message.contains("diverges")),
            "{error:?}"
        );
        assert!(
            !run.join("exports").join("atif.json").exists(),
            "a refused export writes nothing"
        );
    }

    /// A format-error turn followed by a successful call exports: the
    /// feedback observation the model read on the follow-up call reconstructs
    /// as a labelled user step, the rejected assistant assembly stays out of
    /// the exported history, and the follow-up call's window-identity proof
    /// passes against the recorded request window.
    #[cfg(unix)]
    #[tokio::test]
    async fn export_reconstructs_format_error_feedback() {
        use aiperf_core::model::agent::stop::AgentStopReason;
        use aiperf_core::model::agent::trajectory::AgentPath;
        use aiperf_core::model::agent::trajectory::FormatErrorEvent;
        use aiperf_core::model::agent::trajectory::FormatErrorKind;
        use aiperf_core::model::agent::trajectory::ModelCallCompletedEvent;
        use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;
        use aiperf_core::model::agent::trajectory::StoppedEvent;
        use aiperf_core::model::agent::trajectory::Usage;
        use aiperf_core::model::exchange::measure::FinishReason;
        use aiperf_core::model::exchange::wire::ChatRole;

        let root = tempfile::tempdir().expect("temporary directory");
        let (run, trial, sink, assistant0) = begin_run(root.path(), "swe-model", None).await;
        let record = |event: TrajectoryEvent| TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: AgentPath::root(),
            at_ns: 0,
            event,
        };
        let blob = |payload: &[u8]| {
            sink.blob(bytes::Bytes::copy_from_slice(payload))
                .expect("blob")
        };
        let message_blob =
            |message: &ChatMessage| blob(&serde_json::to_vec(message).expect("message"));

        // Call 1: planned with call 0's growth, then rejected — the response
        // carried no valid tool call. The record retains the rejected
        // assembly; the history gets only the feedback observation.
        sink.submit(record(TrajectoryEvent::ModelCallPlanned(
            ModelCallPlannedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(1),
                appended: vec![message_blob(&assistant0)],
                policy_records: Vec::new(),
                tools: None,
                sampling: blob(br#"{"temperature":0.7}"#),
                max_output_tokens: Some(128),
            },
        )))
        .await
        .expect("plan 1");
        let rejected = ChatMessage {
            role: ChatRole::Assistant,
            content: Some("let me think out loud".to_owned()),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        };
        sink.submit(record(TrajectoryEvent::FormatError(FormatErrorEvent {
            call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(1),
            kind: FormatErrorKind::NoToolCall,
            usage: Usage {
                prompt_tokens: 12,
                cached_prompt_tokens: 1,
                completion_tokens: 4,
            },
            message: Some(message_blob(&rejected)),
            tool_calls: Vec::new(),
            finish: Some(FinishReason::Stop),
            record_uuid: Some(
                uuid::Uuid::parse_str("00000000-0000-0000-0000-0000000000b2")
                    .expect("fixture uuid"),
            ),
        })))
        .await
        .expect("format error");

        // Call 2: the runner appended the feedback observation (and nothing
        // else) after the rejection, so the plan records exactly it; the
        // call then completes.
        let feedback = ChatMessage {
            role: ChatRole::User,
            content: Some(
                "Previous response had format errors:\n\
                 ERROR: the response contained no valid tool call; every response \
                 must call at least one of the available tools (bash, bash_poll, \
                 submit) with arguments that are a JSON object valid against that \
                 tool's schema.\n\n\
                 Please fix these issues and provide a proper response."
                    .to_owned(),
            ),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        };
        let assistant2 = ChatMessage {
            role: ChatRole::Assistant,
            content: Some("Done.".to_owned()),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        };
        sink.submit(record(TrajectoryEvent::ModelCallPlanned(
            ModelCallPlannedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(2),
                appended: vec![message_blob(&feedback)],
                policy_records: Vec::new(),
                tools: None,
                sampling: blob(br#"{"temperature":0.7}"#),
                max_output_tokens: Some(128),
            },
        )))
        .await
        .expect("plan 2");
        sink.submit(record(TrajectoryEvent::ModelCallCompleted(
            ModelCallCompletedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(2),
                message: message_blob(&assistant2),
                tool_calls: vec![],
                finish: FinishReason::Stop,
                usage: Usage {
                    prompt_tokens: 14,
                    cached_prompt_tokens: 1,
                    completion_tokens: 4,
                },
                record_uuid: uuid::Uuid::parse_str("00000000-0000-0000-0000-0000000000b3")
                    .expect("fixture uuid"),
            },
        )))
        .await
        .expect("completed 2");
        sink.submit(record(TrajectoryEvent::Stopped(Box::new(StoppedEvent {
            stop: AgentStopReason::Submitted,
            ledger: Default::default(),
            counters: Default::default(),
        }))))
        .await
        .expect("stopped");
        finish_run(&trial, sink).await;

        let summary = export_atif(&run, None).expect(
            "the export succeeds: the follow-up call's recorded window proves \
             against the reconstructed steps",
        );
        assert_eq!(summary.model_calls, 2, "the two completed calls");
        assert_eq!(
            summary.steps, 5,
            "two seeds + one agent step + the feedback user step + one agent step"
        );
        let document: Value =
            serde_json::from_slice(&fs::read(summary.output_path).expect("read the export"))
                .expect("the export parses");
        let steps = document["steps"].as_array().expect("steps");
        let sources: Vec<&str> = steps
            .iter()
            .map(|step| step["source"].as_str().expect("source"))
            .collect();
        assert_eq!(sources, ["system", "user", "agent", "user", "agent"]);
        // The feedback step is the user message the model read on the
        // follow-up call, labelled with the format-error kind.
        assert_eq!(
            steps[3]["message"],
            serde_json::json!(feedback.content.expect("feedback content"))
        );
        assert_eq!(
            steps[3]["extra"]["aiperf_format_feedback"],
            serde_json::json!("no_tool_call")
        );
        assert!(
            steps[3].get("llm_call_count").is_none(),
            "a feedback step is not a model call"
        );
        // The rejected assistant assembly never entered the history, so it
        // never exports.
        assert!(
            steps
                .iter()
                .all(|step| step["message"].as_str() != Some("let me think out loud")),
            "the rejected assembly is absent from the exported history"
        );
        let omitted = &document["extra"]["aiperf_export"]["omitted"];
        assert_eq!(omitted["format_error_calls"], serde_json::json!(1));
        assert_eq!(omitted["failed_calls"], serde_json::json!(0));
        assert_eq!(omitted["no_settlement_record_calls"], serde_json::json!(0));
    }

    /// An empty-wait turn followed by a successful call exports: the wait
    /// observation the model read on the follow-up call reconstructs as a
    /// labelled user step, the empty assistant assembly stays out of the
    /// exported history, and the follow-up call's window-identity proof
    /// passes against the recorded request window.
    #[cfg(unix)]
    #[tokio::test]
    async fn export_reconstructs_the_wait_turn_observation() {
        use aiperf_core::model::agent::stop::AgentStopReason;
        use aiperf_core::model::agent::trajectory::AgentPath;
        use aiperf_core::model::agent::trajectory::ModelCallCompletedEvent;
        use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;
        use aiperf_core::model::agent::trajectory::StoppedEvent;
        use aiperf_core::model::agent::trajectory::Usage;
        use aiperf_core::model::exchange::measure::FinishReason;
        use aiperf_core::model::exchange::wire::ChatRole;

        let root = tempfile::tempdir().expect("temporary directory");
        let (run, trial, sink, assistant0) = begin_run(root.path(), "swe-model", None).await;
        let record = |event: TrajectoryEvent| TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: AgentPath::root(),
            at_ns: 0,
            event,
        };
        let blob = |payload: &[u8]| {
            sink.blob(bytes::Bytes::copy_from_slice(payload))
                .expect("blob")
        };
        let message_blob =
            |message: &ChatMessage| blob(&serde_json::to_vec(message).expect("message"));

        // Call 1: planned with call 0's growth, then settles with an empty,
        // tool-call-less completion — the shell presets' legal no-op wait.
        // The record retains the empty assembly; the history gets only the
        // wait observation.
        sink.submit(record(TrajectoryEvent::ModelCallPlanned(
            ModelCallPlannedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(1),
                appended: vec![message_blob(&assistant0)],
                policy_records: Vec::new(),
                tools: None,
                sampling: blob(br#"{"temperature":0.7}"#),
                max_output_tokens: Some(128),
            },
        )))
        .await
        .expect("plan 1");
        let empty = ChatMessage {
            role: ChatRole::Assistant,
            content: Some(String::new()),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        };
        sink.submit(record(TrajectoryEvent::ModelCallCompleted(
            ModelCallCompletedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(1),
                message: message_blob(&empty),
                tool_calls: vec![],
                finish: FinishReason::Stop,
                usage: Usage {
                    prompt_tokens: 12,
                    cached_prompt_tokens: 1,
                    completion_tokens: 4,
                },
                record_uuid: uuid::Uuid::parse_str("00000000-0000-0000-0000-0000000000c2")
                    .expect("fixture uuid"),
            },
        )))
        .await
        .expect("completed 1");

        // Call 2: the runner appended the wait observation (and nothing
        // else) after the empty completion, so the plan records exactly it;
        // the call then completes.
        let wait = ChatMessage {
            role: ChatRole::User,
            content: Some(
                "No command ran: the response contained no tool call, which is accepted as a \
                 no-op wait. Use bash_poll to observe a still-running command, bash to run a \
                 new command, or submit when the change is complete. Each response spends one \
                 model call from the session's budget."
                    .to_owned(),
            ),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        };
        let assistant2 = ChatMessage {
            role: ChatRole::Assistant,
            content: Some("Done.".to_owned()),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        };
        sink.submit(record(TrajectoryEvent::ModelCallPlanned(
            ModelCallPlannedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(2),
                appended: vec![message_blob(&wait)],
                policy_records: Vec::new(),
                tools: None,
                sampling: blob(br#"{"temperature":0.7}"#),
                max_output_tokens: Some(128),
            },
        )))
        .await
        .expect("plan 2");
        sink.submit(record(TrajectoryEvent::ModelCallCompleted(
            ModelCallCompletedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(2),
                message: message_blob(&assistant2),
                tool_calls: vec![],
                finish: FinishReason::Stop,
                usage: Usage {
                    prompt_tokens: 14,
                    cached_prompt_tokens: 1,
                    completion_tokens: 4,
                },
                record_uuid: uuid::Uuid::parse_str("00000000-0000-0000-0000-0000000000c3")
                    .expect("fixture uuid"),
            },
        )))
        .await
        .expect("completed 2");
        sink.submit(record(TrajectoryEvent::Stopped(Box::new(StoppedEvent {
            stop: AgentStopReason::Submitted,
            ledger: Default::default(),
            counters: Default::default(),
        }))))
        .await
        .expect("stopped");
        finish_run(&trial, sink).await;

        let summary = export_atif(&run, None).expect(
            "the export succeeds: the follow-up call's recorded window proves \
             against the reconstructed steps",
        );
        assert_eq!(summary.model_calls, 2, "the two non-wait completed calls");
        assert_eq!(
            summary.steps, 5,
            "two seeds + one agent step + the wait user step + one agent step"
        );
        let document: Value =
            serde_json::from_slice(&fs::read(summary.output_path).expect("read the export"))
                .expect("the export parses");
        let steps = document["steps"].as_array().expect("steps");
        let sources: Vec<&str> = steps
            .iter()
            .map(|step| step["source"].as_str().expect("source"))
            .collect();
        assert_eq!(sources, ["system", "user", "agent", "user", "agent"]);
        // The wait step is the user message the model read on the follow-up
        // call, labelled as the no-op wait turn's observation.
        assert_eq!(
            steps[3]["message"],
            serde_json::json!(wait.content.expect("wait content"))
        );
        assert_eq!(
            steps[3]["extra"]["aiperf_wait"],
            serde_json::json!("empty_completion")
        );
        assert!(
            steps[3].get("llm_call_count").is_none(),
            "a wait step is not a model call"
        );
        // The wait turn's empty assembly never entered the history: it
        // exports no agent step, and its usage stays out of the totals (the
        // omission is labelled).
        assert_eq!(steps[2]["message"], serde_json::json!("Working on it."));
        assert_eq!(steps[4]["message"], serde_json::json!("Done."));
        assert_eq!(
            document["final_metrics"]["total_prompt_tokens"],
            serde_json::json!(24),
            "calls 0 and 2 only: the wait turn's usage is disclosed, not totalled"
        );
        let omitted = &document["extra"]["aiperf_export"]["omitted"];
        assert_eq!(omitted["wait_turn_calls"], serde_json::json!(1));
        assert_eq!(omitted["format_error_calls"], serde_json::json!(0));
        assert_eq!(omitted["failed_calls"], serde_json::json!(0));
        assert_eq!(omitted["no_settlement_record_calls"], serde_json::json!(0));
    }

    /// An over-budget model name is written and labelled, never refused or
    /// truncated.
    #[cfg(unix)]
    #[tokio::test]
    async fn export_labels_an_over_budget_model_name() {
        use aiperf_core::model::agent::stop::AgentStopReason;
        use aiperf_core::model::agent::trajectory::AgentPath;
        use aiperf_core::model::agent::trajectory::StoppedEvent;

        let long_name = "m".repeat(300);
        let root = tempfile::tempdir().expect("temporary directory");
        let (run, trial, sink, _) = begin_run(root.path(), &long_name, None).await;
        sink.submit(TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: AgentPath::root(),
            at_ns: 0,
            event: TrajectoryEvent::Stopped(Box::new(StoppedEvent {
                stop: AgentStopReason::Submitted,
                ledger: Default::default(),
                counters: Default::default(),
            })),
        })
        .await
        .expect("stopped");
        finish_run(&trial, sink).await;

        let summary = export_atif(&run, None).expect("export succeeds");
        let document: Value =
            serde_json::from_slice(&fs::read(summary.output_path).expect("read the export"))
                .expect("the export parses");
        assert_eq!(
            document["extra"]["aiperf_export"]["exceeds_import_budgets"],
            serde_json::json!(["model_name"])
        );
        assert_eq!(
            document["agent"]["model_name"],
            serde_json::json!(long_name),
            "the name is written untruncated"
        );
    }

    /// A declared tool call whose header name disagrees with the recorded
    /// assistant message's wire name is a corrupt log: the export refuses.
    #[cfg(unix)]
    #[tokio::test]
    async fn export_refuses_a_header_name_disagreeing_with_the_message() {
        use aiperf_core::model::agent::trajectory::AgentPath;
        use aiperf_core::model::agent::trajectory::ModelCallCompletedEvent;
        use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;
        use aiperf_core::model::agent::trajectory::ToolCallHeader;
        use aiperf_core::model::exchange::measure::FinishReason;
        use aiperf_core::model::exchange::wire::ToolCallFunction;
        use aiperf_core::model::exchange::wire::ToolCallId;
        use aiperf_core::model::exchange::wire::ToolCallWire;

        let root = tempfile::tempdir().expect("temporary directory");
        let (run, trial, sink, assistant0) = begin_run(root.path(), "swe-model", None).await;
        let record = |event: TrajectoryEvent| TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: AgentPath::root(),
            at_ns: 0,
            event,
        };
        let blob = |payload: &[u8]| {
            sink.blob(bytes::Bytes::copy_from_slice(payload))
                .expect("blob")
        };
        let assistant1 = ChatMessage {
            role: ChatRole::Assistant,
            content: Some("second".to_owned()),
            tool_calls: vec![ToolCallWire {
                id: ToolCallId::new("call_x").expect("id"),
                kind: aiperf_core::model::exchange::wire::ToolCallKind::Function,
                function: ToolCallFunction {
                    name: "python".to_owned(),
                    arguments: "{}".to_owned(),
                },
            }],
            tool_call_id: None,
            reasoning: None,
        };
        sink.submit(record(TrajectoryEvent::ModelCallPlanned(
            ModelCallPlannedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(1),
                appended: vec![blob(&serde_json::to_vec(&assistant0).expect("message"))],
                policy_records: Vec::new(),
                tools: None,
                sampling: blob(br#"{"temperature":0.7}"#),
                max_output_tokens: Some(128),
            },
        )))
        .await
        .expect("plan 1");
        sink.submit(record(TrajectoryEvent::ModelCallCompleted(
            ModelCallCompletedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(1),
                message: blob(&serde_json::to_vec(&assistant1).expect("message")),
                tool_calls: vec![ToolCallHeader {
                    call_id: ToolCallId::new("call_x").expect("id"),
                    name: "bash".to_owned(),
                    args: blob(b"{}"),
                }],
                finish: FinishReason::ToolCalls,
                usage: aiperf_core::model::agent::trajectory::Usage {
                    prompt_tokens: 12,
                    cached_prompt_tokens: 1,
                    completion_tokens: 4,
                },
                record_uuid: uuid::Uuid::new_v4(),
            },
        )))
        .await
        .expect("completed 1");
        finish_run(&trial, sink).await;

        let error = export_atif(&run, None).expect_err("the name mismatch refuses");
        assert!(
            matches!(error, AtifExportError::Corrupt(message) if message.contains("name")),
            "{error:?}"
        );
        assert!(
            !run.join("exports").join("atif.json").exists(),
            "a refused export writes nothing"
        );
    }

    /// Two declared calls recorded with their headers in the opposite order
    /// export in the message's order (the order the model emitted them).
    #[cfg(unix)]
    #[tokio::test]
    async fn export_orders_tool_calls_as_the_message_does() {
        use aiperf_core::model::agent::trajectory::AgentPath;
        use aiperf_core::model::agent::trajectory::ModelCallCompletedEvent;
        use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;
        use aiperf_core::model::agent::trajectory::ToolCallHeader;
        use aiperf_core::model::exchange::measure::FinishReason;
        use aiperf_core::model::exchange::wire::ToolCallFunction;
        use aiperf_core::model::exchange::wire::ToolCallId;
        use aiperf_core::model::exchange::wire::ToolCallWire;

        let root = tempfile::tempdir().expect("temporary directory");
        let (run, trial, sink, assistant0) = begin_run(root.path(), "swe-model", None).await;
        let record = |event: TrajectoryEvent| TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: AgentPath::root(),
            at_ns: 0,
            event,
        };
        let blob = |payload: &[u8]| {
            sink.blob(bytes::Bytes::copy_from_slice(payload))
                .expect("blob")
        };
        let wire_call = |id: &str, args: &str| ToolCallWire {
            id: ToolCallId::new(id).expect("id"),
            kind: aiperf_core::model::exchange::wire::ToolCallKind::Function,
            function: ToolCallFunction {
                name: "bash".to_owned(),
                arguments: args.to_owned(),
            },
        };
        let assistant1 = ChatMessage {
            role: ChatRole::Assistant,
            content: Some("second".to_owned()),
            tool_calls: vec![
                wire_call("call_a", "{\"command\":\"a\"}"),
                wire_call("call_b", "{\"command\":\"b\"}"),
            ],
            tool_call_id: None,
            reasoning: None,
        };
        sink.submit(record(TrajectoryEvent::ModelCallPlanned(
            ModelCallPlannedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(1),
                appended: vec![blob(&serde_json::to_vec(&assistant0).expect("message"))],
                policy_records: Vec::new(),
                tools: None,
                sampling: blob(br#"{"temperature":0.7}"#),
                max_output_tokens: Some(128),
            },
        )))
        .await
        .expect("plan 1");
        // The headers are recorded in the reverse of the message's order.
        sink.submit(record(TrajectoryEvent::ModelCallCompleted(
            ModelCallCompletedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(1),
                message: blob(&serde_json::to_vec(&assistant1).expect("message")),
                tool_calls: vec![
                    ToolCallHeader {
                        call_id: ToolCallId::new("call_b").expect("id"),
                        name: "bash".to_owned(),
                        args: blob(b"{\"command\":\"b\"}"),
                    },
                    ToolCallHeader {
                        call_id: ToolCallId::new("call_a").expect("id"),
                        name: "bash".to_owned(),
                        args: blob(b"{\"command\":\"a\"}"),
                    },
                ],
                finish: FinishReason::ToolCalls,
                usage: aiperf_core::model::agent::trajectory::Usage {
                    prompt_tokens: 12,
                    cached_prompt_tokens: 1,
                    completion_tokens: 4,
                },
                record_uuid: uuid::Uuid::new_v4(),
            },
        )))
        .await
        .expect("completed 1");
        finish_run(&trial, sink).await;

        let summary = export_atif(&run, None).expect("export succeeds");
        let document: Value =
            serde_json::from_slice(&fs::read(summary.output_path).expect("read the export"))
                .expect("the export parses");
        let ids: Vec<&str> = document["steps"][3]["tool_calls"]
            .as_array()
            .expect("tool calls")
            .iter()
            .map(|call| call["tool_call_id"].as_str().expect("id"))
            .collect();
        assert_eq!(
            ids,
            ["call_a", "call_b"],
            "the message's order, not the headers'"
        );
    }

    /// A duplicated header collapses in the id set; the count check refuses
    /// it.
    #[cfg(unix)]
    #[tokio::test]
    async fn export_refuses_a_duplicated_header_id() {
        use aiperf_core::model::agent::trajectory::AgentPath;
        use aiperf_core::model::agent::trajectory::ModelCallCompletedEvent;
        use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;
        use aiperf_core::model::agent::trajectory::ToolCallHeader;
        use aiperf_core::model::exchange::measure::FinishReason;
        use aiperf_core::model::exchange::wire::ToolCallFunction;
        use aiperf_core::model::exchange::wire::ToolCallId;
        use aiperf_core::model::exchange::wire::ToolCallWire;

        let root = tempfile::tempdir().expect("temporary directory");
        let (run, trial, sink, assistant0) = begin_run(root.path(), "swe-model", None).await;
        let record = |event: TrajectoryEvent| TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: AgentPath::root(),
            at_ns: 0,
            event,
        };
        let blob = |payload: &[u8]| {
            sink.blob(bytes::Bytes::copy_from_slice(payload))
                .expect("blob")
        };
        let assistant1 = ChatMessage {
            role: ChatRole::Assistant,
            content: Some("second".to_owned()),
            tool_calls: vec![ToolCallWire {
                id: ToolCallId::new("call_x").expect("id"),
                kind: aiperf_core::model::exchange::wire::ToolCallKind::Function,
                function: ToolCallFunction {
                    name: "bash".to_owned(),
                    arguments: "{}".to_owned(),
                },
            }],
            tool_call_id: None,
            reasoning: None,
        };
        sink.submit(record(TrajectoryEvent::ModelCallPlanned(
            ModelCallPlannedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(1),
                appended: vec![blob(&serde_json::to_vec(&assistant0).expect("message"))],
                policy_records: Vec::new(),
                tools: None,
                sampling: blob(br#"{"temperature":0.7}"#),
                max_output_tokens: Some(128),
            },
        )))
        .await
        .expect("plan 1");
        // Two headers for one id, one wire call: sets agree, counts do not.
        sink.submit(record(TrajectoryEvent::ModelCallCompleted(
            ModelCallCompletedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(1),
                message: blob(&serde_json::to_vec(&assistant1).expect("message")),
                tool_calls: vec![
                    ToolCallHeader {
                        call_id: ToolCallId::new("call_x").expect("id"),
                        name: "bash".to_owned(),
                        args: blob(b"{}"),
                    },
                    ToolCallHeader {
                        call_id: ToolCallId::new("call_x").expect("id"),
                        name: "bash".to_owned(),
                        args: blob(b"{}"),
                    },
                ],
                finish: FinishReason::ToolCalls,
                usage: aiperf_core::model::agent::trajectory::Usage {
                    prompt_tokens: 12,
                    cached_prompt_tokens: 1,
                    completion_tokens: 4,
                },
                record_uuid: uuid::Uuid::new_v4(),
            },
        )))
        .await
        .expect("completed 1");
        finish_run(&trial, sink).await;

        let error = export_atif(&run, None).expect_err("the duplicated header refuses");
        assert!(
            matches!(error, AtifExportError::Corrupt(message) if message.contains("disagree")),
            "{error:?}"
        );
    }

    /// A plan carrying no tool catalog after one plan recorded one is a
    /// corrupt log: the runner records a catalog on every plan.
    #[cfg(unix)]
    #[tokio::test]
    async fn export_refuses_a_plan_without_a_catalog_after_one_with() {
        use aiperf_core::model::agent::trajectory::AgentPath;
        use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;

        let catalog = br#"[{"type":"function","function":{"name":"bash","parameters":{}}}]"#;
        let root = tempfile::tempdir().expect("temporary directory");
        let (run, trial, sink, assistant0) =
            begin_run(root.path(), "swe-model", Some(catalog)).await;
        sink.submit(TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: AgentPath::root(),
            at_ns: 0,
            event: TrajectoryEvent::ModelCallPlanned(ModelCallPlannedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(1),
                appended: vec![
                    sink.blob(bytes::Bytes::from(
                        serde_json::to_vec(&assistant0).expect("message"),
                    ))
                    .expect("blob"),
                ],
                policy_records: Vec::new(),
                tools: None,
                sampling: sink
                    .blob(bytes::Bytes::from_static(br#"{"temperature":0.7}"#))
                    .expect("blob"),
                max_output_tokens: Some(128),
            }),
        })
        .await
        .expect("plan 1");
        finish_run(&trial, sink).await;

        let error = export_atif(&run, None).expect_err("the missing catalog refuses");
        assert!(
            matches!(error, AtifExportError::Corrupt(message) if message.contains("tool catalog")),
            "{error:?}"
        );
    }

    // -----------------------------------------------------------------
    // The run-clock gate.
    // -----------------------------------------------------------------

    /// The anchor the timed fixtures persist: UTC 2023-11-14T22:13:20Z paired
    /// with monotonic zero, so a record's `at_ns` adds directly onto the
    /// stamp (a 1 ms `started` anchor stamps `...20.001Z`).
    #[cfg(unix)]
    fn clock_member(domain: &str, anchored: bool) -> Value {
        if anchored {
            serde_json::json!({
                "domain": domain,
                "utc_anchor": {
                    "utc_ns": 1_700_000_000_000_000_000_i64,
                    "monotonic_ns": 0,
                    "uncertainty_ns": 500,
                }
            })
        } else {
            serde_json::json!({ "domain": domain })
        }
    }

    /// The timed fixture's shape knobs beyond the clock member and records
    /// rows.
    #[cfg(unix)]
    struct TimedRunNoise {
        /// Also record a settlement-written first-token marker whose stamp is
        /// deliberately irrelevant to the anchored sequence (the gate must
        /// never read it), plus a delegated child session's records on a
        /// non-root path (the gate must never stamp from them).
        noise: bool,
        /// Whether the declared tool's completion is recorded (`false`: the
        /// tool was in flight when the log ended, so no duration exists).
        tool_completes: bool,
    }

    #[cfg(unix)]
    impl TimedRunNoise {
        /// The plain fixture: no noise records, the tool completes.
        fn quiet() -> Self {
            Self {
                noise: false,
                tool_completes: true,
            }
        }
    }

    /// A run directory whose one trial carries a Full trajectory with
    /// explicit anchors (started at 1 ms, call 0 planned at 6 ms, its tool
    /// completed with a 2.5 ms duration) and a fixed record uuid, the
    /// trial manifest's `clock` member set verbatim, and `records_rows`
    /// (when any) written as the trial's `records.jsonl`.
    #[cfg(unix)]
    async fn timed_run(
        root: &Path,
        clock: Value,
        records_rows: &[Value],
        started_at_ns: i64,
        planned_at_ns: i64,
        noise: TimedRunNoise,
    ) -> PathBuf {
        use aiperf_core::model::agent::limits::AgentLimits;
        use aiperf_core::model::agent::stop::AgentStopReason;
        use aiperf_core::model::agent::trajectory::AgentDefinitionDigest;
        use aiperf_core::model::agent::trajectory::AgentPath;
        use aiperf_core::model::agent::trajectory::ModelCallCompletedEvent;
        use aiperf_core::model::agent::trajectory::ModelCallFirstTokenEvent;
        use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;
        use aiperf_core::model::agent::trajectory::StartedEvent;
        use aiperf_core::model::agent::trajectory::StoppedEvent;
        use aiperf_core::model::agent::trajectory::ToolCallCompletedEvent;
        use aiperf_core::model::agent::trajectory::ToolCallHeader;
        use aiperf_core::model::agent::trajectory::ToolCallPlannedEvent;
        use aiperf_core::model::agent::trajectory::Usage;
        use aiperf_core::model::exchange::measure::FinishReason;
        use aiperf_core::model::exchange::wire::ChatMessage;
        use aiperf_core::model::exchange::wire::ChatRole;
        use aiperf_core::model::exchange::wire::ToolCallFunction;
        use aiperf_core::model::exchange::wire::ToolCallId;
        use aiperf_core::model::exchange::wire::ToolCallWire;
        use aiperf_engine::kernel::agent::trajectory::TrajectoryStore;
        use std::num::{NonZeroU8, NonZeroU32, NonZeroU64};

        let run = root.join("run");
        let trial = run
            .join("trials")
            .join("swe")
            .join("task")
            .join("rep-0")
            .join("trial-0");
        fs::create_dir_all(&trial).expect("create trial tree");
        fs::write(
            run.join("plan.json"),
            serde_json::to_vec(&serde_json::json!({
                "schema": "aiperf.eval/1",
                "endpoint_profiles": { "swe": { "model": "swe-model" } },
                "agent": { "kind": "native", "preset": "aiperf-shell-v1",
                    "sampling": { "temperature": 0.7, "max_output_tokens": 128 } }
            }))
            .expect("plan serializes"),
        )
        .expect("write plan.json");

        let store = TrajectoryStore::new();
        let sink = store
            .open(
                &trial,
                aiperf_core::model::agent::spec::TrajectoryMode::Full,
                Default::default(),
                None,
            )
            .await
            .expect("open the sink");
        let blob = |payload: &[u8]| {
            sink.blob(bytes::Bytes::copy_from_slice(payload))
                .expect("blob")
        };
        let message_blob =
            |message: &ChatMessage| blob(&serde_json::to_vec(message).expect("message"));
        let record_at = |at_ns: i64, event: TrajectoryEvent| TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: AgentPath::root(),
            at_ns,
            event,
        };
        let system = ChatMessage {
            role: ChatRole::System,
            content: Some("Follow the task.".to_owned()),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        };
        let user = ChatMessage {
            role: ChatRole::User,
            content: Some("Fix it.".to_owned()),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        };
        let limits = || AgentLimits {
            max_parallel_tool_calls: std::num::NonZeroU8::MIN,
            model_calls: NonZeroU32::new(4).expect("nonzero"),
            tool_calls: None,
            max_tool_calls_per_turn: Some(NonZeroU32::new(32).expect("nonzero")),
            command_timeout_ns: NonZeroU64::new(60_000_000_000).expect("nonzero"),
            tokens: Default::default(),
            context_tokens: None,
            enable_summarize: false,
            proactive_summarization_threshold: None,
            wall_time_ns: None,
            working_time_ns: None,
            history_bytes: Some(NonZeroU32::new(8 * 1024 * 1024).expect("nonzero")),
            max_response_bytes: NonZeroU32::new(8 * 1024 * 1024).expect("nonzero"),
            consecutive_format_errors: Some(NonZeroU8::new(3).expect("nonzero")),
            children: Default::default(),
        };
        sink.submit(record_at(
            started_at_ns,
            TrajectoryEvent::Started(Box::new(StartedEvent {
                program: AgentDefinitionDigest::new("0".repeat(64)).expect("digest"),
                limits: limits(),
                parent_call: None,
                session_id: "session-1".to_owned(),
            })),
        ))
        .await
        .expect("started");
        let assistant = ChatMessage {
            role: ChatRole::Assistant,
            content: Some("Running it.".to_owned()),
            tool_calls: vec![ToolCallWire {
                id: ToolCallId::new("call_bash_1").expect("id"),
                kind: aiperf_core::model::exchange::wire::ToolCallKind::Function,
                function: ToolCallFunction {
                    name: "bash".to_owned(),
                    arguments: "{\"command\":\"true\"}".to_owned(),
                },
            }],
            tool_call_id: None,
            reasoning: None,
        };
        sink.submit(record_at(
            planned_at_ns,
            TrajectoryEvent::ModelCallPlanned(ModelCallPlannedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(0),
                appended: vec![message_blob(&system), message_blob(&user)],
                policy_records: Vec::new(),
                tools: None,
                sampling: blob(br#"{"temperature":0.7}"#),
                max_output_tokens: Some(128),
            }),
        ))
        .await
        .expect("plan 0");
        sink.submit(record_at(
            planned_at_ns + 3_000_000,
            TrajectoryEvent::ModelCallCompleted(ModelCallCompletedEvent {
                call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(0),
                message: message_blob(&assistant),
                tool_calls: vec![ToolCallHeader {
                    call_id: ToolCallId::new("call_bash_1").expect("id"),
                    name: "bash".to_owned(),
                    args: blob(br#"{"command":"true"}"#),
                }],
                finish: FinishReason::ToolCalls,
                usage: Usage {
                    prompt_tokens: 10,
                    cached_prompt_tokens: 1,
                    completion_tokens: 4,
                },
                record_uuid: uuid::Uuid::from_u128(42),
            }),
        ))
        .await
        .expect("completed 0");
        sink.submit(record_at(
            planned_at_ns + 3_000_000,
            TrajectoryEvent::ToolCallPlanned(ToolCallPlannedEvent {
                call_id: ToolCallId::new("call_bash_1").expect("id"),
                tool: "bash".to_owned(),
                args: blob(br#"{"command":"true"}"#),
            }),
        ))
        .await
        .expect("tool planned");
        if noise.tool_completes {
            sink.submit(record_at(
                planned_at_ns + 5_500_000,
                TrajectoryEvent::ToolCallCompleted(ToolCallCompletedEvent {
                    call_id: ToolCallId::new("call_bash_1").expect("id"),
                    termination: ToolTermination::Exited { code: 0 },
                    output: blob(b"ok"),
                    raw_output_bytes: 2,
                    duration_ns: 2_500_000,
                }),
            ))
            .await
            .expect("tool completed");
        }
        if noise.noise {
            // A settlement-written first-token marker whose stamp
            // is deliberately irrelevant to the anchored sequence: the gate
            // must never read it, so a nonsense value is the proof.
            sink.submit(record_at(
                0,
                TrajectoryEvent::ModelCallFirstToken(ModelCallFirstTokenEvent {
                    call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(0),
                }),
            ))
            .await
            .expect("first token");
            // A delegated child session's records live on their own path:
            // they never enter the root's request windows, and their anchors
            // must never reach the gate.
            let child = AgentPath::root().child(0);
            sink.submit(TrajectoryRecord {
                persistence: None,
                seq: 0,
                path: child.clone(),
                at_ns: 999,
                event: TrajectoryEvent::Started(Box::new(StartedEvent {
                    program: AgentDefinitionDigest::new("0".repeat(64)).expect("digest"),
                    limits: limits(),
                    parent_call: None,
                    session_id: "child-1".to_owned(),
                })),
            })
            .await
            .expect("child started");
            sink.submit(TrajectoryRecord {
                persistence: None,
                seq: 0,
                path: child,
                at_ns: 1,
                event: TrajectoryEvent::ModelCallPlanned(ModelCallPlannedEvent {
                    call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(9),
                    appended: vec![],
                    policy_records: Vec::new(),
                    tools: None,
                    sampling: blob(br#"{"temperature":0.7}"#),
                    max_output_tokens: Some(128),
                }),
            })
            .await
            .expect("child planned");
        }
        sink.submit(record_at(
            planned_at_ns + 6_000_000,
            TrajectoryEvent::Stopped(Box::new(StoppedEvent {
                stop: AgentStopReason::Submitted,
                ledger: Default::default(),
                counters: Default::default(),
            })),
        ))
        .await
        .expect("stopped");
        let reference = sink.close().await.expect("close the sink");

        fs::write(
            trial.join("trial.json"),
            serde_json::to_vec(&serde_json::json!({
                "trajectory": { "sha256": reference.sha256, "records": reference.records },
                "clock": clock,
            }))
            .expect("manifest serializes"),
        )
        .expect("write trial.json");
        if !records_rows.is_empty() {
            let mut body = Vec::new();
            for row in records_rows {
                serde_json::to_writer(&mut body, row).expect("row serializes");
                body.push(b'\n');
            }
            fs::write(trial.join("records.jsonl"), body).expect("write records.jsonl");
        }
        run
    }

    /// The joined records row for the fixture's one call (uuid 42): TTFT and
    /// request latency measured, ITL absent — the proof that absent
    /// measurements are never zero-filled.
    #[cfg(unix)]
    fn records_row() -> Value {
        serde_json::json!({
            "metadata": { "x_request_id": "00000000-0000-0000-0000-00000000002a" },
            "metrics": {
                "time_to_first_token": { "value": 3.0, "unit": "ms" },
                "request_latency": { "value": 9.5, "unit": "ms" }
            },
            "error": null
        })
    }

    /// Gate open: every step carries its RFC3339 stamp (seeds anchor the
    /// trial start, the agent step its call's turn start), the records-plane
    /// scalars join by record_uuid with absent measurements absent, the tool
    /// carries its measured duration, and the root label discloses the anchor.
    #[cfg(unix)]
    #[tokio::test]
    async fn export_stamps_every_step_and_joins_the_records_plane() {
        // Imported here rather than at module scope: this test is the only
        // user, and it is unix-gated, so a module-scope import is unused on
        // Windows and fails the warnings-denied build there.
        use aiperf_workloads::graph::recorded_agent::export::atif::OMITTED_TIMING;

        let root = tempfile::tempdir().expect("temporary directory");
        let run = timed_run(
            root.path(),
            clock_member("real", true),
            &[records_row()],
            1_000_000,
            6_000_000,
            TimedRunNoise::quiet(),
        )
        .await;

        let summary = export_atif(&run, None).expect("export succeeds");
        assert_eq!(summary.steps, 3, "two seeds + one call step");
        let document: Value =
            serde_json::from_slice(&fs::read(summary.output_path).expect("read the export"))
                .expect("the export parses");
        let steps = document["steps"].as_array().expect("steps");
        let stamps: Vec<&str> = steps
            .iter()
            .map(|step| step["timestamp"].as_str().expect("a stamp per step"))
            .collect();
        assert_eq!(
            stamps,
            [
                "2023-11-14T22:13:20.001Z",
                "2023-11-14T22:13:20.001Z",
                "2023-11-14T22:13:20.006Z",
            ],
            "seeds anchor the trial start; the call step anchors its plan"
        );
        // Our own stricter-than-RFC invariant: non-decreasing across step ids.
        let parsed: Vec<_> = stamps
            .iter()
            .map(|stamp| chrono::DateTime::parse_from_rfc3339(stamp).expect("RFC3339"))
            .collect();
        assert!(parsed.windows(2).all(|pair| pair[0] <= pair[1]));

        // The records-plane join: the two measured scalars with their units,
        // ITL absent (never zero-filled), source and clock named.
        assert_eq!(
            steps[2]["metrics"]["extra"]["aiperf_timing"],
            serde_json::json!({
                "source": "records.jsonl",
                "clock": "real",
                "time_to_first_token": { "value": 3.0, "unit": "ms" },
                "request_latency": { "value": 9.5, "unit": "ms" }
            })
        );
        // The tool's measured wall duration: 2_500_000 ns = 2.5 ms.
        assert_eq!(
            steps[2]["tool_calls"][0]["extra"]["aiperf_duration_ms"],
            serde_json::json!(2.5)
        );

        let export = &document["extra"]["aiperf_export"];
        assert_eq!(
            export["timing"],
            serde_json::json!({
                "clock_domain": "real",
                "step_timestamps": "emitted",
                "anchor_source": "trial.json clock.utc_anchor",
                "utc_anchor_uncertainty_ns": 500,
                "step_timestamp_meaning": "model-call turn start (model_call_planned) on the run clock; seed steps anchor the trial's started record",
                "inter_step_delta_warning": "inter-step deltas include tool execution and harness waits; they are not model latency",
                "per_call_timing_authority": "records.jsonl",
                "records_join": "complete: every model call carries its records-plane timing"
            })
        );
        // Derived from the registry rather than re-pinned: the export must
        // carry exactly the registry the owning crate declares, so a change to
        // the registry cannot leave a stale count here.
        assert_eq!(
            export["omitted_timing"].as_array().expect("omitted").len(),
            OMITTED_TIMING.len(),
            "the current-era omitted registry"
        );
        assert_eq!(
            export["emitted_timing"].as_array().expect("emitted").len(),
            3,
            "the emitted registry"
        );
    }

    /// Gate open without a records file: stamps still land (their authority
    /// is the trajectory plus the anchor), and no timing extras appear.
    #[cfg(unix)]
    #[tokio::test]
    async fn export_stamps_without_records_when_the_log_is_absent() {
        let root = tempfile::tempdir().expect("temporary directory");
        let run = timed_run(
            root.path(),
            clock_member("real", true),
            &[],
            1_000_000,
            6_000_000,
            TimedRunNoise::quiet(),
        )
        .await;
        let summary = export_atif(&run, None).expect("export succeeds");
        let document: Value =
            serde_json::from_slice(&fs::read(summary.output_path).expect("read the export"))
                .expect("the export parses");
        let steps = document["steps"].as_array().expect("steps");
        assert!(
            steps.iter().all(|step| step["timestamp"].is_string()),
            "stamps do not depend on the records plane"
        );
        assert!(steps[2]["metrics"].get("extra").is_none());
        assert_eq!(
            steps[2]["tool_calls"][0]["extra"]["aiperf_duration_ms"],
            serde_json::json!(2.5)
        );
        assert_eq!(
            document["extra"]["aiperf_export"]["timing"]["records_join"],
            serde_json::json!("absent: no records.jsonl — per-call timing unavailable"),
            "the absent log is labelled"
        );
    }

    /// Gate closed by mutation (the memo's mutation evidence): the same
    /// trajectory under a virtual domain — with and without a well-formed
    /// anchor, since an anchor's presence never opens a virtual run's gate —
    /// an unanchored real domain, and an anchor that fails validation all
    /// write no stamps and no timing extras, with the current-era registries
    /// and the omission labelled. The four rows isolate the gate's
    /// conditions: domain (virtual+anchored), anchor presence
    /// (real+unanchored), and anchor validity (real+malformed anchor).
    #[cfg(unix)]
    #[tokio::test]
    async fn export_writes_no_timing_when_the_gate_is_closed() {
        for (clock, domain, reason_fragment) in [
            (clock_member("virtual", false), Some("virtual"), "virtual"),
            (clock_member("virtual", true), Some("virtual"), "virtual"),
            (clock_member("real", false), Some("real"), "anchor"),
            (
                serde_json::json!({
                    "domain": "real",
                    "utc_anchor": { "utc_ns": -1, "monotonic_ns": 0, "uncertainty_ns": 0 }
                }),
                None,
                "fails anchor validation",
            ),
        ] {
            let root = tempfile::tempdir().expect("temporary directory");
            let run = timed_run(
                root.path(),
                clock,
                &[records_row()],
                1_000_000,
                6_000_000,
                TimedRunNoise::quiet(),
            )
            .await;
            let summary = export_atif(&run, None).expect("export succeeds");
            let document: Value =
                serde_json::from_slice(&fs::read(summary.output_path).expect("read the export"))
                    .expect("the export parses");
            let steps = document["steps"].as_array().expect("steps");
            assert!(
                steps.iter().all(|step| step.get("timestamp").is_none()),
                "a closed gate stamps no step: {document}"
            );
            assert!(
                steps
                    .iter()
                    .all(|step| step["metrics"].get("extra").is_none()
                        && step["tool_calls"][0].get("extra").is_none()),
                "a closed gate writes no timing extras: {document}"
            );
            let timing = &document["extra"]["aiperf_export"]["timing"];
            assert_eq!(timing["step_timestamps"], serde_json::json!("omitted"));
            match domain {
                Some(domain) => {
                    assert_eq!(timing["clock_domain"], serde_json::json!(domain))
                }
                None => assert!(timing.get("clock_domain").is_none()),
            }
            assert!(
                timing["omission_reason"]
                    .as_str()
                    .expect("omission reason")
                    .contains(reason_fragment),
                "{timing}"
            );
            assert_eq!(
                timing["per_call_timing_authority"],
                serde_json::json!("records.jsonl")
            );
            assert!(
                timing.get("records_join").is_none(),
                "a closed gate never read the records plane: {timing}"
            );
        }
    }

    /// The pre-clock-persistence era: a trial without a `clock` member
    /// exports byte-identical to the pre-gate writer — the frozen 15-entry
    /// inventory and not one timing member anywhere in the document.
    #[cfg(unix)]
    #[tokio::test]
    async fn export_before_clock_persistence_is_byte_identical_to_the_pre_gate_writer() {
        let root = tempfile::tempdir().expect("temporary directory");
        let (run, trial, sink, _) = begin_run(root.path(), "swe-model", None).await;
        finish_run(&trial, sink).await;

        let summary = export_atif(&run, None).expect("export succeeds");
        let raw = fs::read(summary.output_path).expect("read the export");
        let text = String::from_utf8(raw).expect("UTF-8");
        assert!(
            !text.contains("\"timestamp\""),
            "no step timestamp members: {text}"
        );
        assert!(
            !text.contains("aiperf_duration_ms") && !text.contains("aiperf_timing"),
            "no timing extras: {text}"
        );
        let document: Value = serde_json::from_str(&text).expect("the export parses");
        let export = &document["extra"]["aiperf_export"];
        assert!(export.get("timing").is_none(), "no timing label: {export}");
        assert!(
            export.get("emitted_timing").is_none(),
            "no emitted registry: {export}"
        );
        assert_eq!(
            export["omitted_timing"],
            atif::omitted_timing_pre_clock_gate(),
            "the frozen 15-entry inventory"
        );
    }

    /// A step-anchor regression under an open gate is a corrupt recording:
    /// the export refuses and writes nothing.
    #[cfg(unix)]
    #[tokio::test]
    async fn export_refuses_a_regressed_step_anchor() {
        let root = tempfile::tempdir().expect("temporary directory");
        let run = timed_run(
            root.path(),
            clock_member("real", true),
            &[],
            10_000_000,
            5_000_000,
            TimedRunNoise::quiet(),
        )
        .await;
        let error = export_atif(&run, None).expect_err("the regression refuses");
        assert!(
            matches!(error, AtifExportError::Corrupt(message) if message.contains("regressed")),
            "{error:?}"
        );
        assert!(
            !run.join("exports").join("atif.json").exists(),
            "a refused export writes nothing"
        );
    }

    /// A validated anchor whose projection leaves the representable range is
    /// a corrupt recording under an open gate: the anchor's monotonic arm at
    /// `i64::MIN` overflows the elapsed-nanoseconds subtraction for any real
    /// step, the projection fails, and the export refuses rather than
    /// skipping the step — a document is never half-stamped.
    #[cfg(unix)]
    #[tokio::test]
    async fn export_refuses_an_unprojectable_step_anchor() {
        let root = tempfile::tempdir().expect("temporary directory");
        let run = timed_run(
            root.path(),
            // Seam-valid (nonnegative `utc_ns` and uncertainty; any
            // `monotonic_ns` is permitted) and not caught by the pairing
            // tripwire (every step's `at_ns` follows `i64::MIN`), but
            // unprojectable: 1 ms minus `i64::MIN` overflows i64.
            serde_json::json!({
                "domain": "real",
                "utc_anchor": {
                    "utc_ns": 1_700_000_000_000_000_000_i64,
                    "monotonic_ns": i64::MIN,
                    "uncertainty_ns": 0,
                }
            }),
            &[],
            1_000_000,
            6_000_000,
            TimedRunNoise::quiet(),
        )
        .await;
        let error = export_atif(&run, None).expect_err("the failed projection refuses");
        assert!(
            matches!(error, AtifExportError::Corrupt(message) if message.contains("project")),
            "{error:?}"
        );
        assert!(
            !run.join("exports").join("atif.json").exists(),
            "a refused export writes nothing"
        );
    }

    /// A step predating the anchor's monotonic arm is a corrupt pairing
    /// under an open gate — the anchor belongs to another incarnation, not
    /// this run — and the export refuses even though the projection would
    /// land on valid post-epoch instants (the pairing tripwire, not the
    /// pre-epoch check, is what refuses).
    #[cfg(unix)]
    #[tokio::test]
    async fn export_refuses_a_step_predating_the_anchor() {
        let root = tempfile::tempdir().expect("temporary directory");
        let run = timed_run(
            root.path(),
            // The anchor's monotonic arm sits 10 s after every step's
            // `at_ns`; without the tripwire this projects to valid
            // post-epoch instants and exports fully stamped.
            serde_json::json!({
                "domain": "real",
                "utc_anchor": {
                    "utc_ns": 1_700_000_010_000_000_000_i64,
                    "monotonic_ns": 10_000_000_000_i64,
                    "uncertainty_ns": 0,
                }
            }),
            &[],
            1_000_000,
            6_000_000,
            TimedRunNoise::quiet(),
        )
        .await;
        let error = export_atif(&run, None).expect_err("the predating step refuses");
        assert!(
            matches!(error, AtifExportError::Corrupt(message) if message.contains("precedes")),
            "{error:?}"
        );
        assert!(
            !run.join("exports").join("atif.json").exists(),
            "a refused export writes nothing"
        );
    }

    /// The gate reads only the anchored event kinds: a settlement-written
    /// first-token marker with a deliberately nonsense stamp and a delegated
    /// child session's own anchors (both ignored by the projection) change
    /// nothing — the stamps are the anchored fixture's exact values, the
    /// child is counted as omitted, and the per-call block still carries the
    /// records row's value (never the marker's implied delta).
    #[cfg(unix)]
    #[tokio::test]
    async fn export_gate_ignores_first_token_and_child_session_records() {
        let root = tempfile::tempdir().expect("temporary directory");
        let run = timed_run(
            root.path(),
            clock_member("real", true),
            &[records_row()],
            1_000_000,
            6_000_000,
            TimedRunNoise {
                noise: true,
                tool_completes: true,
            },
        )
        .await;
        let summary = export_atif(&run, None).expect("export succeeds");
        let document: Value =
            serde_json::from_slice(&fs::read(summary.output_path).expect("read the export"))
                .expect("the export parses");
        let steps = document["steps"].as_array().expect("steps");
        let stamps: Vec<&str> = steps
            .iter()
            .map(|step| step["timestamp"].as_str().expect("a stamp per step"))
            .collect();
        assert_eq!(
            stamps,
            [
                "2023-11-14T22:13:20.001Z",
                "2023-11-14T22:13:20.001Z",
                "2023-11-14T22:13:20.006Z",
            ],
            "the first-token marker's nonsense stamp and the child's anchors never reach the gate"
        );
        // The marker claimed arrival at at_ns 0; the step's TTFT is the
        // records row's 3.0 ms — the records plane is the only source.
        assert_eq!(
            steps[2]["metrics"]["extra"]["aiperf_timing"]["time_to_first_token"],
            serde_json::json!({ "value": 3.0, "unit": "ms" })
        );
        assert_eq!(
            document["extra"]["aiperf_export"]["omitted"]["child_sessions"],
            serde_json::json!(1),
            "the child session is counted as omitted"
        );
    }

    /// Under an open gate, a call with no joined row (or a row with none of
    /// the three scalars) carries no `aiperf_workloads::timing` block — never a
    /// zero-filled or empty one — and a tool whose completion was never
    /// recorded carries no duration member. Seed steps stay metric-free, and
    /// the root label names the join outcome (partial here, complete when
    /// the row joins with a measured scalar).
    #[cfg(unix)]
    #[tokio::test]
    async fn export_open_gate_join_misses_and_unfinished_tools_write_no_extras() {
        let wrong_row = serde_json::json!({
            "metadata": { "x_request_id": "00000000-0000-0000-0000-0000000000ff" },
            "metrics": { "time_to_first_token": { "value": 1.0, "unit": "ms" } },
            "error": null
        });
        let empty_row = serde_json::json!({
            "metadata": { "x_request_id": "00000000-0000-0000-0000-00000000002a" },
            "metrics": {},
            "error": null
        });
        // (A) the only row names another call: the join misses. (B) the row
        // joins but measured none of the three scalars. (C) the row joins
        // (its block lands) but the tool's completion was never recorded:
        // no duration member and no observation.
        for (rows, tool_completes, expect_block, expect_duration) in [
            (vec![wrong_row], true, false, true),
            (vec![empty_row], true, false, true),
            (vec![records_row()], false, true, false),
        ] {
            let root = tempfile::tempdir().expect("temporary directory");
            let run = timed_run(
                root.path(),
                clock_member("real", true),
                &rows,
                1_000_000,
                6_000_000,
                TimedRunNoise {
                    noise: false,
                    tool_completes,
                },
            )
            .await;
            let summary = export_atif(&run, None).expect("export succeeds");
            let document: Value =
                serde_json::from_slice(&fs::read(summary.output_path).expect("read the export"))
                    .expect("the export parses");
            let steps = document["steps"].as_array().expect("steps");
            assert!(
                steps.iter().all(|step| step["timestamp"].is_string()),
                "stamps never depend on the join: {document}"
            );
            // Seeds carry no metrics or extras at all.
            for seed in &steps[..2] {
                assert!(seed.get("metrics").is_none(), "a seed step: {seed}");
                assert!(seed.get("extra").is_none(), "a seed step: {seed}");
            }
            if expect_block {
                assert!(
                    steps[2]["metrics"]["extra"]["aiperf_timing"]["request_latency"].is_object(),
                    "the joined row's block lands: {document}"
                );
            } else {
                assert!(
                    steps[2]["metrics"].get("extra").is_none(),
                    "no block on a join miss or an all-absent row: {document}"
                );
            }
            let tool_extra = steps[2]["tool_calls"][0].get("extra");
            if expect_duration {
                assert_eq!(
                    tool_extra.expect("the completed tool carries its duration")["aiperf_duration_ms"],
                    serde_json::json!(2.5)
                );
            } else {
                assert!(
                    tool_extra.is_none(),
                    "an in-flight tool carries no duration member: {document}"
                );
                assert!(
                    steps[2].get("observation").is_none(),
                    "no observation without the tool's completion: {document}"
                );
            }
            // The root label names the join outcome: only the variant whose
            // row joined with a measured scalar reads complete.
            let join_label = document["extra"]["aiperf_export"]["timing"]["records_join"]
                .as_str()
                .expect("the join disclosure");
            if expect_block {
                assert_eq!(
                    join_label,
                    "complete: every model call carries its records-plane timing"
                );
            } else {
                assert_eq!(
                    join_label,
                    "partial: 0 of 1 model calls carry records-plane timing; a step without \
                     the block was not measured, never zero-filled"
                );
            }
        }
    }

    /// Under an open gate, a records log whose row is not the writer's shape
    /// is a corrupt run directory: the export refuses (the seam's
    /// `MalformedRow` maps to `Corrupt`) rather than shipping a stamped but
    /// silently unjoined document. The seam classifies the remaining failure
    /// arms (`timing.rs`'s failure-arm tests: over-budget, over-long line,
    /// unreadable); the mapping here is what this test pins.
    #[cfg(unix)]
    #[tokio::test]
    async fn export_refuses_a_malformed_records_row() {
        let root = tempfile::tempdir().expect("temporary directory");
        let run = timed_run(
            root.path(),
            clock_member("real", true),
            // Valid JSON, but no `metadata.x_request_id`: not the writer's
            // row shape.
            &[serde_json::json!({ "metadata": {}, "metrics": {}, "error": null })],
            1_000_000,
            6_000_000,
            TimedRunNoise::quiet(),
        )
        .await;
        let error = export_atif(&run, None).expect_err("the malformed row refuses");
        assert!(
            matches!(error, AtifExportError::Corrupt(message) if message.contains("records row")),
            "{error:?}"
        );
        assert!(
            !run.join("exports").join("atif.json").exists(),
            "a refused export writes nothing"
        );
    }

    /// A duplicated `x_request_id` in the records log is a corrupt run
    /// directory (the capture plane mints one uuid per request): the export
    /// refuses rather than letting one row's timing stand in for two
    /// requests'.
    #[cfg(unix)]
    #[tokio::test]
    async fn export_refuses_a_duplicate_records_id() {
        let root = tempfile::tempdir().expect("temporary directory");
        let run = timed_run(
            root.path(),
            clock_member("real", true),
            // Two rows, one id.
            &[records_row(), records_row()],
            1_000_000,
            6_000_000,
            TimedRunNoise::quiet(),
        )
        .await;
        let error = export_atif(&run, None).expect_err("the duplicated id refuses");
        assert!(
            matches!(error, AtifExportError::Corrupt(message) if message.contains("duplicates")),
            "{error:?}"
        );
        assert!(
            !run.join("exports").join("atif.json").exists(),
            "a refused export writes nothing"
        );
    }

    /// The remaining records-read failure mappings at the export boundary:
    /// an over-budget log is valid-but-outside (`Unprojectable`, naming the
    /// budget), and a log the no-follow read cannot open (here a symlink) is
    /// an IO failure (`ReadIo`). Both refuse and write nothing; the seam's
    /// own tests classify the arms, these pin the export's mapping of them.
    #[cfg(unix)]
    #[tokio::test]
    async fn export_refuses_an_over_budget_records_log() {
        let root = tempfile::tempdir().expect("temporary directory");
        let run = timed_run(
            root.path(),
            clock_member("real", true),
            &[],
            1_000_000,
            6_000_000,
            TimedRunNoise::quiet(),
        )
        .await;
        fs::write(
            run.join("trials/swe/task/rep-0/trial-0/records.jsonl"),
            vec![b'x'; crate::runs::export::timing::MAX_TRIAL_RECORDS_BYTES as usize + 1],
        )
        .expect("write the over-budget log");
        let error = export_atif(&run, None).expect_err("the over-budget log refuses");
        assert!(
            matches!(error, AtifExportError::Unprojectable(message) if message.contains("64 MiB")),
            "{error:?}"
        );
        assert!(
            !run.join("exports").join("atif.json").exists(),
            "a refused export writes nothing"
        );
    }

    #[test]
    fn an_oversized_plan_names_the_read_budget_and_path() {
        let run = tempfile::tempdir().unwrap();
        let path = run.path().join("plan.json");
        fs::File::create(&path)
            .unwrap()
            .set_len(MAX_PLAN_BYTES + 1)
            .unwrap();

        let error = read_plan(run.path(), "model").expect_err("oversized plan refuses");

        assert!(matches!(error, AtifExportError::PlanTooLarge(_)));
        let message = error.to_string();
        // The path is already the variant's payload, so the budget sentence
        // must not name the file a second time.
        assert_eq!(
            message,
            format!("{} exceeds the 1 MiB export read budget", path.display())
        );
    }

    #[cfg(unix)]
    #[test]
    fn an_unreadable_plan_is_not_reported_as_missing_or_invalid() {
        let run = tempfile::tempdir().unwrap();
        let target = run.path().join("target.json");
        fs::write(&target, b"{}").unwrap();
        let path = run.path().join("plan.json");
        std::os::unix::fs::symlink(target, &path).unwrap();

        let error = read_plan(run.path(), "model").expect_err("no-follow read refuses");

        assert!(matches!(error, AtifExportError::ReadIo(..)));
        assert!(
            error
                .to_string()
                .starts_with(&format!("reading {} failed: ", path.display()))
        );
    }

    /// A run directory that does not exist must be named. `ReadIo` used to
    /// carry only the `ErrorKind`, so every read failure — the run directory
    /// itself, a trial level, a directory entry, the records log — printed the
    /// same anonymous "reading the run directory failed: entity not found" and
    /// left the operator guessing which entity was missing.
    #[cfg(unix)]
    #[test]
    fn a_missing_run_directory_is_named_in_the_export_error() {
        let root = tempfile::tempdir().expect("temporary directory");
        let missing = root.path().join("no-such-run");
        let error = export_atif(&missing, None).expect_err("a missing run directory refuses");
        let message = error.to_string();
        assert!(
            message.starts_with(&format!("reading {} failed: ", missing.display())),
            "the failing path must be named: {message}"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn export_refuses_an_unreadable_records_log() {
        let root = tempfile::tempdir().expect("temporary directory");
        let run = timed_run(
            root.path(),
            clock_member("real", true),
            &[],
            1_000_000,
            6_000_000,
            TimedRunNoise::quiet(),
        )
        .await;
        let trial = run.join("trials/swe/task/rep-0/trial-0");
        fs::write(trial.join("payload.bin"), b"not the records plane").expect("target");
        std::os::unix::fs::symlink(trial.join("payload.bin"), trial.join("records.jsonl"))
            .expect("symlink");
        let error = export_atif(&run, None).expect_err("the symlinked log refuses");
        assert!(matches!(error, AtifExportError::ReadIo(..)), "{error:?}");
        // The export canonicalizes the run directory before descending, so the
        // named path is the resolved one: a temporary root can itself sit
        // behind a symlink (`/var` -> `/private/var` on macOS).
        let canonical_run = fs::canonicalize(&run).expect("canonical run");
        let named = canonical_run.join("trials/swe/task/rep-0/trial-0/records.jsonl");
        let message = error.to_string();
        assert!(
            message.starts_with(&format!("reading {} failed: ", named.display())),
            "the opened records path must be named: {message}"
        );
        assert!(
            !run.join("exports").join("atif.json").exists(),
            "a refused export writes nothing"
        );
    }

    #[cfg(unix)]
    #[test]
    fn an_unreadable_trajectory_log_names_its_path() {
        let trial = tempfile::tempdir().expect("temporary directory");
        let target = trial.path().join("payload.bin");
        fs::write(&target, b"not a trajectory").unwrap();
        let log = trial.path().join("trajectory.jsonl");
        std::os::unix::fs::symlink(target, &log).unwrap();

        let error = read_records(trial.path()).expect_err("no-follow read refuses the link");

        assert!(matches!(error, AtifExportError::ReadIo(..)), "{error:?}");
        assert!(
            error
                .to_string()
                .starts_with(&format!("reading {} failed: ", log.display())),
            "{error}"
        );
    }

    /// The pre-clock-persistence era's bytes, pinned whole: not merely the
    /// absence of timing members but the exact document the pre-gate writer
    /// produces for this fixture.
    #[cfg(unix)]
    #[tokio::test]
    async fn export_before_clock_persistence_matches_the_pinned_bytes() {
        let root = tempfile::tempdir().expect("temporary directory");
        let (run, trial, sink, _) = begin_run(root.path(), "swe-model", None).await;
        finish_run(&trial, sink).await;
        let summary = export_atif(&run, None).expect("export succeeds");
        let bytes = fs::read(summary.output_path).expect("read the export");
        let expected = include_str!("atif_golden_pre_clock_gate.json");
        assert_eq!(
            String::from_utf8(bytes).expect("UTF-8"),
            expected,
            "the pre-gate era's whole-document bytes are pinned; regenerate deliberately"
        );
    }

    /// Deliberate regeneration of the pinned pre-gate golden:
    /// `cargo test -p aiperf-eval --lib regenerate_pre_clock_gate_golden -- --ignored`.
    #[cfg(unix)]
    #[tokio::test]
    #[ignore = "overwrites the pinned golden; run deliberately"]
    async fn regenerate_pre_clock_gate_golden() {
        let root = tempfile::tempdir().expect("temporary directory");
        let (run, trial, sink, _) = begin_run(root.path(), "swe-model", None).await;
        finish_run(&trial, sink).await;
        let summary = export_atif(&run, None).expect("export succeeds");
        let bytes = fs::read(summary.output_path).expect("read the export");
        fs::write(
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/src/runs/export/atif_golden_pre_clock_gate.json"
            ),
            bytes,
        )
        .expect("write the pinned golden");
    }
}
