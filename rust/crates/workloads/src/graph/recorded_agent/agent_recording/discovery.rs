// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Root-contained decoding and validation for recorded-agent inputs.

use std::cell::Cell;
use std::collections::{BTreeMap, HashSet};
use std::error::Error;
use std::fmt::{self, Display};
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};

#[cfg(windows)]
mod windows;

#[cfg(windows)]
use std::ffi::OsString;

#[cfg(unix)]
use std::{
    ffi::CString,
    os::{
        fd::{AsRawFd, FromRawFd},
        unix::ffi::OsStrExt,
    },
};

#[cfg(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "dragonfly",
    target_os = "openbsd",
    target_os = "netbsd"
))]
use std::{
    ffi::{CStr, OsString},
    os::{
        fd::{IntoRawFd, OwnedFd},
        unix::ffi::OsStringExt,
    },
    ptr::NonNull,
};

use aiperf_core::fsio::compression::FrameEncoding;
use flate2::read::MultiGzDecoder;
use rayon::prelude::*;
use serde::de::{IgnoredAny, MapAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::Value;

use aiperf_core::model::graph::body::decode_additional_body_wire;

use super::contract::{
    CanonicalRecordedReplayContract, RecordedActionEvidence, RecordedActionEvidenceSet,
    RecordedEnvironmentHint,
};
use super::schema::{
    ExpectedCorpusShape, RecordedAgentEvent, RecordedAgentRecording, RecordedAgentReplayManifest,
    RecordedToolCommand, ReplayTaskIdentity, normalize_recorded_assistant_response,
    recorded_response_usage,
};
use super::suite_manifest::{SelectedSuiteManifest, detect_and_select_suite_manifest};

pub(super) struct AcquisitionRoot {
    path: PathBuf,
    #[cfg(any(unix, windows))]
    directory: fs::File,
}

/// Largest on-disk recording accepted by strict replay acquisition.
///
/// The audited Open LAB corpus contains recordings up to roughly 49 MiB, so
/// this leaves headroom without making source acquisition unbounded.
pub(crate) const MAX_RECORDING_SOURCE_BYTES: usize = 64 * 1024 * 1024;
const MAX_MANIFEST_SOURCE_BYTES: usize = 1024 * 1024;
const MAX_RECORDING_DECOMPRESSED_BYTES: usize = 512 * 1024 * 1024;
#[cfg(any(
    windows,
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "dragonfly",
    target_os = "openbsd",
    target_os = "netbsd"
))]
const MAX_DIRECTORY_ENTRIES: usize = 8192;
const MAX_DIRECTORY_RECORDINGS: usize = 4096;
const MAX_DIRECTORY_SOURCE_BYTES: usize = 512 * 1024 * 1024;
const MAX_CORPUS_DECOMPRESSED_BYTES: usize = 512 * 1024 * 1024;
const MAX_HERMES_DIRECTORY_DEPTH: usize = 64;
const MAX_HERMES_NORMALIZED_CALLS: usize = 131_072;
const MAX_HERMES_NORMALIZED_MESSAGES: usize = 1_048_576;
const MAX_HERMES_NORMALIZED_BYTES: usize = 512 * 1024 * 1024;

#[derive(Clone, Copy)]
pub(super) struct AcquisitionLimits {
    pub(super) max_recording_source_bytes: usize,
    pub(super) max_manifest_source_bytes: usize,
    pub(super) max_recording_decompressed_bytes: usize,
    pub(super) max_corpus_recordings: usize,
    pub(super) max_corpus_source_bytes: usize,
    pub(super) max_corpus_decompressed_bytes: usize,
    #[cfg_attr(windows, allow(dead_code))]
    pub(super) max_directory_entries: usize,
    #[cfg_attr(windows, allow(dead_code))]
    pub(super) max_directory_depth: usize,
    pub(super) max_normalized_calls: usize,
    pub(super) max_normalized_messages: usize,
    pub(super) max_normalized_bytes: usize,
}

/// Raw JSON selected through the same no-follow acquisition boundary as recorded-agent input.
pub(super) struct AcquiredHermesSourceFile {
    pub(super) path: PathBuf,
    pub(super) root_relative_path: Option<PathBuf>,
    pub(super) normalized_name: String,
    pub(super) source_digest: String,
    pub(super) bytes: Vec<u8>,
}

/// A bounded Hermès source before its format-specific decoding.
pub(super) enum AcquiredHermesSource {
    Files {
        files: Vec<AcquiredHermesSourceFile>,
        root: Option<AcquisitionRoot>,
    },
    Archive {
        path: PathBuf,
        bytes: Vec<u8>,
    },
}

/// Acquire a Hermès JSON source, directory tree, or ZIP container without following links.
///
/// Format interpretation remains in the Hermès adapter; this module owns the hostile filesystem
/// boundary so the adapter cannot accidentally re-open a path after validation.
pub(super) fn acquire_hermes_replay_source(
    replay_root: Option<&Path>,
    source: &Path,
    limits: AcquisitionLimits,
) -> Result<AcquiredHermesSource, RecordedAgentInputError> {
    let root = replay_root.map(acquire_root).transpose()?;
    #[cfg(any(unix, windows))]
    {
        let (_, file, path) = open_source_nofollow(root.as_ref(), source, "Hermès source")?;
        let root_relative_path = root
            .as_ref()
            .and_then(|root| path.strip_prefix(&root.path).ok())
            .map(Path::to_path_buf);
        let metadata = file.metadata().map_err(|error| {
            RecordedAgentInputError(format!(
                "{}: cannot inspect Hermès source: {error}",
                path.display()
            ))
        })?;
        if metadata.is_file() {
            let bytes = read_bounded_open_file(
                file,
                &path,
                limits
                    .max_recording_source_bytes
                    .min(limits.max_corpus_source_bytes),
            )?;
            if path
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("zip"))
            {
                return Ok(AcquiredHermesSource::Archive { path, bytes });
            }
            if !path
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("json"))
            {
                return Err(RecordedAgentInputError(format!(
                    "{}: Hermès source must be JSON or ZIP",
                    path.display()
                )));
            }
            return Ok(AcquiredHermesSource::Files {
                files: vec![AcquiredHermesSourceFile {
                    normalized_name: hermes_source_file_name(&path)?,
                    root_relative_path,
                    source_digest: blake3::hash(&bytes).to_hex().to_string(),
                    path,
                    bytes,
                }],
                root,
            });
        }
        if !metadata.is_dir() {
            return Err(RecordedAgentInputError(format!(
                "{}: Hermès source must be a regular file, ZIP, or directory",
                path.display()
            )));
        }
        #[cfg(any(
            target_os = "linux",
            target_os = "android",
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "dragonfly",
            target_os = "openbsd",
            target_os = "netbsd",
            windows
        ))]
        return acquire_hermes_directory(file, path, root, limits);
        #[cfg(not(any(
            target_os = "linux",
            target_os = "android",
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "dragonfly",
            target_os = "openbsd",
            target_os = "netbsd",
            windows
        )))]
        return Err(RecordedAgentInputError(format!(
            "{}: secure Hermès directory acquisition is unavailable on this platform",
            path.display()
        )));
    }
    #[cfg(not(any(unix, windows)))]
    unsupported_acquisition(source)
}

/// One manifest recording resolved to its acquisition target.
struct ExoRecordingTarget {
    path: PathBuf,
    relative: PathBuf,
    normalized_name: String,
}

/// One recording whose bytes were read, hashed, and (when the declared
/// encoding agrees) decoded, before any corpus-wide byte budget is charged.
struct AcquiredExoRecording {
    path: PathBuf,
    relative: PathBuf,
    normalized_name: String,
    source_digest: String,
    source_len: usize,
    is_encoding_declared: bool,
    bytes: Vec<u8>,
}

/// Recordings acquired per fan-out batch.
///
/// The corpus-wide byte budgets are only known while folding in manifest
/// order, so a batch is decoded before its budget is charged. Bounding the
/// batch bounds that transient: at most this many recordings can hold
/// decoded bytes at once, on top of the retained corpus the fold has already
/// accepted.
const EXO_ACQUISITION_BATCH: usize = 16;

/// Acquire converted recordings selected by an already validated EXO manifest.
///
/// The per-recording work (no-follow open, bounded read, `blake3`, zstd
/// decode) is independent, so it fans out over the ambient rayon pool. The
/// two corpus-wide byte budgets are order-dependent, so they are charged by a
/// serial fold over the batch results in manifest order; `discover_exo_recordings`
/// zips the returned files against the manifest entries, so manifest order is
/// the observable order and the fan-out reassembles in it rather than in
/// completion order.
pub(super) fn acquire_hermes_exo_recordings(
    root: &AcquisitionRoot,
    manifest_relative_path: &Path,
    recordings: &[String],
    expected: FrameEncoding,
    limits: AcquisitionLimits,
) -> Result<Vec<AcquiredHermesSourceFile>, RecordedAgentInputError> {
    if recordings.len() > limits.max_corpus_recordings {
        return Err(RecordedAgentInputError(format!(
            "{}: EXO manifest exceeds recording count limit",
            root.path.display()
        )));
    }
    // Path normalization and duplicate detection stay serial and in manifest
    // order: they are cheap, and the first duplicate in manifest order is the
    // reported diagnostic.
    let mut names = HashSet::new();
    let manifest_parent = manifest_relative_path
        .parent()
        .unwrap_or_else(|| Path::new(""));
    let mut targets = Vec::with_capacity(recordings.len());
    for recording in recordings {
        let recording_relative = normalize_relative_path(
            Path::new(recording),
            Path::new(recording),
            "EXO manifest recording",
        )?;
        let normalized_name = hermes_normalized_name(&recording_relative)?;
        if !names.insert(normalized_name.clone()) {
            return Err(RecordedAgentInputError(format!(
                "{}: EXO manifest contains duplicate recording {normalized_name:?}",
                root.path.display()
            )));
        }
        let relative = normalize_relative_path(
            &manifest_parent.join(&recording_relative),
            Path::new(recording),
            "EXO manifest recording",
        )?;
        targets.push(ExoRecordingTarget {
            path: root.path.join(&relative),
            relative,
            normalized_name,
        });
    }

    let mut source_total = 0usize;
    let mut decompressed_total = 0usize;
    let mut files = Vec::with_capacity(targets.len());
    for batch in targets.chunks(EXO_ACQUISITION_BATCH) {
        // The indexed fan-out returns results in batch order; folding them
        // below in that same order keeps the first diagnostic in manifest
        // order the reported one.
        let acquired: Vec<Result<AcquiredExoRecording, RecordedAgentInputError>> = batch
            .par_iter()
            .map(|target| acquire_exo_recording(root, target, expected, limits))
            .collect();
        for (target, acquired) in batch.iter().zip(acquired) {
            let source_limit = limits
                .max_recording_source_bytes
                .min(limits.max_corpus_source_bytes.saturating_sub(source_total));
            let acquired = match acquired {
                Ok(acquired) => acquired,
                Err(error) => {
                    // A read that hit the per-recording cap would have hit the
                    // smaller remaining-corpus cap in the serial fold, which
                    // reports the aggregate diagnostic instead.
                    if source_limit < limits.max_recording_source_bytes
                        && error.0.contains("source exceeds acquisition size limit")
                    {
                        return Err(aggregate_limit_error(&root.path, "source"));
                    }
                    return Err(error);
                }
            };
            charge_corpus_bytes(
                &mut source_total,
                acquired.source_len,
                limits.max_corpus_source_bytes,
                &root.path,
                "source",
            )?;
            if !acquired.is_encoding_declared {
                return Err(RecordedAgentInputError(format!(
                    "{}: EXO recording encoding disagrees with output_compression",
                    target.path.display()
                )));
            }
            // The serial fold decodes each recording under the remaining
            // corpus budget, so an expansion past that budget is the
            // decompressed-size diagnostic, not the aggregate one.
            let decompressed_limit = limits.max_recording_decompressed_bytes.min(
                limits
                    .max_corpus_decompressed_bytes
                    .saturating_sub(decompressed_total),
            );
            if acquired.bytes.len() > decompressed_limit {
                return Err(decompressed_limit_error(&target.path, expected));
            }
            charge_corpus_bytes(
                &mut decompressed_total,
                acquired.bytes.len(),
                limits.max_corpus_decompressed_bytes,
                &root.path,
                "decompressed",
            )?;
            files.push(AcquiredHermesSourceFile {
                path: acquired.path,
                root_relative_path: Some(acquired.relative),
                normalized_name: acquired.normalized_name,
                source_digest: acquired.source_digest,
                bytes: acquired.bytes,
            });
        }
    }
    Ok(files)
}

/// Read, hash, and decode one manifest recording under the per-recording caps.
///
/// Encoding agreement is reported rather than rejected here: the serial fold
/// charges the source budget before it reports the disagreement, matching the
/// single-threaded order. A recording whose encoding disagrees is not decoded,
/// so a corrupt body cannot replace the encoding diagnostic.
fn acquire_exo_recording(
    root: &AcquisitionRoot,
    target: &ExoRecordingTarget,
    expected: FrameEncoding,
    limits: AcquisitionLimits,
) -> Result<AcquiredExoRecording, RecordedAgentInputError> {
    #[cfg(any(unix, windows))]
    let (_, file, _) =
        open_source_nofollow(Some(root), &target.relative, "EXO manifest recording")?;
    #[cfg(not(any(unix, windows)))]
    let file = unsupported_acquisition(&target.path)?;
    let source_bytes =
        read_bounded_open_file(file, &target.path, limits.max_recording_source_bytes)?;
    let source_len = source_bytes.len();
    let is_encoding_declared = FrameEncoding::sniff(&source_bytes) == expected;
    let source_digest = blake3::hash(&source_bytes).to_hex().to_string();
    let bytes = if is_encoding_declared {
        decode_recording_bytes_with_limit(
            &target.path,
            source_bytes,
            limits.max_recording_decompressed_bytes,
        )?
    } else {
        Vec::new()
    };
    Ok(AcquiredExoRecording {
        path: target.path.clone(),
        relative: target.relative.clone(),
        normalized_name: target.normalized_name.clone(),
        source_digest,
        source_len,
        is_encoding_declared,
        bytes,
    })
}

/// The diagnostic a decode past the remaining corpus budget produces.
fn decompressed_limit_error(path: &Path, compression: FrameEncoding) -> RecordedAgentInputError {
    match compression {
        FrameEncoding::None => RecordedAgentInputError(format!(
            "{}: recording exceeds decompressed size limit",
            path.display()
        )),
        FrameEncoding::Gzip => RecordedAgentInputError(format!(
            "{}: gzip recording exceeds decompressed size limit",
            path.display()
        )),
        FrameEncoding::Zstd => RecordedAgentInputError(format!(
            "{}: zstd recording exceeds decompressed size limit",
            path.display()
        )),
    }
}

impl Default for AcquisitionLimits {
    fn default() -> Self {
        Self {
            max_recording_source_bytes: MAX_RECORDING_SOURCE_BYTES,
            max_manifest_source_bytes: MAX_MANIFEST_SOURCE_BYTES,
            max_recording_decompressed_bytes: MAX_RECORDING_DECOMPRESSED_BYTES,
            max_corpus_recordings: MAX_DIRECTORY_RECORDINGS,
            max_corpus_source_bytes: MAX_DIRECTORY_SOURCE_BYTES,
            max_corpus_decompressed_bytes: MAX_CORPUS_DECOMPRESSED_BYTES,
            max_directory_entries: MAX_DIRECTORY_ENTRIES,
            max_directory_depth: MAX_HERMES_DIRECTORY_DEPTH,
            max_normalized_calls: MAX_HERMES_NORMALIZED_CALLS,
            max_normalized_messages: MAX_HERMES_NORMALIZED_MESSAGES,
            max_normalized_bytes: MAX_HERMES_NORMALIZED_BYTES,
        }
    }
}

enum ParsedManifestInput {
    Native(Box<RecordedAgentReplayManifest>),
    Suite(SelectedSuiteManifest),
}

#[derive(Deserialize)]
struct RecordedAgentSourceProbe {
    #[serde(default)]
    format: Option<Value>,
    #[serde(default)]
    events: Option<IgnoredAny>,
    #[serde(default)]
    tasks: Option<IgnoredAny>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RecordedAgentSourceKind {
    Recording,
    Manifest,
    Unknown,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum StructuralSourceKind {
    #[default]
    Unknown,
    Recording,
    Manifest,
    Ambiguous,
}

impl StructuralSourceKind {
    fn observe(self, kind: RecordedAgentSourceKind) -> Self {
        match (self, kind) {
            (Self::Unknown, RecordedAgentSourceKind::Recording) => Self::Recording,
            (Self::Unknown, RecordedAgentSourceKind::Manifest) => Self::Manifest,
            (Self::Recording, RecordedAgentSourceKind::Manifest)
            | (Self::Manifest, RecordedAgentSourceKind::Recording) => Self::Ambiguous,
            (current, _) => current,
        }
    }
}

/// A local source accepted by the recorded-agent input adapter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecordedAgentInputSource {
    /// A strict replay manifest.
    Manifest(PathBuf),
    /// One explicit JSON or gzip-compressed recording.
    Recording(PathBuf),
    /// One directory of direct recording children.
    Directory(PathBuf),
}

/// Classify one local recorded-agent source by shape and decoded content.
///
/// A JSON basename carries no authority: a recording named `manifest.json`
/// remains a recording, while a replay manifest may use any filename. Gzip is
/// reserved for the strict Mini-SWE-Agent recording contract and directories
/// retain their direct-recording discovery behavior.
#[cfg(any(unix, windows))]
pub fn classify_recorded_agent_input(
    replay_root: Option<&Path>,
    source: &Path,
) -> Result<RecordedAgentInputSource, RecordedAgentInputError> {
    let root = replay_root.map(acquire_root).transpose()?;
    let (_, source_file, path) =
        open_source_nofollow(root.as_ref(), source, "recorded-agent source")?;
    let metadata = source_file.metadata().map_err(|error| {
        RecordedAgentInputError(format!(
            "{}: cannot inspect source: {error}",
            path.display()
        ))
    })?;
    if metadata.is_dir() {
        return Ok(RecordedAgentInputSource::Directory(source.to_path_buf()));
    }
    if !metadata.is_file() {
        return Err(RecordedAgentInputError(format!(
            "{}: source must be a regular file",
            path.display()
        )));
    }
    let limits = AcquisitionLimits::default();
    let (source_bytes, source_kind) =
        read_auto_source_staged(source_file, &path, metadata.len(), limits)?;
    if is_compressed_recording(&source_bytes) {
        return Ok(RecordedAgentInputSource::Recording(source.to_path_buf()));
    }
    reject_lfs_pointer(&path, &source_bytes)?;
    Ok(if source_kind == RecordedAgentSourceKind::Recording {
        RecordedAgentInputSource::Recording(source.to_path_buf())
    } else {
        RecordedAgentInputSource::Manifest(source.to_path_buf())
    })
}

#[cfg(not(any(unix, windows)))]
pub fn classify_recorded_agent_input(
    _replay_root: Option<&Path>,
    source: &Path,
) -> Result<RecordedAgentInputSource, RecordedAgentInputError> {
    unsupported_acquisition(source)
}

/// A validation error that names the offending input or source event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedAgentInputError(pub String);

impl Display for RecordedAgentInputError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl Error for RecordedAgentInputError {}

/// Decoded recording plus its replay identity and source facts.
#[derive(Clone, Debug)]
pub struct ValidatedRecordedAgentTrace {
    /// Resolved trace identifier.
    pub trace_id: String,
    /// Optional manifest task identity.
    pub identity: Option<ReplayTaskIdentity>,
    /// Resolved recording path.
    pub path: PathBuf,
    /// BLAKE3 digest of decompressed recording bytes.
    pub digest: String,
    /// Validated recording envelope.
    pub recording: RecordedAgentRecording,
    pub(super) contract: CanonicalRecordedReplayContract,
}

impl ValidatedRecordedAgentTrace {
    /// Ordered normalized source actions aligned with the recording event stream.
    pub fn model_actions(&self) -> &[Vec<RecordedToolCommand>] {
        &self.contract.model_actions
    }

    /// Returns trace-unique dispatch identities aligned with [`Self::model_actions`].
    ///
    /// Native source identifiers are preserved at their first occurrence. Generic actions and
    /// repeated native identifiers receive deterministic ordinal-qualified identities without
    /// changing the accepted external recording contract.
    pub fn model_action_dispatch_ids(&self) -> Vec<Vec<String>> {
        let reserved_source_ids = self
            .contract
            .model_actions
            .iter()
            .flatten()
            .filter_map(|action| action.tool_call_id.as_ref())
            .cloned()
            .collect::<HashSet<_>>();
        let mut used_ids = HashSet::new();
        let mut tool_node_ordinal = 0_usize;
        self.contract
            .model_actions
            .iter()
            .map(|actions| {
                if actions.is_empty() {
                    return Vec::new();
                }
                tool_node_ordinal += 1;
                let node_id = format!("tool_{tool_node_ordinal}");
                actions
                    .iter()
                    .enumerate()
                    .map(|(action_index, action)| {
                        unique_dispatch_id(
                            action.tool_call_id.as_deref(),
                            &node_id,
                            action_index,
                            &reserved_source_ids,
                            &mut used_ids,
                        )
                    })
                    .collect()
            })
            .collect()
    }
}

fn unique_dispatch_id(
    source_id: Option<&str>,
    node_id: &str,
    action_index: usize,
    reserved_source_ids: &HashSet<String>,
    used_ids: &mut HashSet<String>,
) -> String {
    let base = source_id
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| format!("{node_id}:{action_index}"));
    if (source_id.is_some() || !reserved_source_ids.contains(&base))
        && used_ids.insert(base.clone())
    {
        return base;
    }
    let qualified = format!("{base}@{node_id}:{action_index}");
    if !reserved_source_ids.contains(&qualified) && used_ids.insert(qualified.clone()) {
        return qualified;
    }
    let mut collision = 1_u64;
    loop {
        let candidate = format!("{qualified}:{collision}");
        if !reserved_source_ids.contains(&candidate) && used_ids.insert(candidate.clone()) {
            return candidate;
        }
        collision = collision.saturating_add(1);
    }
}

/// Complete validated source corpus before graph lowering.
#[derive(Clone, Debug)]
pub struct ValidatedRecordedAgentCorpus {
    /// Optional manifest that selected the traces.
    pub manifest: Option<RecordedAgentReplayManifest>,
    /// BLAKE3 digest of raw manifest bytes when a manifest was used.
    pub manifest_digest: Option<String>,
    /// Ordered source traces.
    pub traces: Vec<ValidatedRecordedAgentTrace>,
    /// Recomputed source totals.
    pub shape: ExpectedCorpusShape,
    /// BLAKE3 decompressed-recording digest indexed by task identity or trace id.
    pub recording_digests: BTreeMap<String, String>,
}

/// Discover, decode, and validate a root-contained recorded-agent source.
pub fn discover_recorded_agent_input(
    replay_root: Option<&Path>,
    source: RecordedAgentInputSource,
) -> Result<ValidatedRecordedAgentCorpus, RecordedAgentInputError> {
    discover_recorded_agent_input_with_limits(replay_root, source, AcquisitionLimits::default())
}

pub(super) fn discover_recorded_agent_input_with_limits(
    replay_root: Option<&Path>,
    source: RecordedAgentInputSource,
    limits: AcquisitionLimits,
) -> Result<ValidatedRecordedAgentCorpus, RecordedAgentInputError> {
    let root = replay_root.map(acquire_root).transpose()?;
    match source {
        RecordedAgentInputSource::Manifest(path) => discover_manifest(root.as_ref(), &path, limits),
        RecordedAgentInputSource::Recording(path) => {
            ensure_recording_count_available(&path, limits)?;
            #[cfg(any(unix, windows))]
            let (_, source_file, path) =
                open_source_nofollow(root.as_ref(), &path, "recording source")?;
            #[cfg(any(unix, windows))]
            let source_bytes = read_bounded_open_file(
                source_file,
                &path,
                limits
                    .max_recording_source_bytes
                    .min(limits.max_corpus_source_bytes),
            )
            .map_err(|error| map_single_source_limit(error, &path, limits))?;
            #[cfg(any(unix, windows))]
            let bytes = decode_recording_bytes_with_limit(
                &path,
                source_bytes,
                limits
                    .max_recording_decompressed_bytes
                    .min(limits.max_corpus_decompressed_bytes),
            )?;
            #[cfg(any(unix, windows))]
            let trace = decode_trace_from_bytes(path, bytes, None)?;
            #[cfg(not(any(unix, windows)))]
            let trace = unsupported_acquisition(&path)?;
            finish(None, None, vec![trace])
        }
        RecordedAgentInputSource::Directory(path) => {
            discover_directory(root.as_ref(), &path, limits)
        }
    }
}

/// Acquire and content-classify one strict recorded-agent input without a
/// caller-side read followed by a second path open.
///
/// A regular JSON object with a top-level event stream is treated as a
/// recording; manifest task arrays remain distinct. A recognized compression
/// frame unambiguously denotes a recording container because manifests are
/// JSON-only.
pub fn discover_recorded_agent_input_auto(
    replay_root: Option<&Path>,
    source: &Path,
) -> Result<ValidatedRecordedAgentCorpus, RecordedAgentInputError> {
    discover_recorded_agent_input_auto_with_limits(
        replay_root,
        source,
        AcquisitionLimits::default(),
    )
}

pub(super) fn discover_recorded_agent_input_auto_with_limits(
    replay_root: Option<&Path>,
    source: &Path,
    limits: AcquisitionLimits,
) -> Result<ValidatedRecordedAgentCorpus, RecordedAgentInputError> {
    let root = replay_root.map(acquire_root).transpose()?;
    #[cfg(any(unix, windows))]
    let (root_directory, source_file, path) =
        open_source_nofollow(root.as_ref(), source, "recorded-agent source")?;
    #[cfg(any(unix, windows))]
    let metadata = source_file.metadata().map_err(|error| {
        RecordedAgentInputError(format!(
            "{}: cannot inspect source: {error}",
            path.display()
        ))
    })?;
    #[cfg(any(
        windows,
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "openbsd",
        target_os = "netbsd"
    ))]
    if metadata.is_dir() {
        return discover_directory_from_handle(source_file, path, limits);
    }
    #[cfg(all(
        unix,
        not(any(
            target_os = "linux",
            target_os = "android",
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "dragonfly",
            target_os = "openbsd",
            target_os = "netbsd"
        ))
    ))]
    if metadata.is_dir() {
        return Err(RecordedAgentInputError(format!(
            "{}: secure recorded-agent directory acquisition is unavailable on this platform",
            path.display()
        )));
    }
    #[cfg(any(unix, windows))]
    if !metadata.is_file() {
        return Err(RecordedAgentInputError(format!(
            "{}: source must be a regular file",
            path.display()
        )));
    }
    #[cfg(any(unix, windows))]
    let (source_bytes, source_kind) =
        read_auto_source_staged(source_file, &path, metadata.len(), limits)?;
    #[cfg(not(any(unix, windows)))]
    let (path, source_bytes, source_kind) = unsupported_acquisition(source)?;
    if is_compressed_recording(&source_bytes) {
        ensure_recording_count_available(&path, limits)?;
        ensure_single_source_bytes(source_bytes.len(), &path, limits)?;
        let bytes = decode_recording_bytes_with_limit(
            &path,
            source_bytes,
            limits
                .max_recording_decompressed_bytes
                .min(limits.max_corpus_decompressed_bytes),
        )?;
        return finish(
            None,
            None,
            vec![decode_trace_from_bytes(path, bytes, None)?],
        );
    }
    reject_lfs_pointer(&path, &source_bytes)?;
    if source_kind == RecordedAgentSourceKind::Recording {
        ensure_recording_count_available(&path, limits)?;
        ensure_single_source_bytes(source_bytes.len(), &path, limits)?;
        let source_bytes = decode_recording_bytes_with_limit(
            &path,
            source_bytes,
            limits
                .max_recording_decompressed_bytes
                .min(limits.max_corpus_decompressed_bytes),
        )?;
        return finish(
            None,
            None,
            vec![decode_trace_from_bytes(path, source_bytes, None)?],
        );
    }
    let root = root.ok_or_else(|| {
        RecordedAgentInputError(format!(
            "{}: replay_root is required for a replay manifest",
            path.display()
        ))
    })?;
    if source_bytes.len() > limits.max_manifest_source_bytes {
        return Err(RecordedAgentInputError(format!(
            "{}: manifest exceeds acquisition size limit",
            path.display()
        )));
    }
    let manifest = parse_manifest_input(&source_bytes, &path, &root.path)?;
    #[cfg(any(unix, windows))]
    {
        discover_manifest_input_at_root(
            &root.path,
            Some(&root_directory),
            &source_bytes,
            manifest,
            &path,
            limits,
        )
    }
    #[cfg(not(any(unix, windows)))]
    {
        discover_manifest_input_at_root(&root.path, None, &source_bytes, manifest, &path, limits)
    }
}

/// Decode and validate one explicit recording from already-opened source bytes.
///
/// This keeps callers that must bind an identity to a no-follow file descriptor from reopening the
/// path between their bounded read and strict Mini-SWE validation. `path` is diagnostic metadata
/// only; this function performs no filesystem access.
pub fn discover_recorded_agent_recording_bytes(
    path: PathBuf,
    source_bytes: Vec<u8>,
) -> Result<ValidatedRecordedAgentCorpus, RecordedAgentInputError> {
    let bytes =
        decode_recording_bytes_with_limit(&path, source_bytes, MAX_RECORDING_DECOMPRESSED_BYTES)?;
    let trace = decode_trace_from_bytes(path, bytes, None)?;
    finish(None, None, vec![trace])
}

fn discover_manifest(
    root: Option<&AcquisitionRoot>,
    source: &Path,
    limits: AcquisitionLimits,
) -> Result<ValidatedRecordedAgentCorpus, RecordedAgentInputError> {
    let root = root.ok_or_else(|| {
        RecordedAgentInputError(format!(
            "{}: replay_root is required for a replay manifest",
            source.display()
        ))
    })?;
    #[cfg(any(unix, windows))]
    let (root_directory, manifest_file, manifest_path) =
        open_source_nofollow(Some(root), source, "manifest source")?;
    #[cfg(any(unix, windows))]
    let manifest_bytes = read_bounded_open_file(
        manifest_file,
        &manifest_path,
        limits.max_manifest_source_bytes,
    )?;
    #[cfg(not(any(unix, windows)))]
    let (manifest_path, manifest_bytes) = unsupported_acquisition(source)?;
    reject_lfs_pointer(&manifest_path, &manifest_bytes)?;
    let manifest = parse_manifest_input(&manifest_bytes, &manifest_path, &root.path)?;

    #[cfg(any(unix, windows))]
    {
        discover_manifest_input_at_root(
            &root.path,
            Some(&root_directory),
            &manifest_bytes,
            manifest,
            &manifest_path,
            limits,
        )
    }
    #[cfg(not(any(unix, windows)))]
    {
        discover_manifest_input_at_root(
            &root.path,
            None,
            &manifest_bytes,
            manifest,
            &manifest_path,
            limits,
        )
    }
}

/// Discover an explicit replay root selected by trusted manifest bytes.
pub(crate) fn discover_manifest_bytes(
    replay_root: &Path,
    manifest_bytes: &[u8],
    manifest_path: &Path,
) -> Result<ValidatedRecordedAgentCorpus, RecordedAgentInputError> {
    let root = acquire_root(replay_root)?;
    let manifest = parse_manifest_input(manifest_bytes, manifest_path, &root.path)?;
    #[cfg(any(unix, windows))]
    {
        discover_manifest_input_at_root(
            &root.path,
            Some(&root.directory),
            manifest_bytes,
            manifest,
            manifest_path,
            AcquisitionLimits::default(),
        )
    }
    #[cfg(not(any(unix, windows)))]
    {
        discover_manifest_input_at_root(
            &root.path,
            None,
            manifest_bytes,
            manifest,
            manifest_path,
            AcquisitionLimits::default(),
        )
    }
}

/// Parse and validate strict manifest bytes without resolving any recording path.
pub(crate) fn parse_manifest_bytes(
    bytes: &[u8],
    path: &Path,
) -> Result<RecordedAgentReplayManifest, RecordedAgentInputError> {
    reject_lfs_pointer(path, bytes)?;
    let manifest = serde_json::from_slice(bytes).map_err(|error| {
        RecordedAgentInputError(format!(
            "{}: invalid replay manifest: {error}",
            path.display()
        ))
    })?;
    validate_manifest(&manifest, path)?;
    Ok(manifest)
}

/// Select a closed external suite before parsing a strict native manifest.
///
/// A matching external suite owns only recording selection; its source
/// defaults and aggregate never reach native manifest validation. Manifests
/// without that closed suite signature continue through strict native parsing
/// and retain their full authoritative contract.
fn parse_manifest_input(
    bytes: &[u8],
    manifest_path: &Path,
    replay_root: &Path,
) -> Result<ParsedManifestInput, RecordedAgentInputError> {
    // The strict native parser normally performs this check. Keep it ahead of
    // structural selection so a Git LFS pointer can never be reclassified as
    // a suite envelope.
    reject_lfs_pointer(manifest_path, bytes)?;
    if let Some(manifest) = detect_and_select_suite_manifest(bytes, manifest_path, replay_root)? {
        return Ok(ParsedManifestInput::Suite(manifest));
    }
    parse_manifest_bytes(bytes, manifest_path)
        .map(|manifest| ParsedManifestInput::Native(Box::new(manifest)))
}

fn discover_manifest_input_at_root(
    root: &Path,
    #[cfg(any(unix, windows))] root_directory: Option<&fs::File>,
    #[cfg(not(any(unix, windows)))] root_directory: Option<&fs::File>,
    manifest_bytes: &[u8],
    manifest: ParsedManifestInput,
    manifest_path: &Path,
    limits: AcquisitionLimits,
) -> Result<ValidatedRecordedAgentCorpus, RecordedAgentInputError> {
    match manifest {
        ParsedManifestInput::Native(manifest) => discover_manifest_at_root(
            root,
            root_directory,
            manifest_bytes,
            *manifest,
            manifest_path,
            limits,
        ),
        ParsedManifestInput::Suite(manifest) => discover_suite_manifest_at_root(
            root,
            root_directory,
            manifest_bytes,
            manifest,
            manifest_path,
            limits,
        ),
    }
}

fn discover_manifest_at_root(
    root: &Path,
    #[cfg(any(unix, windows))] root_directory: Option<&fs::File>,
    #[cfg(not(any(unix, windows)))] _root_directory: Option<&fs::File>,
    manifest_bytes: &[u8],
    manifest: RecordedAgentReplayManifest,
    manifest_path: &Path,
    limits: AcquisitionLimits,
) -> Result<ValidatedRecordedAgentCorpus, RecordedAgentInputError> {
    if manifest.tasks.len() > limits.max_corpus_recordings {
        return Err(RecordedAgentInputError(format!(
            "{}: replay manifest exceeds recording count limit",
            manifest_path.display()
        )));
    }
    let mut identities = HashSet::new();
    let mut paths = HashSet::new();
    let mut traces = Vec::with_capacity(manifest.tasks.len());
    let mut corpus_source_bytes = 0usize;
    let mut corpus_decompressed_bytes = 0usize;
    for task in &manifest.tasks {
        let identity_key = format!("{}:{}", task.identity.adapter, task.identity.task_id);
        if !identities.insert(identity_key.clone()) {
            return Err(RecordedAgentInputError(format!(
                "{}: duplicate replay task identity {identity_key:?}",
                manifest_path.display()
            )));
        }
        let recording_path = Path::new(&task.recording);
        if recording_path.is_absolute()
            || recording_path
                .components()
                .any(|component| matches!(component, Component::ParentDir))
        {
            return Err(RecordedAgentInputError(format!(
                "{}: recording {:?} escapes replay_root",
                manifest_path.display(),
                task.recording
            )));
        }
        #[cfg(any(unix, windows))]
        let path = root.join(normalize_relative_path(
            recording_path,
            recording_path,
            "manifest recording",
        )?);
        #[cfg(not(any(unix, windows)))]
        let path = root.join(recording_path);
        if !paths.insert(path.clone()) {
            return Err(RecordedAgentInputError(format!(
                "{}: duplicate resolved recording path {}",
                manifest_path.display(),
                path.display()
            )));
        }
        let remaining_source_bytes = limits
            .max_corpus_source_bytes
            .saturating_sub(corpus_source_bytes);
        let recording_source_limit = limits
            .max_recording_source_bytes
            .min(remaining_source_bytes);
        #[cfg(any(unix, windows))]
        let trace_result = decode_trace_from_root(
            root,
            root_directory.ok_or_else(|| {
                RecordedAgentInputError(format!(
                    "{}: secure manifest acquisition lacks a root descriptor",
                    manifest_path.display()
                ))
            })?,
            path,
            Some(task.identity.clone()),
            AcquisitionLimits {
                max_recording_source_bytes: recording_source_limit,
                max_recording_decompressed_bytes: limits.max_recording_decompressed_bytes.min(
                    limits
                        .max_corpus_decompressed_bytes
                        .saturating_sub(corpus_decompressed_bytes),
                ),
                ..limits
            },
        );
        #[cfg(not(any(unix, windows)))]
        let trace_result = unsupported_acquisition(&path);
        let trace = trace_result.map_err(|error| {
            if recording_source_limit < limits.max_recording_source_bytes
                && error.0.contains("source exceeds acquisition size limit")
            {
                aggregate_limit_error(manifest_path, "source")
            } else {
                error
            }
        })?;
        charge_corpus_bytes(
            &mut corpus_source_bytes,
            trace.1,
            limits.max_corpus_source_bytes,
            manifest_path,
            "source",
        )?;
        charge_corpus_bytes(
            &mut corpus_decompressed_bytes,
            trace.2,
            limits.max_corpus_decompressed_bytes,
            manifest_path,
            "decompressed",
        )?;
        traces.push(trace.0);
    }
    let manifest_digest = blake3::hash(manifest_bytes).to_hex().to_string();
    finish(Some(manifest), Some(manifest_digest), traces)
}

/// Decode recordings selected by an accepted external suite.
///
/// The envelope's defaults and aggregate are intentionally absent from the
/// resulting corpus. Only the selected, independently validated recordings,
/// their source order, and their digests enter replay state.
fn discover_suite_manifest_at_root(
    root: &Path,
    #[cfg(any(unix, windows))] root_directory: Option<&fs::File>,
    #[cfg(not(any(unix, windows)))] _root_directory: Option<&fs::File>,
    manifest_bytes: &[u8],
    manifest: SelectedSuiteManifest,
    manifest_path: &Path,
    limits: AcquisitionLimits,
) -> Result<ValidatedRecordedAgentCorpus, RecordedAgentInputError> {
    if manifest.tasks.len() > limits.max_corpus_recordings {
        return Err(RecordedAgentInputError(format!(
            "{}: suite manifest exceeds recording count limit",
            manifest_path.display()
        )));
    }
    let mut identities = HashSet::new();
    let mut paths = HashSet::new();
    let mut traces = Vec::with_capacity(manifest.tasks.len());
    let mut corpus_source_bytes = 0usize;
    let mut corpus_decompressed_bytes = 0usize;
    for task in manifest.tasks {
        let identity_key = format!("{}:{}", task.identity.adapter, task.identity.task_id);
        if !identities.insert(identity_key.clone()) {
            return Err(RecordedAgentInputError(format!(
                "{}: duplicate replay task identity {identity_key:?}",
                manifest_path.display()
            )));
        }
        #[cfg(any(unix, windows))]
        let recording_path =
            normalize_relative_path(&task.recording, manifest_path, "suite manifest recording")?;
        #[cfg(not(any(unix, windows)))]
        let recording_path = task.recording.clone();
        let path = root.join(recording_path);
        if !paths.insert(path.clone()) {
            return Err(RecordedAgentInputError(format!(
                "{}: duplicate resolved recording path {}",
                manifest_path.display(),
                path.display()
            )));
        }
        let remaining_source_bytes = limits
            .max_corpus_source_bytes
            .saturating_sub(corpus_source_bytes);
        let recording_source_limit = limits
            .max_recording_source_bytes
            .min(remaining_source_bytes);
        #[cfg(any(unix, windows))]
        let trace_result = decode_trace_from_root(
            root,
            root_directory.ok_or_else(|| {
                RecordedAgentInputError(format!(
                    "{}: secure suite acquisition lacks a root descriptor",
                    manifest_path.display()
                ))
            })?,
            path,
            Some(task.identity),
            AcquisitionLimits {
                max_recording_source_bytes: recording_source_limit,
                max_recording_decompressed_bytes: limits.max_recording_decompressed_bytes.min(
                    limits
                        .max_corpus_decompressed_bytes
                        .saturating_sub(corpus_decompressed_bytes),
                ),
                ..limits
            },
        );
        #[cfg(not(any(unix, windows)))]
        let trace_result = unsupported_acquisition(&path);
        let trace = trace_result.map_err(|error| {
            if recording_source_limit < limits.max_recording_source_bytes
                && error.0.contains("source exceeds acquisition size limit")
            {
                aggregate_limit_error(manifest_path, "source")
            } else {
                error
            }
        })?;
        charge_corpus_bytes(
            &mut corpus_source_bytes,
            trace.1,
            limits.max_corpus_source_bytes,
            manifest_path,
            "source",
        )?;
        charge_corpus_bytes(
            &mut corpus_decompressed_bytes,
            trace.2,
            limits.max_corpus_decompressed_bytes,
            manifest_path,
            "decompressed",
        )?;
        traces.push(trace.0);
    }
    let manifest_digest = blake3::hash(manifest_bytes).to_hex().to_string();
    finish(None, Some(manifest_digest), traces)
}

#[cfg(any(
    windows,
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "dragonfly",
    target_os = "openbsd",
    target_os = "netbsd"
))]
fn discover_directory(
    root: Option<&AcquisitionRoot>,
    source: &Path,
    limits: AcquisitionLimits,
) -> Result<ValidatedRecordedAgentCorpus, RecordedAgentInputError> {
    let (_, directory_handle, directory) =
        open_source_nofollow(root, source, "recording directory")?;
    let metadata = directory_handle.metadata().map_err(|error| {
        RecordedAgentInputError(format!(
            "{}: cannot inspect recording directory: {error}",
            directory.display()
        ))
    })?;
    if !metadata.is_dir() {
        return Err(RecordedAgentInputError(format!(
            "{}: recording directory must be a directory",
            directory.display()
        )));
    }
    discover_directory_from_handle(directory_handle, directory, limits)
}

#[cfg(any(
    windows,
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "dragonfly",
    target_os = "openbsd",
    target_os = "netbsd"
))]
fn discover_directory_from_handle(
    directory_handle: fs::File,
    directory: PathBuf,
    limits: AcquisitionLimits,
) -> Result<ValidatedRecordedAgentCorpus, RecordedAgentInputError> {
    let entries = read_directory_entries_nofollow(&directory_handle, &directory)?;

    let mut traces = Vec::new();
    let mut directory_source_bytes = 0usize;
    let mut directory_decompressed_bytes = 0usize;
    for entry in entries {
        let path = directory.join(&entry);
        if !is_recording_name(Path::new(&entry)) {
            continue;
        }
        let remaining_source_bytes = limits
            .max_corpus_source_bytes
            .saturating_sub(directory_source_bytes);
        let recording_source_limit = limits
            .max_recording_source_bytes
            .min(remaining_source_bytes);
        let Some(source_bytes) =
            read_bounded_regular_file_at(&directory_handle, &entry, &path, recording_source_limit)
                .map_err(|error| {
                    if recording_source_limit < limits.max_recording_source_bytes
                        && error.0.contains("source exceeds acquisition size limit")
                    {
                        aggregate_limit_error(&directory, "source")
                    } else {
                        error
                    }
                })?
        else {
            continue;
        };
        charge_corpus_bytes(
            &mut directory_source_bytes,
            source_bytes.len(),
            limits.max_corpus_source_bytes,
            &directory,
            "source",
        )?;
        let bytes = decode_recording_bytes_with_limit(
            &path,
            source_bytes,
            limits.max_recording_decompressed_bytes.min(
                limits
                    .max_corpus_decompressed_bytes
                    .saturating_sub(directory_decompressed_bytes),
            ),
        )?;
        charge_corpus_bytes(
            &mut directory_decompressed_bytes,
            bytes.len(),
            limits.max_corpus_decompressed_bytes,
            &directory,
            "decompressed",
        )?;
        if classify_recorded_agent_source(&bytes, &path)? != RecordedAgentSourceKind::Recording {
            continue;
        }
        if traces.len() == limits.max_corpus_recordings {
            return Err(RecordedAgentInputError(format!(
                "{}: recorded-agent directory exceeds recording count limit",
                directory.display()
            )));
        }
        traces.push(decode_trace_from_bytes(path, bytes, None)?);
    }
    finish(None, None, traces)
}

#[cfg(not(any(
    windows,
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "dragonfly",
    target_os = "openbsd",
    target_os = "netbsd"
)))]
fn discover_directory(
    _root: Option<&AcquisitionRoot>,
    source: &Path,
    _limits: AcquisitionLimits,
) -> Result<ValidatedRecordedAgentCorpus, RecordedAgentInputError> {
    Err(RecordedAgentInputError(format!(
        "{}: secure recorded-agent acquisition is unavailable on this platform",
        source.display()
    )))
}

fn finish(
    manifest: Option<RecordedAgentReplayManifest>,
    manifest_digest: Option<String>,
    traces: Vec<ValidatedRecordedAgentTrace>,
) -> Result<ValidatedRecordedAgentCorpus, RecordedAgentInputError> {
    if traces.is_empty() {
        return Err(RecordedAgentInputError(
            "recorded-agent input contains no recordings".into(),
        ));
    }
    let mut trace_ids = HashSet::new();
    let mut recording_digests = BTreeMap::new();
    let mut shape = ExpectedCorpusShape {
        total_isl: 0,
        isl_delta: 0,
        peak_isl: 0,
        total_osl: 0,
        model_calls: 0,
        tool_calls: 0,
        tool_duration_ms: 0.0,
        max_tool_call_duration_ms: 0.0,
        timed_out_tool_calls: 0,
    };
    for trace in &traces {
        if !trace_ids.insert(trace.trace_id.clone()) {
            return Err(RecordedAgentInputError(format!(
                "{}: duplicate resolved trace id {:?}",
                trace.path.display(),
                trace.trace_id
            )));
        }
        let digest_key = trace.identity.as_ref().map_or_else(
            || trace.trace_id.clone(),
            |identity| format!("{}:{}", identity.adapter, identity.task_id),
        );
        recording_digests.insert(digest_key, trace.digest.clone());
        merge_shape(&mut shape, trace)?;
    }
    if let Some(manifest) = &manifest {
        compare_shape(&manifest.aggregate, &shape)?;
    }
    Ok(ValidatedRecordedAgentCorpus {
        manifest,
        manifest_digest,
        traces,
        shape,
        recording_digests,
    })
}

#[cfg(any(unix, windows))]
fn decode_trace_from_root(
    root: &Path,
    root_directory: &fs::File,
    path: PathBuf,
    identity: Option<ReplayTaskIdentity>,
    limits: AcquisitionLimits,
) -> Result<(ValidatedRecordedAgentTrace, usize, usize), RecordedAgentInputError> {
    let relative = path.strip_prefix(root).map_err(|_| {
        RecordedAgentInputError(format!("{}: recording escapes replay_root", path.display()))
    })?;
    let source_bytes = read_bounded_regular_file_beneath(
        root_directory,
        relative,
        &path,
        limits.max_recording_source_bytes,
    )?;
    let source_len = source_bytes.len();
    let bytes = decode_recording_bytes_with_limit(
        &path,
        source_bytes,
        limits.max_recording_decompressed_bytes,
    )?;
    let decompressed_len = bytes.len();
    let trace = decode_trace_from_bytes(path, bytes, identity)?;
    Ok((trace, source_len, decompressed_len))
}

fn decode_trace_from_bytes(
    path: PathBuf,
    bytes: Vec<u8>,
    identity: Option<ReplayTaskIdentity>,
) -> Result<ValidatedRecordedAgentTrace, RecordedAgentInputError> {
    let recording: RecordedAgentRecording = serde_json::from_slice(&bytes).map_err(|error| {
        RecordedAgentInputError(format!(
            "{}: invalid recording JSON: {error}",
            path.display()
        ))
    })?;
    let trace_id = resolve_trace_id(&recording, &path).ok_or_else(|| {
        RecordedAgentInputError(format!("{}: recording has no trace id", path.display()))
    })?;
    let environment_hint = resolve_image(&recording).map(RecordedEnvironmentHint::ContainerImage);
    let (model_actions, action_evidence) = validate_events(&recording, &trace_id, &path)?;
    let contract = CanonicalRecordedReplayContract::from_discovery(
        model_actions,
        action_evidence,
        environment_hint,
    )
    .map_err(|detail| {
        RecordedAgentInputError(format!("{}: trace {trace_id:?}: {detail}", path.display()))
    })?;
    Ok(ValidatedRecordedAgentTrace {
        trace_id,
        identity,
        path,
        digest: blake3::hash(&bytes).to_hex().to_string(),
        recording,
        contract,
    })
}

/// Whether `bytes` open a compressed recording container.
///
/// A manifest is JSON-only, so any recognized frame magic unambiguously
/// denotes a recording and skips content classification. Sniffing the frame
/// rather than one specific codec keeps a newly supported container from
/// falling through to a JSON parse of its compressed bytes.
fn is_compressed_recording(bytes: &[u8]) -> bool {
    FrameEncoding::sniff(bytes).is_compressed()
}

pub(super) fn decode_recording_bytes_with_limit(
    path: &Path,
    source_bytes: Vec<u8>,
    maximum_decompressed_bytes: usize,
) -> Result<Vec<u8>, RecordedAgentInputError> {
    match FrameEncoding::sniff(&source_bytes) {
        FrameEncoding::Gzip => bounded_decode(
            path,
            "gzip",
            MultiGzDecoder::new(source_bytes.as_slice()),
            maximum_decompressed_bytes,
        ),
        // `Decoder` concatenates frames until EOF, matching the multi-member
        // gzip behaviour.
        FrameEncoding::Zstd => bounded_zstd_decode(path, &source_bytes, maximum_decompressed_bytes),
        FrameEncoding::None => {
            if source_bytes.len() > maximum_decompressed_bytes {
                return Err(RecordedAgentInputError(format!(
                    "{}: recording exceeds decompressed size limit",
                    path.display()
                )));
            }
            reject_lfs_pointer(path, &source_bytes)?;
            Ok(source_bytes)
        }
    }
}

/// Largest output a decoder reserves from a frame's declared decompressed size.
///
/// The declared size is an untrusted frame header field: a tiny frame can claim
/// an enormous expansion. A reservation is only a capacity hint, so it is
/// clamped to what the compressed source could plausibly expand to. Without the
/// clamp, a 100-byte frame declaring the acquisition cap would reserve the whole
/// cap before the bounded read had produced a single byte.
const DECODE_RESERVATION_EXPANSION: usize = 64;

/// Decode one zstd recording, bounded by `maximum_decompressed_bytes`.
///
/// `Decoder::new` wraps the source in a `BufReader` sized for one streaming
/// input block (`zstd_safe::DCtx::in_size`, 128 KiB) on every call, which a
/// recording of a few kilobytes pays in full. A byte slice is already a
/// `BufRead`, so the decoder reads it directly. The frame's declared output size
/// then reserves the result once instead of regrowing it per decoded block.
fn bounded_zstd_decode(
    path: &Path,
    source: &[u8],
    maximum_decompressed_bytes: usize,
) -> Result<Vec<u8>, RecordedAgentInputError> {
    let invalid = |error: std::io::Error| {
        RecordedAgentInputError(format!(
            "{}: invalid zstd recording: {error}",
            path.display()
        ))
    };
    let mut bytes = Vec::with_capacity(zstd_output_reservation(source, maximum_decompressed_bytes));
    zstd::stream::read::Decoder::with_buffer(source)
        .map_err(invalid)?
        .take(maximum_decompressed_bytes as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(invalid)?;
    if bytes.len() > maximum_decompressed_bytes {
        return Err(RecordedAgentInputError(format!(
            "{}: zstd recording exceeds decompressed size limit",
            path.display()
        )));
    }
    reject_lfs_pointer(path, &bytes)?;
    Ok(bytes)
}

/// Output capacity to reserve for one zstd source.
///
/// Zero when the frame declares no size, so the bounded read grows the vector
/// as it goes.
fn zstd_output_reservation(source: &[u8], maximum_decompressed_bytes: usize) -> usize {
    let declared = zstd::zstd_safe::get_frame_content_size(source)
        .ok()
        .flatten()
        .and_then(|size| usize::try_from(size).ok());
    declared.map_or(0, |size| {
        size.min(maximum_decompressed_bytes)
            .min(source.len().saturating_mul(DECODE_RESERVATION_EXPANSION))
    })
}

/// Decode a compressed recording, bounded by `maximum_decompressed_bytes`.
///
/// The cap is enforced by reading one byte past it, so a frame that would
/// expand far beyond the limit still stops early rather than allocating the
/// whole expansion first.
fn bounded_decode(
    path: &Path,
    label: &str,
    decoder: impl Read,
    maximum_decompressed_bytes: usize,
) -> Result<Vec<u8>, RecordedAgentInputError> {
    let mut bytes = Vec::new();
    decoder
        .take(maximum_decompressed_bytes as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| {
            RecordedAgentInputError(format!(
                "{}: invalid {label} recording: {error}",
                path.display()
            ))
        })?;
    if bytes.len() > maximum_decompressed_bytes {
        return Err(RecordedAgentInputError(format!(
            "{}: {label} recording exceeds decompressed size limit",
            path.display()
        )));
    }
    reject_lfs_pointer(path, &bytes)?;
    Ok(bytes)
}

fn classify_recorded_agent_source(
    bytes: &[u8],
    path: &Path,
) -> Result<RecordedAgentSourceKind, RecordedAgentInputError> {
    let probe: RecordedAgentSourceProbe = serde_json::from_slice(bytes).map_err(|error| {
        RecordedAgentInputError(format!(
            "{}: invalid recorded-agent JSON: {error}",
            path.display()
        ))
    })?;
    if probe.tasks.is_some() {
        return if probe.events.is_some() {
            Err(RecordedAgentInputError(format!(
                "{}: recorded-agent JSON ambiguously declares tasks and events",
                path.display()
            )))
        } else {
            Ok(RecordedAgentSourceKind::Manifest)
        };
    }
    if probe.events.is_some()
        || probe
            .format
            .as_ref()
            .and_then(Value::as_str)
            .is_some_and(|format| format.starts_with("mini-swe-agent-recording-"))
    {
        Ok(RecordedAgentSourceKind::Recording)
    } else {
        Ok(RecordedAgentSourceKind::Unknown)
    }
}

fn classify_auto_source(
    bytes: &[u8],
    path: &Path,
    maximum_manifest_bytes: usize,
) -> Result<RecordedAgentSourceKind, RecordedAgentInputError> {
    if bytes.len() <= maximum_manifest_bytes {
        return classify_recorded_agent_source(bytes, path);
    }

    // Only inspect the manifest-sized prefix until it structurally indicates a
    // recording. This prevents an oversized hostile manifest from forcing a
    // scan up to the larger recording-source limit. Once `events` is observed,
    // full recording classification below still rejects a later `tasks` key.
    let observed = Cell::new(StructuralSourceKind::Unknown);
    let mut deserializer = serde_json::Deserializer::from_slice(&bytes[..maximum_manifest_bytes]);
    let _ = deserializer.deserialize_map(SourceKindStructuralVisitor {
        observed: &observed,
    });
    match observed.get() {
        StructuralSourceKind::Recording => Ok(RecordedAgentSourceKind::Recording),
        StructuralSourceKind::Manifest => Ok(RecordedAgentSourceKind::Manifest),
        StructuralSourceKind::Ambiguous => Err(RecordedAgentInputError(format!(
            "{}: recorded-agent JSON ambiguously declares tasks and events",
            path.display()
        ))),
        StructuralSourceKind::Unknown => Ok(RecordedAgentSourceKind::Unknown),
    }
}

struct SourceKindStructuralVisitor<'a> {
    observed: &'a Cell<StructuralSourceKind>,
}

impl<'de> Visitor<'de> for SourceKindStructuralVisitor<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a recorded-agent JSON object prefix")
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        while let Some(key) = map.next_key::<String>()? {
            match key.as_str() {
                "tasks" => {
                    self.observed.set(
                        self.observed
                            .get()
                            .observe(RecordedAgentSourceKind::Manifest),
                    );
                    map.next_value::<IgnoredAny>()?;
                }
                "events" => {
                    self.observed.set(
                        self.observed
                            .get()
                            .observe(RecordedAgentSourceKind::Recording),
                    );
                    map.next_value::<IgnoredAny>()?;
                }
                "format" => {
                    let format = map.next_value::<Value>()?;
                    if format
                        .as_str()
                        .is_some_and(|format| format.starts_with("mini-swe-agent-recording-"))
                    {
                        self.observed.set(
                            self.observed
                                .get()
                                .observe(RecordedAgentSourceKind::Recording),
                        );
                    }
                }
                _ => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok(())
    }
}

fn ensure_recording_count_available(
    path: &Path,
    limits: AcquisitionLimits,
) -> Result<(), RecordedAgentInputError> {
    if limits.max_corpus_recordings == 0 {
        return Err(RecordedAgentInputError(format!(
            "{}: recorded-agent corpus exceeds recording count limit",
            path.display()
        )));
    }
    Ok(())
}

fn ensure_single_source_bytes(
    acquired: usize,
    path: &Path,
    limits: AcquisitionLimits,
) -> Result<(), RecordedAgentInputError> {
    if acquired > limits.max_corpus_source_bytes {
        return Err(aggregate_limit_error(path, "source"));
    }
    Ok(())
}

fn map_single_source_limit(
    error: RecordedAgentInputError,
    path: &Path,
    limits: AcquisitionLimits,
) -> RecordedAgentInputError {
    if limits.max_corpus_source_bytes < limits.max_recording_source_bytes
        && error.0.contains("source exceeds acquisition size limit")
    {
        aggregate_limit_error(path, "source")
    } else {
        error
    }
}

fn charge_corpus_bytes(
    total: &mut usize,
    acquired: usize,
    maximum: usize,
    path: &Path,
    kind: &str,
) -> Result<(), RecordedAgentInputError> {
    let Some(next) = total.checked_add(acquired) else {
        return Err(aggregate_limit_error(path, kind));
    };
    if next > maximum {
        return Err(aggregate_limit_error(path, kind));
    }
    *total = next;
    Ok(())
}

fn aggregate_limit_error(path: &Path, kind: &str) -> RecordedAgentInputError {
    RecordedAgentInputError(format!(
        "{}: recorded-agent corpus exceeds aggregate acquisition size limit for {kind} bytes",
        path.display()
    ))
}

fn reject_lfs_pointer(path: &Path, bytes: &[u8]) -> Result<(), RecordedAgentInputError> {
    if bytes.starts_with(b"version https://git-lfs.github.com/spec/v1\n") {
        return Err(RecordedAgentInputError(format!(
            "{}: Git LFS pointer is not materialized recording content",
            path.display()
        )));
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn unsupported_acquisition<T>(path: &Path) -> Result<T, RecordedAgentInputError> {
    Err(RecordedAgentInputError(format!(
        "{}: secure recorded-agent acquisition is unavailable on this platform",
        path.display()
    )))
}

#[cfg(unix)]
fn read_bounded_regular_file_at(
    directory: &fs::File,
    name: &std::ffi::OsStr,
    path: &Path,
    maximum: usize,
) -> Result<Option<Vec<u8>>, RecordedAgentInputError> {
    let file = match openat_nofollow(directory.as_raw_fd(), name, libc::O_RDONLY, path) {
        Ok(file) => file,
        Err(_) if component_is_skippable_nonregular(directory.as_raw_fd(), name) => {
            return Ok(None);
        }
        Err(error) => return Err(error),
    };
    read_bounded_directory_candidate(file, path, maximum)
}

#[cfg(windows)]
fn read_bounded_regular_file_at(
    directory: &fs::File,
    name: &std::ffi::OsStr,
    path: &Path,
    maximum: usize,
) -> Result<Option<Vec<u8>>, RecordedAgentInputError> {
    let file = windows::open_beneath(directory, Path::new(name), None).map_err(|error| {
        RecordedAgentInputError(format!("{}: cannot open source: {error}", path.display()))
    })?;
    read_bounded_directory_candidate(file, path, maximum)
}

#[cfg(any(unix, windows))]
fn read_bounded_directory_candidate(
    file: fs::File,
    path: &Path,
    maximum: usize,
) -> Result<Option<Vec<u8>>, RecordedAgentInputError> {
    let metadata = file.metadata().map_err(|error| {
        RecordedAgentInputError(format!(
            "{}: cannot inspect source: {error}",
            path.display()
        ))
    })?;
    if !metadata.is_file() {
        return Ok(None);
    }
    read_bounded_open_file(file, path, maximum).map(Some)
}

#[cfg(any(unix, windows))]
fn read_bounded_regular_file_beneath(
    root: &fs::File,
    relative: &Path,
    path: &Path,
    maximum: usize,
) -> Result<Vec<u8>, RecordedAgentInputError> {
    read_bounded_open_file(open_file_beneath(root, relative, path)?, path, maximum)
}

#[cfg(unix)]
fn acquire_hermes_directory(
    directory: fs::File,
    path: PathBuf,
    root: Option<AcquisitionRoot>,
    limits: AcquisitionLimits,
) -> Result<AcquiredHermesSource, RecordedAgentInputError> {
    struct Frame {
        directory: fs::File,
        path: PathBuf,
        relative: PathBuf,
        entries: Vec<std::ffi::OsString>,
        next_entry: usize,
        depth: usize,
    }

    let mut files = Vec::new();
    let mut source_total = 0usize;
    let mut visited_entries = 0usize;
    let entries = read_directory_entries_nofollow(&directory, &path)?;
    let mut stack = vec![Frame {
        directory,
        path: path.clone(),
        relative: PathBuf::new(),
        entries,
        next_entry: 0,
        depth: 0,
    }];
    while let Some(frame) = stack.last_mut() {
        let Some(name) = frame.entries.get(frame.next_entry).cloned() else {
            stack.pop();
            continue;
        };
        frame.next_entry += 1;
        visited_entries = visited_entries.checked_add(1).ok_or_else(|| {
            RecordedAgentInputError(format!(
                "{}: Hermès directory entry count overflow",
                path.display()
            ))
        })?;
        if visited_entries > limits.max_directory_entries {
            return Err(RecordedAgentInputError(format!(
                "{}: Hermès directory exceeds global entry limit",
                path.display()
            )));
        }

        let child_relative = frame.relative.join(&name);
        let child_path = frame.path.join(&name);
        let child = openat_nofollow(
            frame.directory.as_raw_fd(),
            &name,
            libc::O_RDONLY | libc::O_NONBLOCK,
            &child_path,
        )?;
        let metadata = child.metadata().map_err(|error| {
            RecordedAgentInputError(format!(
                "{}: cannot inspect Hermès source: {error}",
                child_path.display()
            ))
        })?;
        if metadata.is_dir() {
            let child_depth = frame.depth.checked_add(1).ok_or_else(|| {
                RecordedAgentInputError(format!(
                    "{}: Hermès directory depth overflow",
                    child_path.display()
                ))
            })?;
            if child_depth > limits.max_directory_depth {
                return Err(RecordedAgentInputError(format!(
                    "{}: Hermès directory exceeds depth limit",
                    child_path.display()
                )));
            }
            let entries = read_directory_entries_nofollow(&child, &child_path)?;
            stack.push(Frame {
                directory: child,
                path: child_path,
                relative: child_relative,
                entries,
                next_entry: 0,
                depth: child_depth,
            });
            continue;
        }
        if !metadata.is_file() {
            return Err(RecordedAgentInputError(format!(
                "{}: Hermès directory contains a non-regular source",
                child_path.display()
            )));
        }
        if !child_path
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("json"))
        {
            continue;
        }
        if files.len() == limits.max_corpus_recordings {
            return Err(RecordedAgentInputError(format!(
                "{}: Hermès directory exceeds recording count limit",
                path.display()
            )));
        }
        let source_limit = limits
            .max_recording_source_bytes
            .min(limits.max_corpus_source_bytes.saturating_sub(source_total));
        let bytes = read_bounded_open_file(child, &child_path, source_limit).map_err(|error| {
            if source_limit < limits.max_recording_source_bytes
                && error.0.contains("source exceeds acquisition size limit")
            {
                aggregate_limit_error(&path, "source")
            } else {
                error
            }
        })?;
        charge_corpus_bytes(
            &mut source_total,
            bytes.len(),
            limits.max_corpus_source_bytes,
            &path,
            "source",
        )?;
        let root_relative_path = root
            .as_ref()
            .and_then(|root| child_path.strip_prefix(&root.path).ok())
            .map(Path::to_path_buf);
        files.push(AcquiredHermesSourceFile {
            path: child_path,
            root_relative_path,
            normalized_name: hermes_normalized_name(&child_relative)?,
            source_digest: blake3::hash(&bytes).to_hex().to_string(),
            bytes,
        });
    }
    files.sort_by(|left, right| left.normalized_name.cmp(&right.normalized_name));
    if files.is_empty() {
        return Err(RecordedAgentInputError(format!(
            "{}: Hermès directory contains no JSON traces",
            path.display()
        )));
    }
    Ok(AcquiredHermesSource::Files { files, root })
}

#[cfg(windows)]
fn acquire_hermes_directory(
    _directory: fs::File,
    path: PathBuf,
    _root: Option<AcquisitionRoot>,
    _limits: AcquisitionLimits,
) -> Result<AcquiredHermesSource, RecordedAgentInputError> {
    Err(RecordedAgentInputError(format!(
        "{}: secure recursive Hermès directory acquisition is unavailable on this platform",
        path.display()
    )))
}

fn hermes_normalized_name(path: &Path) -> Result<String, RecordedAgentInputError> {
    let mut components = Vec::new();
    for component in path.components() {
        let Component::Normal(name) = component else {
            return Err(RecordedAgentInputError(format!(
                "{}: Hermès source has an unsafe path component",
                path.display()
            )));
        };
        let name = name.to_str().ok_or_else(|| {
            RecordedAgentInputError(format!(
                "{}: Hermès source name is not valid UTF-8",
                path.display()
            ))
        })?;
        if name.contains('\\') {
            return Err(RecordedAgentInputError(format!(
                "{}: Hermès source has an unsafe path separator",
                path.display()
            )));
        }
        components.push(name);
    }
    if components.is_empty() {
        return Err(RecordedAgentInputError(
            "Hermès source has an empty name".into(),
        ));
    }
    Ok(components.join("/"))
}

fn hermes_source_file_name(path: &Path) -> Result<String, RecordedAgentInputError> {
    hermes_normalized_name(Path::new(path.file_name().ok_or_else(|| {
        RecordedAgentInputError(format!(
            "{}: Hermès source has no file name",
            path.display()
        ))
    })?))
}

#[cfg(any(unix, windows))]
fn read_auto_source_staged(
    mut file: fs::File,
    path: &Path,
    known_length: u64,
    limits: AcquisitionLimits,
) -> Result<(Vec<u8>, RecordedAgentSourceKind), RecordedAgentInputError> {
    read_auto_source_staged_from_reader(&mut file, path, known_length, limits)
}

#[cfg(any(unix, windows))]
pub(super) fn read_auto_source_staged_from_reader<R: Read>(
    reader: &mut R,
    path: &Path,
    known_length: u64,
    limits: AcquisitionLimits,
) -> Result<(Vec<u8>, RecordedAgentSourceKind), RecordedAgentInputError> {
    let recording_limit = limits
        .max_recording_source_bytes
        .min(limits.max_corpus_source_bytes);
    let prefix_limit = limits.max_manifest_source_bytes.saturating_add(1);
    let mut bytes = Vec::with_capacity(
        usize::try_from(known_length)
            .unwrap_or(prefix_limit)
            .min(prefix_limit),
    );
    reader
        .by_ref()
        .take(prefix_limit as u64)
        .read_to_end(&mut bytes)
        .map_err(|error| {
            RecordedAgentInputError(format!("{}: cannot read source: {error}", path.display()))
        })?;

    let is_compressed = is_compressed_recording(&bytes);
    let mut source_kind = if is_compressed {
        RecordedAgentSourceKind::Recording
    } else {
        reject_lfs_pointer(path, &bytes)?;
        classify_auto_source(&bytes, path, limits.max_manifest_source_bytes)?
    };
    if source_kind == RecordedAgentSourceKind::Unknown
        && bytes.len() > limits.max_manifest_source_bytes
    {
        if known_length > recording_limit as u64 || bytes.len() > recording_limit {
            return Err(map_single_source_limit(
                RecordedAgentInputError(format!(
                    "{}: source exceeds acquisition size limit",
                    path.display()
                )),
                path,
                limits,
            ));
        }
        let remaining = recording_limit
            .saturating_add(1)
            .saturating_sub(bytes.len());
        reader
            .take(remaining as u64)
            .read_to_end(&mut bytes)
            .map_err(|error| {
                RecordedAgentInputError(format!("{}: cannot read source: {error}", path.display()))
            })?;
        if bytes.len() > recording_limit {
            return Err(map_single_source_limit(
                RecordedAgentInputError(format!(
                    "{}: source exceeds acquisition size limit",
                    path.display()
                )),
                path,
                limits,
            ));
        }
        source_kind = classify_recorded_agent_source(&bytes, path)?;
    }
    if source_kind != RecordedAgentSourceKind::Recording {
        if bytes.len() > limits.max_manifest_source_bytes {
            return Err(RecordedAgentInputError(format!(
                "{}: manifest exceeds acquisition size limit",
                path.display()
            )));
        }
        return Ok((bytes, source_kind));
    }

    if known_length > recording_limit as u64 || bytes.len() > recording_limit {
        return Err(map_single_source_limit(
            RecordedAgentInputError(format!(
                "{}: source exceeds acquisition size limit",
                path.display()
            )),
            path,
            limits,
        ));
    }
    let remaining = recording_limit
        .saturating_add(1)
        .saturating_sub(bytes.len());
    reader
        .take(remaining as u64)
        .read_to_end(&mut bytes)
        .map_err(|error| {
            RecordedAgentInputError(format!("{}: cannot read source: {error}", path.display()))
        })?;
    if bytes.len() > recording_limit {
        return Err(map_single_source_limit(
            RecordedAgentInputError(format!(
                "{}: source exceeds acquisition size limit",
                path.display()
            )),
            path,
            limits,
        ));
    }
    let source_kind = if is_compressed {
        source_kind
    } else {
        classify_recorded_agent_source(&bytes, path)?
    };
    Ok((bytes, source_kind))
}

fn read_bounded_open_file(
    file: fs::File,
    path: &Path,
    maximum: usize,
) -> Result<Vec<u8>, RecordedAgentInputError> {
    let metadata = file.metadata().map_err(|error| {
        RecordedAgentInputError(format!(
            "{}: cannot inspect source: {error}",
            path.display()
        ))
    })?;
    if !metadata.is_file() {
        return Err(RecordedAgentInputError(format!(
            "{}: source must be a regular file",
            path.display()
        )));
    }
    use aiperf_core::fsio::artifact_file::BoundedReadError;
    use aiperf_core::fsio::artifact_file::read_open_file_bounded;
    read_open_file_bounded(file, maximum as u64).map_err(|error| match error {
        BoundedReadError::TooLarge { .. } => RecordedAgentInputError(format!(
            "{}: source exceeds acquisition size limit",
            path.display()
        )),
        BoundedReadError::SizeChanged => RecordedAgentInputError(format!(
            "{}: source changed size while being read",
            path.display()
        )),
        BoundedReadError::Open(error)
        | BoundedReadError::Metadata(error)
        | BoundedReadError::Read(error) => {
            RecordedAgentInputError(format!("{}: cannot read source: {error}", path.display()))
        }
    })
}

#[cfg(unix)]
fn open_source_nofollow(
    root: Option<&AcquisitionRoot>,
    source: &Path,
    label: &str,
) -> Result<(fs::File, fs::File, PathBuf), RecordedAgentInputError> {
    let (base, root_directory) = match root {
        Some(root) => (
            root.path.clone(),
            root.directory.try_clone().map_err(|error| {
                RecordedAgentInputError(format!(
                    "{}: cannot duplicate replay root handle: {error}",
                    root.path.display()
                ))
            })?,
        ),
        None if source.is_absolute() => (
            PathBuf::from("/"),
            fs::File::open(Path::new("/")).map_err(|error| {
                RecordedAgentInputError(format!("/: cannot open filesystem root: {error}"))
            })?,
        ),
        None => (
            std::env::current_dir().map_err(|error| {
                RecordedAgentInputError(format!(
                    "{}: cannot identify current directory: {error}",
                    source.display()
                ))
            })?,
            fs::File::open(Path::new(".")).map_err(|error| {
                RecordedAgentInputError(format!(
                    "{}: cannot open current directory: {error}",
                    source.display()
                ))
            })?,
        ),
    };
    let normalized_source;
    let requested_relative = if source.is_absolute() {
        normalized_source = normalize_unix_absolute_path(source, source, label)?;
        normalized_source.strip_prefix(&base).map_err(|_| {
            RecordedAgentInputError(format!(
                "{}: {label} escapes replay_root {}",
                source.display(),
                base.display()
            ))
        })?
    } else {
        source
    };
    let relative = normalize_relative_path(requested_relative, source, label)?;
    let display_path = base.join(&relative);
    let source_file = if relative.as_os_str().is_empty() {
        root_directory.try_clone().map_err(|error| {
            RecordedAgentInputError(format!(
                "{}: cannot duplicate source directory handle: {error}",
                display_path.display()
            ))
        })?
    } else {
        open_file_beneath(&root_directory, &relative, &display_path)?
    };
    Ok((root_directory, source_file, display_path))
}

#[cfg(windows)]
fn open_source_nofollow(
    root: Option<&AcquisitionRoot>,
    source: &Path,
    label: &str,
) -> Result<(fs::File, fs::File, PathBuf), RecordedAgentInputError> {
    let (base, root_directory) = match root {
        Some(root) => (
            root.path.clone(),
            root.directory.try_clone().map_err(|error| {
                RecordedAgentInputError(format!(
                    "{}: cannot duplicate replay root handle: {error}",
                    root.path.display()
                ))
            })?,
        ),
        None if source.is_absolute() => {
            let base = windows::absolute_anchor(source).map_err(|error| {
                RecordedAgentInputError(format!(
                    "{}: {label} has an invalid absolute path: {error}",
                    source.display()
                ))
            })?;
            let directory = windows::open_directory_absolute(&base).map_err(|error| {
                RecordedAgentInputError(format!(
                    "{}: cannot open filesystem root: {error}",
                    source.display()
                ))
            })?;
            (base, directory)
        }
        None => {
            let current = std::env::current_dir().map_err(|error| {
                RecordedAgentInputError(format!(
                    "{}: cannot identify current directory: {error}",
                    source.display()
                ))
            })?;
            let base = windows::normalize_absolute_namespace(&current).map_err(|error| {
                RecordedAgentInputError(format!(
                    "{}: current directory has an invalid absolute path: {error}",
                    source.display()
                ))
            })?;
            let directory = windows::open_current_directory().map_err(|error| {
                RecordedAgentInputError(format!(
                    "{}: cannot open current directory: {error}",
                    source.display()
                ))
            })?;
            (base, directory)
        }
    };
    let normalized_source;
    let requested_relative = if source.is_absolute() {
        normalized_source = windows::normalize_absolute_namespace(source).map_err(|error| {
            RecordedAgentInputError(format!(
                "{}: {label} has an invalid absolute path: {error}",
                source.display()
            ))
        })?;
        normalized_source.strip_prefix(&base).map_err(|_| {
            RecordedAgentInputError(format!(
                "{}: {label} escapes replay_root {}",
                source.display(),
                base.display()
            ))
        })?
    } else {
        source
    };
    let relative = normalize_relative_path(requested_relative, source, label)?;
    let display_path = base.join(&relative);
    let source_file = if relative.as_os_str().is_empty() {
        root_directory.try_clone().map_err(|error| {
            RecordedAgentInputError(format!(
                "{}: cannot duplicate source directory handle: {error}",
                display_path.display()
            ))
        })?
    } else {
        windows::open_beneath(&root_directory, &relative, None).map_err(|error| {
            RecordedAgentInputError(format!(
                "{}: cannot open source: {error}",
                display_path.display()
            ))
        })?
    };
    Ok((root_directory, source_file, display_path))
}

#[cfg(any(unix, windows))]
fn normalize_relative_path(
    path: &Path,
    display_path: &Path,
    label: &str,
) -> Result<PathBuf, RecordedAgentInputError> {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Normal(name) => normalized.push(name),
            Component::CurDir => {}
            _ => {
                return Err(RecordedAgentInputError(format!(
                    "{}: {label} has an invalid component",
                    display_path.display()
                )));
            }
        }
    }
    Ok(normalized)
}

#[cfg(unix)]
fn acquire_root(root: &Path) -> Result<AcquisitionRoot, RecordedAgentInputError> {
    let (path, relative, mut directory) = if root.is_absolute() {
        (
            normalize_unix_root_path(root)?,
            root.strip_prefix(Path::new("/"))
                .unwrap_or(root)
                .to_path_buf(),
            fs::File::open(Path::new("/")).map_err(|error| {
                RecordedAgentInputError(format!(
                    "{}: cannot open filesystem root: {error}",
                    root.display()
                ))
            })?,
        )
    } else {
        let current = std::env::current_dir().map_err(|error| {
            RecordedAgentInputError(format!(
                "{}: cannot identify current directory: {error}",
                root.display()
            ))
        })?;
        (
            normalize_unix_root_path(&current.join(root))?,
            root.to_path_buf(),
            fs::File::open(Path::new(".")).map_err(|error| {
                RecordedAgentInputError(format!(
                    "{}: cannot open current directory: {error}",
                    root.display()
                ))
            })?,
        )
    };
    for component in relative.components() {
        let name = match component {
            Component::Normal(name) => name,
            Component::ParentDir => std::ffi::OsStr::new(".."),
            Component::CurDir => continue,
            _ => {
                return Err(RecordedAgentInputError(format!(
                    "{}: replay root has an invalid component",
                    root.display()
                )));
            }
        };
        directory = openat_nofollow(
            directory.as_raw_fd(),
            name,
            libc::O_RDONLY | libc::O_DIRECTORY,
            root,
        )?;
    }
    Ok(AcquisitionRoot { path, directory })
}

#[cfg(unix)]
fn normalize_unix_root_path(path: &Path) -> Result<PathBuf, RecordedAgentInputError> {
    let mut normalized = PathBuf::from("/");
    for component in path.components() {
        match component {
            Component::RootDir | Component::CurDir => {}
            Component::Normal(name) => normalized.push(name),
            Component::ParentDir => {
                normalized.pop();
            }
            _ => {
                return Err(RecordedAgentInputError(format!(
                    "{}: replay root has an invalid component",
                    path.display()
                )));
            }
        }
    }
    Ok(normalized)
}

#[cfg(unix)]
fn normalize_unix_absolute_path(
    path: &Path,
    display_path: &Path,
    label: &str,
) -> Result<PathBuf, RecordedAgentInputError> {
    let mut normalized = PathBuf::from("/");
    for component in path.components() {
        match component {
            Component::RootDir | Component::CurDir => {}
            Component::Normal(name) => normalized.push(name),
            _ => {
                return Err(RecordedAgentInputError(format!(
                    "{}: {label} has an invalid component",
                    display_path.display()
                )));
            }
        }
    }
    Ok(normalized)
}

#[cfg(windows)]
fn acquire_root(root: &Path) -> Result<AcquisitionRoot, RecordedAgentInputError> {
    if root.is_absolute() {
        let path = windows::normalize_root_namespace(root).map_err(|error| {
            RecordedAgentInputError(format!("{}: invalid replay root: {error}", root.display()))
        })?;
        let directory = windows::open_directory_absolute(root).map_err(|error| {
            RecordedAgentInputError(format!(
                "{}: cannot open replay root: {error}",
                root.display()
            ))
        })?;
        return Ok(AcquisitionRoot { path, directory });
    }

    let current = std::env::current_dir().map_err(|error| {
        RecordedAgentInputError(format!(
            "{}: cannot identify current directory: {error}",
            root.display()
        ))
    })?;
    let path = windows::normalize_root_namespace(&current.join(root)).map_err(|error| {
        RecordedAgentInputError(format!("{}: invalid replay root: {error}", root.display()))
    })?;
    let current_directory = windows::open_current_directory().map_err(|error| {
        RecordedAgentInputError(format!(
            "{}: cannot open current directory: {error}",
            root.display()
        ))
    })?;
    let directory = if root.as_os_str().is_empty() {
        current_directory
    } else {
        windows::open_root_beneath(&current_directory, root).map_err(|error| {
            RecordedAgentInputError(format!(
                "{}: cannot open replay root: {error}",
                root.display()
            ))
        })?
    };
    Ok(AcquisitionRoot { path, directory })
}

#[cfg(not(any(unix, windows)))]
fn acquire_root(root: &Path) -> Result<AcquisitionRoot, RecordedAgentInputError> {
    canonical_root(root).map(|path| AcquisitionRoot { path })
}

#[cfg(unix)]
fn open_file_beneath(
    root: &fs::File,
    relative: &Path,
    path: &Path,
) -> Result<fs::File, RecordedAgentInputError> {
    let mut directory = None;
    let mut components = relative.components().peekable();
    while let Some(component) = components.next() {
        let Component::Normal(name) = component else {
            return Err(RecordedAgentInputError(format!(
                "{}: source path has an invalid component",
                path.display()
            )));
        };
        if components.peek().is_none() {
            let directory_fd = directory
                .as_ref()
                .map_or_else(|| root.as_raw_fd(), AsRawFd::as_raw_fd);
            return openat_nofollow(directory_fd, name, libc::O_RDONLY, path);
        }
        let directory_fd = directory
            .as_ref()
            .map_or_else(|| root.as_raw_fd(), AsRawFd::as_raw_fd);
        directory = Some(openat_nofollow(
            directory_fd,
            name,
            libc::O_RDONLY | libc::O_DIRECTORY,
            path,
        )?);
    }
    Err(RecordedAgentInputError(format!(
        "{}: source path has no file name",
        path.display()
    )))
}

#[cfg(windows)]
fn open_file_beneath(
    root: &fs::File,
    relative: &Path,
    path: &Path,
) -> Result<fs::File, RecordedAgentInputError> {
    windows::open_beneath(root, relative, Some(false)).map_err(|error| {
        RecordedAgentInputError(format!("{}: cannot open source: {error}", path.display()))
    })
}

#[cfg(unix)]
fn openat_nofollow(
    directory_fd: std::os::fd::RawFd,
    name: &std::ffi::OsStr,
    flags: libc::c_int,
    path: &Path,
) -> Result<fs::File, RecordedAgentInputError> {
    let name = CString::new(name.as_bytes()).map_err(|_| {
        RecordedAgentInputError(format!(
            "{}: source path has an invalid component",
            path.display()
        ))
    })?;
    // SAFETY: `directory_fd` is owned by a live `File`; `name` is a NUL-terminated
    // component; `openat` neither retains pointer after returning.
    let descriptor = unsafe {
        libc::openat(
            directory_fd,
            name.as_ptr(),
            flags | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK,
        )
    };
    if descriptor < 0 {
        let error = std::io::Error::last_os_error();
        let symlink = error.raw_os_error().is_some_and(is_nofollow_symlink_errno)
            || (error.raw_os_error() == Some(libc::ENOTDIR)
                && component_is_symlink(directory_fd, &name));
        let detail = if symlink {
            format!("source follows a forbidden symlink: {error}")
        } else {
            format!("cannot open source: {error}")
        };
        return Err(RecordedAgentInputError(format!(
            "{}: {detail}",
            path.display()
        )));
    }
    // SAFETY: a nonnegative `openat` result is a newly-owned file descriptor.
    Ok(unsafe { fs::File::from_raw_fd(descriptor) })
}

#[cfg(unix)]
fn component_is_symlink(directory_fd: std::os::fd::RawFd, name: &CString) -> bool {
    let mut metadata = std::mem::MaybeUninit::<libc::stat>::uninit();
    // SAFETY: `directory_fd` is live, `name` is NUL-terminated, and the output
    // points to sufficient uninitialized storage which is read only on success.
    if unsafe {
        libc::fstatat(
            directory_fd,
            name.as_ptr(),
            metadata.as_mut_ptr(),
            libc::AT_SYMLINK_NOFOLLOW,
        )
    } != 0
    {
        return false;
    }
    // SAFETY: successful `fstatat` initialized the complete `stat` value.
    let metadata = unsafe { metadata.assume_init() };
    metadata.st_mode & libc::S_IFMT == libc::S_IFLNK
}

#[cfg(unix)]
fn component_is_skippable_nonregular(
    directory_fd: std::os::fd::RawFd,
    name: &std::ffi::OsStr,
) -> bool {
    let Ok(name) = CString::new(name.as_bytes()) else {
        return false;
    };
    let mut metadata = std::mem::MaybeUninit::<libc::stat>::uninit();
    // SAFETY: `directory_fd` is live, `name` is NUL-terminated, and the output
    // points to sufficient uninitialized storage which is read only on success.
    if unsafe {
        libc::fstatat(
            directory_fd,
            name.as_ptr(),
            metadata.as_mut_ptr(),
            libc::AT_SYMLINK_NOFOLLOW,
        )
    } != 0
    {
        return false;
    }
    // SAFETY: successful `fstatat` initialized the complete `stat` value.
    let metadata = unsafe { metadata.assume_init() };
    let kind = metadata.st_mode & libc::S_IFMT;
    kind != libc::S_IFREG && kind != libc::S_IFLNK
}

#[cfg(unix)]
pub(super) fn is_nofollow_symlink_errno(errno: libc::c_int) -> bool {
    errno == libc::ELOOP || (cfg!(target_os = "freebsd") && errno == libc::EMLINK)
}

#[cfg(windows)]
fn read_directory_entries_nofollow(
    directory: &fs::File,
    path: &Path,
) -> Result<Vec<OsString>, RecordedAgentInputError> {
    let mut entries =
        windows::read_directory_names(directory, MAX_DIRECTORY_ENTRIES).map_err(|error| {
            RecordedAgentInputError(format!(
                "{}: cannot read recorded-agent directory: {error}",
                path.display()
            ))
        })?;
    entries.sort();
    Ok(entries)
}

#[cfg(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "dragonfly",
    target_os = "openbsd",
    target_os = "netbsd"
))]
fn read_directory_entries_nofollow(
    directory: &fs::File,
    path: &Path,
) -> Result<Vec<OsString>, RecordedAgentInputError> {
    // SAFETY: `fcntl` duplicates a live descriptor and atomically applies
    // close-on-exec; the returned descriptor is independently owned.
    let descriptor = unsafe { libc::fcntl(directory.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 0) };
    if descriptor < 0 {
        let error = std::io::Error::last_os_error();
        return Err(RecordedAgentInputError(format!(
            "{}: cannot duplicate recorded-agent directory descriptor: {error}",
            path.display(),
        )));
    }
    // SAFETY: `fcntl` returned a newly owned descriptor.
    let descriptor = unsafe { OwnedFd::from_raw_fd(descriptor) };
    // SAFETY: the descriptor remains owned by `descriptor` unless fdopendir succeeds.
    let stream = unsafe { libc::fdopendir(descriptor.as_raw_fd()) };
    let Some(stream) = NonNull::new(stream) else {
        let error = std::io::Error::last_os_error();
        return Err(RecordedAgentInputError(format!(
            "{}: cannot read recorded-agent directory: {error}",
            path.display(),
        )));
    };
    let _ = descriptor.into_raw_fd();
    let stream = DirectoryStream::new(stream);
    let mut entries = Vec::new();
    loop {
        set_readdir_errno(0);
        // SAFETY: `stream` is live until its RAII guard closes it; `readdir` returns
        // either null or a valid entry whose name is copied before the next call.
        let entry = unsafe { libc::readdir(stream.as_ptr()) };
        if entry.is_null() {
            let error = current_readdir_errno();
            if error == 0 {
                break;
            }
            return Err(RecordedAgentInputError(format!(
                "{}: cannot read recorded-agent directory: {}",
                path.display(),
                std::io::Error::from_raw_os_error(error)
            )));
        }
        // SAFETY: POSIX `dirent::d_name` is NUL-terminated for a result from readdir.
        let name = unsafe { CStr::from_ptr((*entry).d_name.as_ptr()) }.to_bytes();
        if name != b"." && name != b".." {
            if entries.len() == MAX_DIRECTORY_ENTRIES {
                return Err(RecordedAgentInputError(format!(
                    "{}: recorded-agent directory exceeds entry limit",
                    path.display()
                )));
            }
            entries.push(OsString::from_vec(name.to_vec()));
        }
    }
    stream.close().map_err(|error| {
        RecordedAgentInputError(format!(
            "{}: cannot finish reading recorded-agent directory: {error}",
            path.display()
        ))
    })?;
    entries.sort();
    Ok(entries)
}

#[cfg(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "dragonfly",
    target_os = "openbsd",
    target_os = "netbsd"
))]
struct DirectoryStream {
    pointer: NonNull<libc::DIR>,
    is_closed: bool,
}

#[cfg(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "dragonfly",
    target_os = "openbsd",
    target_os = "netbsd"
))]
impl DirectoryStream {
    fn new(pointer: NonNull<libc::DIR>) -> Self {
        Self {
            pointer,
            is_closed: false,
        }
    }

    fn as_ptr(&self) -> *mut libc::DIR {
        self.pointer.as_ptr()
    }

    fn close(mut self) -> std::io::Result<()> {
        self.is_closed = true;
        // SAFETY: the pointer is live, uniquely owned, and consumed exactly once.
        if unsafe { libc::closedir(self.pointer.as_ptr()) } == 0 {
            Ok(())
        } else {
            Err(std::io::Error::last_os_error())
        }
    }
}

#[cfg(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "dragonfly",
    target_os = "openbsd",
    target_os = "netbsd"
))]
impl Drop for DirectoryStream {
    fn drop(&mut self) {
        if !self.is_closed {
            // SAFETY: the pointer is live and still owned by this guard.
            unsafe { libc::closedir(self.pointer.as_ptr()) };
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "dragonfly"))]
fn readdir_errno_pointer() -> *mut libc::c_int {
    // SAFETY: libc exposes this thread's writable errno cell on these targets.
    unsafe { libc::__errno_location() }
}

#[cfg(any(target_os = "android", target_os = "openbsd", target_os = "netbsd"))]
fn readdir_errno_pointer() -> *mut libc::c_int {
    // SAFETY: libc exposes this thread's writable errno cell on these targets.
    unsafe { libc::__errno() }
}

#[cfg(any(target_os = "macos", target_os = "ios", target_os = "freebsd"))]
fn readdir_errno_pointer() -> *mut libc::c_int {
    // SAFETY: libc exposes this thread's writable errno cell on these targets.
    unsafe { libc::__error() }
}

#[cfg(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "dragonfly",
    target_os = "openbsd",
    target_os = "netbsd"
))]
fn set_readdir_errno(value: libc::c_int) {
    // SAFETY: `readdir_errno_pointer` returns this thread's writable errno cell.
    unsafe { *readdir_errno_pointer() = value };
}

#[cfg(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "dragonfly",
    target_os = "openbsd",
    target_os = "netbsd"
))]
fn current_readdir_errno() -> libc::c_int {
    // SAFETY: `readdir_errno_pointer` returns this thread's readable errno cell.
    unsafe { *readdir_errno_pointer() }
}

fn validate_manifest(
    manifest: &RecordedAgentReplayManifest,
    path: &Path,
) -> Result<(), RecordedAgentInputError> {
    if manifest.name.trim().is_empty() || manifest.mode != "replay" || manifest.tasks.is_empty() {
        return Err(RecordedAgentInputError(format!(
            "{}: replay manifest requires non-empty name and tasks with mode replay",
            path.display()
        )));
    }
    let defaults = &manifest.defaults;
    if defaults.config.trim().is_empty()
        || defaults.step_limit == 0
        || !defaults.cost_limit.is_finite()
        || defaults.cost_limit < 0.0
        || defaults.environment_class.trim().is_empty()
        || defaults.docker_network != "none"
        || !defaults.per_inference_timeout.is_finite()
        || defaults.per_inference_timeout <= 0.0
        || defaults.fallback_max_output_tokens == 0
        || !defaults.temperature.is_finite()
        || defaults.temperature < 0.0
        || !defaults.top_p.is_finite()
        || !(0.0..=1.0).contains(&defaults.top_p)
        || defaults.top_k == 0
        || !defaults.min_p.is_finite()
        || !(0.0..=1.0).contains(&defaults.min_p)
        || defaults.measurement_scope != "agent_run_only"
    {
        return Err(RecordedAgentInputError(format!(
            "{}: replay manifest has invalid strict defaults",
            path.display()
        )));
    }
    decode_additional_body_wire(
        defaults.extra_request_body.get().as_bytes(),
        "manifest extra_request_body",
    )
    .map_err(|error| RecordedAgentInputError(format!("{}: {error}", path.display())))?;
    for task in &manifest.tasks {
        if !matches!(task.identity.adapter.as_str(), "pinchbench" | "swebench")
            || task.identity.family.trim().is_empty()
            || task.identity.task_id.trim().is_empty()
            || task.recording.trim().is_empty()
        {
            return Err(RecordedAgentInputError(format!(
                "{}: replay manifest has invalid task {:?}",
                path.display(),
                task.identity.task_id
            )));
        }
    }
    validate_shape(&manifest.aggregate, path)
}

fn validate_shape(shape: &ExpectedCorpusShape, path: &Path) -> Result<(), RecordedAgentInputError> {
    if !shape.tool_duration_ms.is_finite()
        || shape.tool_duration_ms < 0.0
        || !shape.max_tool_call_duration_ms.is_finite()
        || shape.max_tool_call_duration_ms < 0.0
    {
        return Err(RecordedAgentInputError(format!(
            "{}: replay manifest has non-finite source shape duration",
            path.display()
        )));
    }
    Ok(())
}

fn validate_events(
    recording: &RecordedAgentRecording,
    trace_id: &str,
    path: &Path,
) -> Result<(Vec<Vec<RecordedToolCommand>>, RecordedActionEvidenceSet), RecordedAgentInputError> {
    // Announced actions are referenced by position in `model_actions` rather
    // than cloned, so matching a tool event never copies source strings.
    let mut announced_tools: Vec<(usize, usize)> = Vec::new();
    let mut model_actions = vec![Vec::new(); recording.events.len()];
    let mut action_evidence = RecordedActionEvidenceSet::default();
    for (event_index, event) in recording.events.iter().enumerate() {
        if !event.timestamp.is_finite() || event.timestamp <= 0.0 {
            return Err(event_error(
                path,
                trace_id,
                event,
                "timestamp must be positive and finite",
            ));
        }
        if event.event_type == "model_call" {
            if event.error.is_some() {
                return Err(event_error(path, trace_id, event, "model call failed"));
            }
            if event
                .provider_request
                .as_ref()
                .and_then(|request| request.messages.as_ref())
                .is_none()
            {
                return Err(event_error(
                    path,
                    trace_id,
                    event,
                    "model call lacks provider_request.messages",
                ));
            }
            let response = event.response_message.as_ref().ok_or_else(|| {
                event_error(path, trace_id, event, "model call lacks response_message")
            })?;
            let (response, _) =
                normalize_recorded_assistant_response(response).map_err(|error| {
                    event_error(
                        path,
                        trace_id,
                        event,
                        &format!("model call response_message {error}"),
                    )
                })?;
            let (actions, evidence) = source_response_actions(&response, path, trace_id, event)?;
            if !actions.is_empty() {
                action_evidence.insert(evidence);
            }
            model_actions[event_index] = actions;
            let announced_count = model_actions[event_index].len();
            announced_tools.extend((0..announced_count).map(|index| (event_index, index)));
        } else if event.event_type == "tool_call" && event.error.is_none() {
            let command = source_tool_command(event, path, trace_id)?;
            let index = match command.tool_call_id.as_deref() {
                Some(tool_call_id) => announced_tools
                    .iter()
                    .position(|&(announced_event, announced_action)| {
                        let expected = &model_actions[announced_event][announced_action];
                        expected.tool_call_id.as_deref() == Some(tool_call_id)
                            && expected.command == command.command
                    })
                    .or_else(|| {
                        announced_tools
                            .iter()
                            .position(|&(announced_event, announced_action)| {
                                model_actions[announced_event][announced_action]
                                    .tool_call_id
                                    .as_deref()
                                    == Some(tool_call_id)
                            })
                    }),
                None => announced_tools
                    .iter()
                    .position(|&(announced_event, announced_action)| {
                        let expected = &model_actions[announced_event][announced_action];
                        expected.tool_call_id.is_none() && expected.command == command.command
                    }),
            };
            let Some(index) = index else {
                return Err(event_error(
                    path,
                    trace_id,
                    event,
                    if command.tool_call_id.is_some() {
                        "tool call has an unannounced tool_call_id"
                    } else {
                        "tool call has an unannounced generic action"
                    },
                ));
            };
            let (announced_event, announced_action) = announced_tools.remove(index);
            let expected = &model_actions[announced_event][announced_action];
            if expected.command != command.command {
                return Err(event_error(
                    path,
                    trace_id,
                    event,
                    &format!(
                        "tool call command differs from source assistant action for tool_call_id {:?}",
                        command.tool_call_id
                    ),
                ));
            }
        }
    }
    Ok((model_actions, action_evidence))
}

fn source_response_actions(
    response: &Value,
    path: &Path,
    trace_id: &str,
    event: &RecordedAgentEvent,
) -> Result<(Vec<RecordedToolCommand>, RecordedActionEvidence), RecordedAgentInputError> {
    let explicit_actions = response
        .pointer("/extra/actions")
        .map(|actions| {
            Vec::<RecordedToolCommand>::deserialize(actions).map_err(|error| {
                event_error(
                    path,
                    trace_id,
                    event,
                    &format!("assistant extra.actions is invalid: {error}"),
                )
            })
        })
        .transpose()?;
    let (actions, evidence) = match explicit_actions {
        Some(actions) => (actions, RecordedActionEvidence::ExtraActions),
        None => detect_tool_call_actions(response, path, trace_id, event)?,
    };
    if actions.iter().any(|action| {
        action.command.trim().is_empty()
            || action
                .tool_call_id
                .as_deref()
                .is_some_and(|tool_call_id| tool_call_id.trim().is_empty())
    }) {
        return Err(event_error(
            path,
            trace_id,
            event,
            "assistant extra.actions requires a non-empty command and a non-empty tool_call_id when present",
        ));
    }
    Ok((actions, evidence))
}

fn detect_tool_call_actions(
    response: &Value,
    path: &Path,
    trace_id: &str,
    event: &RecordedAgentEvent,
) -> Result<(Vec<RecordedToolCommand>, RecordedActionEvidence), RecordedAgentInputError> {
    if let Some(tool_calls) = response.get("tool_calls") {
        let tool_calls = tool_calls.as_array().ok_or_else(|| {
            event_error(
                path,
                trace_id,
                event,
                "assistant tool_calls must be an array",
            )
        })?;
        let actions = tool_calls
            .iter()
            .enumerate()
            .map(|(index, tool_call)| {
                let function = tool_call.get("function").ok_or_else(|| {
                    event_error(
                        path,
                        trace_id,
                        event,
                        &format!("assistant tool_calls[{index}] lacks function"),
                    )
                })?;
                let tool_call_id = tool_call
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|id| !id.trim().is_empty())
                    .ok_or_else(|| {
                        event_error(
                            path,
                            trace_id,
                            event,
                            &format!("assistant tool_calls[{index}] lacks a non-empty id"),
                        )
                    })?;
                tool_call_action(function, tool_call_id, path, trace_id, event, index)
            })
            .collect::<Result<Vec<_>, _>>()?;
        return Ok((actions, RecordedActionEvidence::OpenAiToolCalls));
    }
    let Some(output) = response.get("output") else {
        return Ok((Vec::new(), RecordedActionEvidence::ResponsesFunctionCalls));
    };
    let output = output
        .as_array()
        .ok_or_else(|| event_error(path, trace_id, event, "assistant output must be an array"))?;
    let actions = output
        .iter()
        .enumerate()
        .filter(|(_, item)| item.get("type").and_then(Value::as_str) == Some("function_call"))
        .map(|(index, item)| {
            let tool_call_id = item
                .get("call_id")
                .or_else(|| item.get("id"))
                .and_then(Value::as_str)
                .filter(|id| !id.trim().is_empty())
                .ok_or_else(|| {
                    event_error(
                        path,
                        trace_id,
                        event,
                        &format!("assistant output[{index}] lacks a non-empty call_id"),
                    )
                })?;
            tool_call_action(item, tool_call_id, path, trace_id, event, index)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((actions, RecordedActionEvidence::ResponsesFunctionCalls))
}

fn tool_call_action(
    function: &Value,
    tool_call_id: &str,
    path: &Path,
    trace_id: &str,
    event: &RecordedAgentEvent,
    index: usize,
) -> Result<RecordedToolCommand, RecordedAgentInputError> {
    if function.get("name").and_then(Value::as_str) != Some("bash") {
        return Err(event_error(
            path,
            trace_id,
            event,
            &format!("assistant tool call {index} uses an unsupported tool"),
        ));
    }
    let arguments = function
        .get("arguments")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            event_error(
                path,
                trace_id,
                event,
                &format!("assistant tool call {index} lacks JSON arguments"),
            )
        })?;
    let arguments: Value = serde_json::from_str(arguments).map_err(|error| {
        event_error(
            path,
            trace_id,
            event,
            &format!("assistant tool call {index} has invalid JSON arguments: {error}"),
        )
    })?;
    let command = arguments
        .get("command")
        .and_then(Value::as_str)
        .filter(|command| !command.trim().is_empty())
        .ok_or_else(|| {
            event_error(
                path,
                trace_id,
                event,
                &format!("assistant tool call {index} lacks a non-empty bash command"),
            )
        })?;
    Ok(RecordedToolCommand {
        command: command.into(),
        tool_call_id: Some(tool_call_id.into()),
    })
}

fn source_tool_command(
    event: &RecordedAgentEvent,
    path: &Path,
    trace_id: &str,
) -> Result<RecordedToolCommand, RecordedAgentInputError> {
    let action = event
        .action
        .as_ref()
        .ok_or_else(|| event_error(path, trace_id, event, "tool call lacks action"))?;
    let command = RecordedToolCommand::deserialize(action).map_err(|error| {
        event_error(
            path,
            trace_id,
            event,
            &format!("tool call action is invalid: {error}"),
        )
    })?;
    if command.command.trim().is_empty()
        || command
            .tool_call_id
            .as_deref()
            .is_some_and(|tool_call_id| tool_call_id.trim().is_empty())
    {
        return Err(event_error(
            path,
            trace_id,
            event,
            "tool call action requires a non-empty command and a non-empty tool_call_id when present",
        ));
    }
    Ok(command)
}

fn merge_shape(
    shape: &mut ExpectedCorpusShape,
    trace: &ValidatedRecordedAgentTrace,
) -> Result<(), RecordedAgentInputError> {
    let mut previous_isl = None;
    for event in &trace.recording.events {
        if event.event_type == "model_call" {
            let (isl, osl) = response_usage(event);
            shape.total_isl = shape.total_isl.saturating_add(isl);
            shape.total_osl = shape.total_osl.saturating_add(osl);
            shape.model_calls = shape.model_calls.saturating_add(1);
            shape.peak_isl = shape.peak_isl.max(isl);
            shape.isl_delta = shape.isl_delta.saturating_add(match previous_isl {
                Some(previous) => isl.saturating_sub(previous),
                None => isl,
            });
            previous_isl = Some(isl);
        }
        if is_eligible_tool_call(event) {
            let duration_ms = event.duration_ns.unwrap_or_default() as f64 / 1_000_000.0;
            shape.tool_calls = shape.tool_calls.saturating_add(1);
            shape.tool_duration_ms += duration_ms;
            shape.max_tool_call_duration_ms = shape.max_tool_call_duration_ms.max(duration_ms);
        } else if is_tool_timeout(event) {
            shape.timed_out_tool_calls = shape.timed_out_tool_calls.saturating_add(1);
        }
    }
    if !shape.tool_duration_ms.is_finite() || !shape.max_tool_call_duration_ms.is_finite() {
        return Err(RecordedAgentInputError(format!(
            "{}: source shape duration is non-finite",
            trace.path.display()
        )));
    }
    Ok(())
}

fn response_usage(event: &RecordedAgentEvent) -> (u64, u64) {
    let usage = event
        .response_message
        .as_ref()
        .map(|response| recorded_response_usage(response))
        .unwrap_or_default();
    (
        usage.prompt_tokens.unwrap_or(0),
        usage.completion_tokens.unwrap_or(0),
    )
}

fn is_eligible_tool_call(event: &RecordedAgentEvent) -> bool {
    event.event_type == "tool_call"
        && event
            .action
            .as_ref()
            .and_then(|action| action.get("command"))
            .and_then(Value::as_str)
            .is_some()
        && event.error.as_ref().is_none_or(is_completed_control_flow)
}

fn is_completed_control_flow(error: &Value) -> bool {
    error
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|kind| {
            matches!(
                kind,
                "InterruptAgentFlow"
                    | "Submitted"
                    | "LimitsExceeded"
                    | "ReplayExhausted"
                    | "UserInterruption"
                    | "FormatError"
            )
        })
}

fn is_tool_timeout(event: &RecordedAgentEvent) -> bool {
    event.event_type == "tool_call"
        && event.error.as_ref().is_some_and(|error| {
            error
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(|kind| kind.to_ascii_lowercase().contains("timeout"))
        })
}

fn compare_shape(
    expected: &ExpectedCorpusShape,
    actual: &ExpectedCorpusShape,
) -> Result<(), RecordedAgentInputError> {
    if expected.total_isl != actual.total_isl
        || expected.isl_delta != actual.isl_delta
        || expected.peak_isl != actual.peak_isl
        || expected.total_osl != actual.total_osl
        || expected.model_calls != actual.model_calls
        || expected.tool_calls != actual.tool_calls
        || expected.timed_out_tool_calls != actual.timed_out_tool_calls
        || (expected.tool_duration_ms - actual.tool_duration_ms).abs() > 1e-6
        || (expected.max_tool_call_duration_ms - actual.max_tool_call_duration_ms).abs() > 1e-6
    {
        return Err(RecordedAgentInputError(format!(
            "replay manifest aggregate differs from recomputed source shape: expected {expected:?}, got {actual:?}"
        )));
    }
    Ok(())
}

fn resolve_trace_id(recording: &RecordedAgentRecording, path: &Path) -> Option<String> {
    let instance_id = recording.metadata.instance.as_ref().and_then(|instance| {
        instance
            .get("instance_id")
            .and_then(Value::as_str)
            .map(str::to_owned)
    });
    [
        recording.metadata.instance_id.clone(),
        recording.metadata.task_id.clone(),
        instance_id,
        file_stem(path),
    ]
    .into_iter()
    .flatten()
    .find(|value| !value.trim().is_empty())
}

fn resolve_image(recording: &RecordedAgentRecording) -> Option<String> {
    let instance = recording.metadata.instance.as_ref();
    [
        recording.metadata.docker_image.clone(),
        instance
            .and_then(|instance| instance.get("image_name"))
            .and_then(Value::as_str)
            .map(str::to_owned),
        instance
            .and_then(|instance| instance.get("docker_image"))
            .and_then(Value::as_str)
            .map(str::to_owned),
        instance
            .and_then(|instance| instance.get("instance_id"))
            .and_then(Value::as_str)
            .map(|id| format!("docker.io/swebench/sweb.eval.x86_64.{id}:latest")),
    ]
    .into_iter()
    .flatten()
    .find(|value| !value.trim().is_empty())
}

fn file_stem(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    let name = name.strip_suffix(".zst").unwrap_or(name);
    let name = name.strip_suffix(".gz").unwrap_or(name);
    name.strip_suffix(".json").map(str::to_owned)
}

fn event_error(
    path: &Path,
    trace_id: &str,
    event: &RecordedAgentEvent,
    detail: &str,
) -> RecordedAgentInputError {
    RecordedAgentInputError(format!(
        "{}: trace {:?} event {} type {:?}: {detail}",
        path.display(),
        trace_id,
        event.id,
        event.event_type
    ))
}

#[cfg(not(any(unix, windows)))]
fn canonical_root(root: &Path) -> Result<PathBuf, RecordedAgentInputError> {
    super::path_safety::canonical_root_dir(root).map_err(|error| match error {
        super::path_safety::CanonicalRootError::Symlink(path) => RecordedAgentInputError(format!(
            "{}: symlink inputs are forbidden beneath replay_root",
            path.display()
        )),
        super::path_safety::CanonicalRootError::Canonicalize(path, error) => {
            RecordedAgentInputError(format!("{}: replay_root: {error}", path.display()))
        }
        super::path_safety::CanonicalRootError::Inspect(path, error) => {
            RecordedAgentInputError(format!("{}: replay_root: {error}", path.display()))
        }
        super::path_safety::CanonicalRootError::NotDirectory(path) => RecordedAgentInputError(
            format!("{}: replay_root is not a directory", path.display()),
        ),
    })
}

fn is_recording_name(path: &Path) -> bool {
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    name.ends_with(".json") || name.ends_with(".json.gz") || name.ends_with(".json.zst")
}

#[cfg(all(test, unix))]
mod acquisition_tests {
    use std::fs;
    use std::io::Read;
    use std::path::Path;

    use super::{acquire_root, open_source_nofollow};

    #[test]
    fn acquired_root_handle_survives_a_path_replacement_with_a_symlink() {
        let parent = tempfile::tempdir().unwrap();
        let authored = parent.path().join("authored");
        let retained = parent.path().join("retained");
        let attacker = parent.path().join("attacker");
        fs::create_dir(&authored).unwrap();
        fs::create_dir(&attacker).unwrap();
        fs::write(authored.join("recording.json"), b"trusted").unwrap();
        fs::write(attacker.join("recording.json"), b"attacker").unwrap();

        let root = acquire_root(&authored).unwrap();
        fs::rename(&authored, &retained).unwrap();
        std::os::unix::fs::symlink(&attacker, &authored).unwrap();

        let (_, mut source, _) =
            open_source_nofollow(Some(&root), Path::new("recording.json"), "recording source")
                .unwrap();
        let mut bytes = Vec::new();
        source.read_to_end(&mut bytes).unwrap();

        assert_eq!(bytes, b"trusted");
    }
}
