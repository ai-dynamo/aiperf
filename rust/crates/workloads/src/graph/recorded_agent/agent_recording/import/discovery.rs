// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Root-contained discovery and snapshot acquisition for imported sessions and ATIF.

use std::collections::HashSet;
use std::fs;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

#[cfg(unix)]
use std::{
    ffi::CString,
    os::{
        fd::{AsRawFd, FromRawFd, OwnedFd, RawFd},
        unix::{ffi::OsStrExt, fs::PermissionsExt},
    },
    path::Component,
};

use serde_json::Value;

use aiperf_core::config::model::dataset::RecordedAgentSourceFormat;

use super::{
    AcquiredImportedAgentSelection, ImportedAgentError, ImportedAgentReadSet,
    ImportedAgentSelectionRequest, ImportedAgentSource, ImportedAgentSourceFile,
    ImportedSessionFamily,
};

struct DiscoveredImportedSelection {
    root: PathBuf,
    #[cfg(unix)]
    root_directory: fs::File,
    selected_path: PathBuf,
    requested_source: RecordedAgentSourceFormat,
    candidates: Vec<(PathBuf, PathBuf, ImportedSessionFamily)>,
}

struct OpenedImportedAgentSource {
    source_path: PathBuf,
    relative_path: PathBuf,
    family: ImportedSessionFamily,
    file: fs::File,
}

impl OpenedImportedAgentSource {
    fn open(
        discovered: &DiscoveredImportedSelection,
        source_path: PathBuf,
        relative_path: PathBuf,
        family: ImportedSessionFamily,
    ) -> Result<Self, ImportedAgentError> {
        #[cfg(unix)]
        {
            let file = open_source_file_beneath(
                &discovered.root_directory,
                &relative_path,
                &source_path,
                "unknown",
            )?;
            Ok(Self {
                source_path,
                relative_path,
                family,
                file,
            })
        }
        #[cfg(not(unix))]
        {
            let _ = discovered;
            let _ = relative_path;
            let _ = family;
            Err(error(
                &source_path,
                0,
                "unknown",
                "unknown",
                "secure source acquisition is unavailable on this platform",
            ))
        }
    }

    fn materialize(
        mut self,
        snapshot_root: &Path,
        expected_source: ImportedAgentSource,
    ) -> Result<ImportedAgentSourceFile, ImportedAgentError> {
        self.file.seek(SeekFrom::Start(0)).map_err(|_| {
            error(
                &self.source_path,
                0,
                resolved_source_name(expected_source),
                "unknown",
                "cannot read source file",
            )
        })?;
        // Trajectory payload files carry no marker: the blob index and
        // the content-addressed store are validated by the parser's
        // digest-checked resolver, and the log itself is strictly decoded
        // record by record. The session log still proves its format
        // before any copy.
        if expected_source == ImportedAgentSource::AiperfTrajectory {
            // Refuse an over-budget member up front (the ATIF arm's shape);
            // the take() cap at the copy is the race backstop.
            let cap = if self.family == ImportedSessionFamily::Session {
                TRAJECTORY_LOG_MAX_BYTES
            } else {
                TRAJECTORY_PAYLOAD_MAX_BYTES
            };
            let size = self
                .file
                .metadata()
                .map_err(|_| {
                    error(
                        &self.source_path,
                        0,
                        "aiperf_trajectory",
                        "unknown",
                        "cannot inspect trajectory source",
                    )
                })?
                .len();
            if size > cap {
                return Err(error(
                    &self.source_path,
                    0,
                    "aiperf_trajectory",
                    "unknown",
                    "trajectory source file exceeds its byte budget",
                ));
            }
            if self.family == ImportedSessionFamily::Session {
                scan_trajectory_header(&self.source_path, &mut self.file)?;
            }
        } else if expected_source == ImportedAgentSource::HarborAtif {
            let size = self
                .file
                .metadata()
                .map_err(|_| {
                    error(
                        &self.source_path,
                        0,
                        "harbor_atif",
                        "unknown",
                        "cannot inspect ATIF source",
                    )
                })?
                .len();
            if size > ATIF_MAX_BYTES {
                return Err(error(
                    &self.source_path,
                    0,
                    "harbor_atif",
                    "unknown",
                    "ATIF byte budget exceeded (8 MiB per trajectory)",
                ));
            }
        } else {
            let source = expected_source;
            if scan_source(
                &self.source_path,
                &mut self.file,
                SourceScanMode::Validate(source),
            )? != Some(source)
            {
                return Err(error(
                    &self.source_path,
                    0,
                    resolved_source_name(source),
                    "unknown",
                    "source marker does not match selected source",
                ));
            }
        }
        self.file.seek(SeekFrom::Start(0)).map_err(|_| {
            error(
                &self.source_path,
                0,
                resolved_source_name(expected_source),
                "unknown",
                "cannot read source file",
            )
        })?;
        let target = snapshot_root.join(&self.relative_path);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent).map_err(|_| {
                error(
                    &target,
                    0,
                    "unknown",
                    "unknown",
                    "cannot create snapshot directory",
                )
            })?;
        }
        let mut target_file = fs::File::create(&target).map_err(|_| {
            error(
                &target,
                0,
                "unknown",
                "unknown",
                "cannot create snapshot source",
            )
        })?;
        let byte_cap = if expected_source == ImportedAgentSource::HarborAtif {
            Some(ATIF_MAX_BYTES)
        } else if expected_source == ImportedAgentSource::AiperfTrajectory {
            Some(if self.family == ImportedSessionFamily::Session {
                TRAJECTORY_LOG_MAX_BYTES
            } else {
                TRAJECTORY_PAYLOAD_MAX_BYTES
            })
        } else {
            None
        };
        let copied = if let Some(cap) = byte_cap {
            std::io::copy(&mut self.file.by_ref().take(cap + 1), &mut target_file)
        } else {
            std::io::copy(&mut self.file, &mut target_file)
        }
        .map_err(|_| {
            error(
                &self.source_path,
                0,
                resolved_source_name(expected_source),
                "unknown",
                "cannot snapshot source file",
            )
        })?;
        if let Some(cap) = byte_cap
            && copied > cap
        {
            let detail = if expected_source == ImportedAgentSource::HarborAtif {
                "ATIF byte budget exceeded (8 MiB per trajectory)"
            } else {
                "trajectory source file exceeds its byte budget"
            };
            return Err(error(
                &self.source_path,
                0,
                resolved_source_name(expected_source),
                "unknown",
                detail,
            ));
        }
        #[cfg(unix)]
        fs::set_permissions(&target, fs::Permissions::from_mode(0o400)).map_err(|_| {
            error(
                &target,
                0,
                "unknown",
                "unknown",
                "cannot secure snapshot source",
            )
        })?;
        Ok(ImportedAgentSourceFile {
            path: target,
            relative_path: self.relative_path,
            family: self.family,
        })
    }
}

pub(super) fn acquire_selection(
    request: ImportedAgentSelectionRequest,
    parent: Option<&Path>,
) -> Result<AcquiredImportedAgentSelection, ImportedAgentError> {
    let scratch = match parent {
        Some(parent) => tempfile::Builder::new()
            .prefix("aiperf-imported-session-")
            .tempdir_in(parent),
        None => tempfile::Builder::new()
            .prefix("aiperf-imported-session-")
            .tempdir(),
    }
    .map_err(|_| {
        error(
            &request.path,
            0,
            "unknown",
            "unknown",
            "cannot create import snapshot",
        )
    })?;
    #[cfg(unix)]
    std::fs::set_permissions(scratch.path(), std::fs::Permissions::from_mode(0o700)).map_err(
        |_| {
            error(
                &request.path,
                0,
                "unknown",
                "unknown",
                "cannot secure import snapshot",
            )
        },
    )?;
    let mut discovered = discover_selection(&request)?;
    let candidates = std::mem::take(&mut discovered.candidates);
    let source = match discovered.requested_source {
        RecordedAgentSourceFormat::Auto => {
            let mut candidates = candidates.into_iter();
            let (source_path, relative_path, family) = candidates.next().ok_or_else(|| {
                error(
                    &discovered.selected_path,
                    0,
                    "unknown",
                    "unknown",
                    "no recognized source marker in scan",
                )
            })?;
            let mut opened =
                OpenedImportedAgentSource::open(&discovered, source_path, relative_path, family)?;
            let source = scan_source(
                &opened.source_path,
                &mut opened.file,
                SourceScanMode::Detect,
            )?
            .ok_or_else(|| {
                // Trajectory imports are explicit-only; name the route when
                // the first record carries the trajectory shape.
                let detail = if first_record_has_trajectory_shape(&opened.source_path) {
                    "no recognized source marker in scan (the record shape is aiperf.trajectory/1; select source_format: aiperf_trajectory)"
                } else {
                    "no recognized source marker in scan"
                };
                error(&opened.source_path, 0, "unknown", "unknown", detail)
            })?;
            if request.include_subagents.is_some() && source != ImportedAgentSource::ClaudeCode {
                return Err(error(
                    &discovered.selected_path,
                    0,
                    resolved_source_name(source),
                    "unknown",
                    "include_subagents applies only to Claude Code sources",
                ));
            }
            let files = vec![opened.materialize(scratch.path(), source)?];
            return acquired_selection(discovered, scratch, source, files);
        }
        RecordedAgentSourceFormat::Codex => ImportedAgentSource::Codex,
        RecordedAgentSourceFormat::ClaudeCode => ImportedAgentSource::ClaudeCode,
        RecordedAgentSourceFormat::AiperfTrajectory => ImportedAgentSource::AiperfTrajectory,
        RecordedAgentSourceFormat::HarborAtif => ImportedAgentSource::HarborAtif,
        RecordedAgentSourceFormat::EvalRun => {
            return Err(error(
                &discovered.selected_path,
                0,
                "unknown",
                "unknown",
                "eval run sources are admitted by `aiperf eval replay` binding, not imported",
            ));
        }
        RecordedAgentSourceFormat::MiniSweAgent
        | RecordedAgentSourceFormat::Hermes
        | RecordedAgentSourceFormat::ExoHermesSanityChecks => {
            return Err(error(
                &discovered.selected_path,
                0,
                "unknown",
                "unknown",
                "this source format is not imported through recorded-agent discovery",
            ));
        }
    };
    if request.include_subagents.is_some() && source != ImportedAgentSource::ClaudeCode {
        return Err(error(
            &discovered.selected_path,
            0,
            resolved_source_name(source),
            "unknown",
            "include_subagents applies only to Claude Code sources",
        ));
    }
    let mut files = Vec::with_capacity(candidates.len());
    for (source_path, relative_path, family) in candidates {
        let opened =
            OpenedImportedAgentSource::open(&discovered, source_path, relative_path, family)?;
        files.push(opened.materialize(scratch.path(), source)?);
    }
    if source == ImportedAgentSource::Codex {
        files.sort_by(|left, right| left.relative_path.cmp(&right.relative_path));
    }
    acquired_selection(discovered, scratch, source, files)
}

fn acquired_selection(
    discovered: DiscoveredImportedSelection,
    scratch: tempfile::TempDir,
    source: ImportedAgentSource,
    files: Vec<ImportedAgentSourceFile>,
) -> Result<AcquiredImportedAgentSelection, ImportedAgentError> {
    let selected_relative = discovered
        .selected_path
        .strip_prefix(&discovered.root)
        .map_err(|_| {
            error(
                &discovered.selected_path,
                0,
                "unknown",
                "unknown",
                "selected source escapes discovery root",
            )
        })?;
    let read_set = ImportedAgentReadSet {
        root: scratch.path().to_path_buf(),
        selected_path: scratch.path().join(selected_relative),
        source,
        files,
    };
    Ok(AcquiredImportedAgentSelection { scratch, read_set })
}

const SCAN_RECORD_LIMIT: usize = 20;
/// The reader's per-document byte budget.
pub const ATIF_MAX_BYTES: u64 = 8 * 1024 * 1024;

/// Bound on the number of ATIF documents one directory selection may hold.
const MAX_ATIF_TRAJECTORIES: usize = 4_096;

/// Trajectory tree-walk bounds, mirroring the ATIF walk: depth is a silent
/// stop, the trial count a typed refusal.
const MAX_TRAJECTORY_WALK_DEPTH: usize = 8;
/// Bound on the number of trial directories one tree selection may hold.
const MAX_TRAJECTORY_ATTEMPTS: usize = 4_096;
/// Tripwire bounds on one trajectory log and one payload-store member. Full
/// mode stores payloads as blob references, so a real log is small next to
/// its inline-record bound times its record count; these refuse absurdity,
/// they do not size the product.
const TRAJECTORY_LOG_MAX_BYTES: u64 = 1024 * 1024 * 1024;
const TRAJECTORY_PAYLOAD_MAX_BYTES: u64 = 256 * 1024 * 1024;
/// Bound on the blob files one trial directory's payload store may carry
/// (the index is not itself charged).
const MAX_TRAJECTORY_PAYLOAD_FILES: usize = 65_536;

#[derive(Clone, Copy)]
enum SourceScanMode {
    Detect,
    Validate(ImportedAgentSource),
}

/// Detect the provider-native source format of one JSONL session or ATIF JSON file.
///
/// JSONL detection inspects at most twenty non-empty JSON-object records. ATIF
/// detection reads one whole document under the ATIF byte budget.
pub fn detect_imported_agent_source(
    path: &Path,
) -> Result<ImportedAgentSource, ImportedAgentError> {
    let path = canonical_selected_file(path)?;
    let scanned = scan_source(
        &path,
        open_source_file(&path, "unknown")?,
        SourceScanMode::Detect,
    )?;
    match scanned {
        Some(source) => Ok(source),
        None => {
            // Trajectory imports are explicit-only; name the route when the
            // first record carries the trajectory shape.
            let detail = if first_record_has_trajectory_shape(&path) {
                "no recognized source marker in scan (the record shape is aiperf.trajectory/1; select source_format: aiperf_trajectory)"
            } else {
                "no recognized source marker in scan"
            };
            Err(error(&path, 0, "unknown", "unknown", detail))
        }
    }
}

/// Probe one file's first non-empty line for the `aiperf.trajectory/1` record
/// shape, for an actionable auto-detection refusal. Best-effort: an
/// unreadable file yields no hint.
fn first_record_has_trajectory_shape(path: &Path) -> bool {
    let Ok(file) = open_source_file(path, "unknown") else {
        return false;
    };
    let mut reader = BufReader::new(file);
    let mut bytes = Vec::new();
    loop {
        bytes.clear();
        let read = reader
            .by_ref()
            .take(aiperf_core::model::agent::trajectory::MAX_INLINE_RECORD_BYTES as u64 + 1)
            .read_until(b'\n', &mut bytes);
        match read {
            Ok(0) | Err(_) => return false,
            Ok(_) => {
                // An over-bound first line is not a trajectory this build can
                // read; offer no hint rather than chunking through padding.
                if bytes.len() > aiperf_core::model::agent::trajectory::MAX_INLINE_RECORD_BYTES {
                    return false;
                }
                if bytes.iter().all(u8::is_ascii_whitespace) {
                    continue;
                }
                return has_trajectory_record_shape(&bytes);
            }
        }
    }
}

/// Discover the exact source set for an explicit or single-file auto import.
pub fn discover_imported_agent_read_set(
    path: &Path,
    replay_root: Option<&Path>,
    source: RecordedAgentSourceFormat,
    include_subagents: Option<bool>,
) -> Result<ImportedAgentReadSet, ImportedAgentError> {
    let request = ImportedAgentSelectionRequest::new(
        path.to_path_buf(),
        replay_root.map(Path::to_path_buf),
        source,
        include_subagents,
    )?;
    let discovered = discover_selection(&request)?;
    let source = match discovered.requested_source {
        RecordedAgentSourceFormat::Auto => detect_imported_agent_source(&discovered.selected_path)?,
        RecordedAgentSourceFormat::Codex => ImportedAgentSource::Codex,
        RecordedAgentSourceFormat::ClaudeCode => ImportedAgentSource::ClaudeCode,
        RecordedAgentSourceFormat::AiperfTrajectory => ImportedAgentSource::AiperfTrajectory,
        RecordedAgentSourceFormat::HarborAtif => ImportedAgentSource::HarborAtif,
        RecordedAgentSourceFormat::EvalRun => {
            return Err(error(
                &discovered.selected_path,
                0,
                "unknown",
                "unknown",
                "eval run sources are admitted by `aiperf eval replay` binding, not imported",
            ));
        }
        RecordedAgentSourceFormat::MiniSweAgent
        | RecordedAgentSourceFormat::Hermes
        | RecordedAgentSourceFormat::ExoHermesSanityChecks => {
            return Err(error(
                &discovered.selected_path,
                0,
                "unknown",
                "unknown",
                "this source format is not imported through recorded-agent discovery",
            ));
        }
    };
    let mut files = Vec::with_capacity(discovered.candidates.len());
    for (path, relative_path, family) in discovered.candidates {
        if source == ImportedAgentSource::AiperfTrajectory {
            if family == ImportedSessionFamily::Session {
                scan_trajectory_header(
                    &path,
                    &mut open_source_file(&path, resolved_source_name(source))?,
                )?;
            }
        } else if source != ImportedAgentSource::HarborAtif
            && scan_source(
                &path,
                open_source_file(&path, resolved_source_name(source))?,
                SourceScanMode::Validate(source),
            )? != Some(source)
        {
            return Err(error(
                &path,
                0,
                resolved_source_name(source),
                "unknown",
                "source marker does not match selected source",
            ));
        }
        files.push(ImportedAgentSourceFile {
            path,
            relative_path,
            family,
        });
    }
    if source == ImportedAgentSource::Codex {
        files.sort_by(|left, right| left.relative_path.cmp(&right.relative_path));
    }
    Ok(ImportedAgentReadSet {
        root: discovered.root,
        selected_path: discovered.selected_path,
        source,
        files,
    })
}

fn discover_selection(
    request: &ImportedAgentSelectionRequest,
) -> Result<DiscoveredImportedSelection, ImportedAgentError> {
    let selected_path = canonical_selected_path(&request.path, request.replay_root.as_deref())?;
    let metadata = fs::symlink_metadata(&selected_path).map_err(|_| {
        error(
            &selected_path,
            0,
            "unknown",
            "unknown",
            "cannot inspect selected path",
        )
    })?;
    let is_directory = metadata.is_dir();
    let is_file = metadata.is_file();
    if !is_directory && !is_file {
        return Err(error(
            &selected_path,
            0,
            "unknown",
            "unknown",
            "selected path must be a regular file or directory",
        ));
    }
    if request.source_format == RecordedAgentSourceFormat::Auto && is_directory {
        return Err(error(
            &selected_path,
            0,
            "unknown",
            "unknown",
            "directory imports require an explicit source_format",
        ));
    }
    if is_file
        && (if request.source_format == RecordedAgentSourceFormat::HarborAtif {
            !selected_path.extension().is_some_and(|ext| ext == "json")
        } else if request.source_format == RecordedAgentSourceFormat::Auto {
            // Auto imports .jsonl session formats and .json ATIF documents
            // alike; content detection (detect_imported_agent_source) names
            // the family or refuses with "no recognized source marker".
            !is_jsonl(&selected_path) && !selected_path.extension().is_some_and(|ext| ext == "json")
        } else {
            !is_jsonl(&selected_path)
        })
    {
        return Err(error(
            &selected_path,
            0,
            "unknown",
            "unknown",
            if request.source_format == RecordedAgentSourceFormat::HarborAtif {
                "selected ATIF source must be a .json file"
            } else {
                "selected session source must be a .jsonl file"
            },
        ));
    }

    let root = resolve_root(&selected_path, is_directory, request.replay_root.as_deref())?;
    #[cfg(unix)]
    let root_directory = open_directory_nofollow(&root)?;
    let candidates = match (request.source_format, is_directory) {
        (RecordedAgentSourceFormat::Codex, true) => enumerate_codex(&selected_path)?,
        (RecordedAgentSourceFormat::Codex | RecordedAgentSourceFormat::Auto, false) => {
            vec![(selected_path.clone(), ImportedSessionFamily::Session)]
        }
        (RecordedAgentSourceFormat::ClaudeCode, true) => {
            enumerate_claude(&selected_path, request.include_subagents.unwrap_or(true))?
        }
        (RecordedAgentSourceFormat::ClaudeCode, false) => {
            vec![(selected_path.clone(), ImportedSessionFamily::Session)]
        }
        (RecordedAgentSourceFormat::AiperfTrajectory, true) => {
            enumerate_trajectory_tree(&selected_path)?
        }
        (RecordedAgentSourceFormat::AiperfTrajectory, false) => {
            trajectory_attempt_candidates(&selected_path)?
        }
        (RecordedAgentSourceFormat::HarborAtif, true) => enumerate_atif(&selected_path)?,
        (RecordedAgentSourceFormat::HarborAtif, false) => {
            vec![(selected_path.clone(), ImportedSessionFamily::Session)]
        }
        (RecordedAgentSourceFormat::EvalRun, _) => {
            return Err(error(
                &selected_path,
                0,
                "unknown",
                "unknown",
                "eval run sources are admitted by `aiperf eval replay` binding, not imported",
            ));
        }
        (RecordedAgentSourceFormat::Auto, true) => {
            return Err(error(
                &selected_path,
                0,
                "unknown",
                "unknown",
                "a directory source needs an explicit source format",
            ));
        }
        (
            RecordedAgentSourceFormat::MiniSweAgent
            | RecordedAgentSourceFormat::Hermes
            | RecordedAgentSourceFormat::ExoHermesSanityChecks,
            _,
        ) => {
            return Err(error(
                &selected_path,
                0,
                "unknown",
                "unknown",
                "this source format is not imported through recorded-agent discovery",
            ));
        }
    };

    let mut canonical_paths = HashSet::new();
    let mut files = Vec::with_capacity(candidates.len());
    for (candidate, family) in candidates {
        let canonical = canonical_regular_file(&candidate, &root)?;
        if !canonical_paths.insert(canonical.clone()) {
            return Err(error(
                &candidate,
                0,
                "unknown",
                "unknown",
                "duplicate canonical source path",
            ));
        }
        let relative_path = canonical.strip_prefix(&root).map_err(|_| {
            error(
                &canonical,
                0,
                "unknown",
                "unknown",
                "source escapes discovery root",
            )
        })?;
        let relative_path = relative_path.to_path_buf();
        if relative_path.as_os_str().is_empty() {
            return Err(error(
                &canonical,
                0,
                "unknown",
                "unknown",
                "invalid root-relative source path",
            ));
        }
        files.push((canonical, relative_path, family));
    }
    Ok(DiscoveredImportedSelection {
        root,
        #[cfg(unix)]
        root_directory,
        selected_path,
        requested_source: request.source_format,
        candidates: files,
    })
}

fn resolve_root(
    selected_path: &Path,
    is_directory: bool,
    replay_root: Option<&Path>,
) -> Result<PathBuf, ImportedAgentError> {
    match replay_root {
        Some(root) => canonical_root(root),
        None if is_directory => canonical_root(selected_path),
        None => selected_path
            .parent()
            .map(canonical_root)
            .transpose()?
            .ok_or_else(|| {
                error(
                    selected_path,
                    0,
                    "unknown",
                    "unknown",
                    "selected file has no parent directory",
                )
            }),
    }
}

fn canonical_selected_path(
    path: &Path,
    replay_root: Option<&Path>,
) -> Result<PathBuf, ImportedAgentError> {
    let requested = if path.is_absolute() {
        path.to_path_buf()
    } else if let Some(root) = replay_root {
        root.join(path)
    } else {
        path.to_path_buf()
    };
    super::super::path_safety::reject_symlink_components(&requested).map_err(|path| {
        error(
            &path,
            0,
            "unknown",
            "unknown",
            "symlink source entries are forbidden",
        )
    })?;
    let selected = fs::canonicalize(&requested).map_err(|_| {
        error(
            &requested,
            0,
            "unknown",
            "unknown",
            "cannot resolve selected path",
        )
    })?;
    if let Some(root) = replay_root {
        let root = canonical_root(root)?;
        if !selected.starts_with(root) {
            return Err(error(
                &requested,
                0,
                "unknown",
                "unknown",
                "selected path escapes replay root",
            ));
        }
    }
    Ok(selected)
}

fn canonical_selected_file(path: &Path) -> Result<PathBuf, ImportedAgentError> {
    super::super::path_safety::reject_symlink_components(path).map_err(|path| {
        error(
            &path,
            0,
            "unknown",
            "unknown",
            "symlink source entries are forbidden",
        )
    })?;
    let selected = fs::canonicalize(path).map_err(|_| {
        error(
            path,
            0,
            "unknown",
            "unknown",
            "cannot resolve selected path",
        )
    })?;
    let metadata = fs::symlink_metadata(&selected).map_err(|_| {
        error(
            &selected,
            0,
            "unknown",
            "unknown",
            "cannot inspect selected path",
        )
    })?;
    let is_supported_extension = is_jsonl(&selected)
        || selected
            .extension()
            .is_some_and(|extension| extension == "json");
    if !metadata.is_file() || !is_supported_extension {
        return Err(error(
            &selected,
            0,
            "unknown",
            "unknown",
            "selected source must be a regular .jsonl or .json file",
        ));
    }
    Ok(selected)
}

fn canonical_root(root: &Path) -> Result<PathBuf, ImportedAgentError> {
    super::super::path_safety::canonical_root_dir(root).map_err(|kind| match kind {
        super::super::path_safety::CanonicalRootError::Symlink(path) => error(
            &path,
            0,
            "unknown",
            "unknown",
            "symlink source entries are forbidden",
        ),
        super::super::path_safety::CanonicalRootError::Canonicalize(path, source) => {
            let _ = source.kind();
            error(&path, 0, "unknown", "unknown", "cannot resolve replay root")
        }
        super::super::path_safety::CanonicalRootError::Inspect(path, source) => {
            let _ = source.kind();
            error(&path, 0, "unknown", "unknown", "cannot inspect replay root")
        }
        super::super::path_safety::CanonicalRootError::NotDirectory(path) => error(
            &path,
            0,
            "unknown",
            "unknown",
            "replay root must be a directory",
        ),
    })
}

fn canonical_regular_file(path: &Path, root: &Path) -> Result<PathBuf, ImportedAgentError> {
    super::super::path_safety::reject_symlink_components(path).map_err(|path| {
        error(
            &path,
            0,
            "unknown",
            "unknown",
            "symlink source entries are forbidden",
        )
    })?;
    let canonical = fs::canonicalize(path)
        .map_err(|_| error(path, 0, "unknown", "unknown", "cannot resolve source file"))?;
    if !canonical.starts_with(root) {
        return Err(error(
            path,
            0,
            "unknown",
            "unknown",
            "source file escapes discovery root",
        ));
    }
    let metadata = fs::symlink_metadata(&canonical).map_err(|_| {
        error(
            &canonical,
            0,
            "unknown",
            "unknown",
            "cannot inspect source file",
        )
    })?;
    if !metadata.is_file() {
        return Err(error(
            &canonical,
            0,
            "unknown",
            "unknown",
            "source entry must be a regular file",
        ));
    }
    Ok(canonical)
}

/// Enumerate Harbor ATIF trajectories below a selected directory.
///
/// A trial records its trajectory at `<trial>/agent/trajectory.json`
/// (multi-step trials relocate it to `<trial>/steps/<name>/agent/`), so the
/// walk selects every regular `trajectory.json` whose parent directory is
/// named `agent`, covering a selected trial directory, an `agent` directory,
/// or a job root holding many trials. Beside the main document, producers
/// record sibling ATIF documents in the same `agent` directory — Terminus2
/// writes `trajectory.summarization-N-{summary,questions,answers}.json` and
/// `trajectory.cont-N.json` there — so a selected `trajectory.json` co-selects
/// every regular sibling matching `trajectory.*.json`. The walk is no-follow
/// and bounded in both depth and selected-file count.
fn enumerate_atif(
    root: &Path,
) -> Result<Vec<(PathBuf, ImportedSessionFamily)>, ImportedAgentError> {
    const MAX_ATIF_WALK_DEPTH: usize = 8;
    let mut files = Vec::new();
    let mut stack = vec![(root.to_path_buf(), 0_usize)];
    if root.file_name().and_then(|name| name.to_str()) == Some("agent") {
        select_atif_agent_dir(root, &mut files)?;
    }
    while let Some((directory, depth)) = stack.pop() {
        if depth == MAX_ATIF_WALK_DEPTH {
            continue;
        }
        let mut entries = fs::read_dir(&directory)
            .map_err(|_| {
                error(
                    &directory,
                    0,
                    "harbor_atif",
                    "unknown",
                    "cannot read source directory",
                )
            })?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| {
                error(
                    &directory,
                    0,
                    "harbor_atif",
                    "unknown",
                    "cannot read source directory",
                )
            })?;
        entries.sort_by_key(|entry| entry.file_name());
        for entry in entries {
            let path = entry.path();
            let metadata = fs::symlink_metadata(&path).map_err(|_| {
                error(
                    &path,
                    0,
                    "harbor_atif",
                    "unknown",
                    "cannot inspect source entry",
                )
            })?;
            if metadata.file_type().is_symlink() {
                return Err(error(
                    &path,
                    0,
                    "harbor_atif",
                    "unknown",
                    "symlink source entries are forbidden",
                ));
            }
            if metadata.is_dir() {
                if entry.file_name() == std::ffi::OsStr::new("agent") {
                    select_atif_agent_dir(&path, &mut files)?;
                }
                stack.push((path, depth + 1));
            }
        }
    }
    files.sort_by(|left, right| left.0.cmp(&right.0));
    files.dedup_by(|left, right| left.0 == right.0);
    if files.is_empty() {
        return Err(error(
            root,
            0,
            "harbor_atif",
            "unknown",
            "no <trial>/agent/trajectory.json found under selected directory",
        ));
    }
    Ok(files)
}

/// Select an `agent` directory's ATIF documents: the main `trajectory.json`
/// plus its sibling `trajectory.*.json` documents (summarization subagent
/// exports and continuation segments). A directory without a regular main
/// document contributes nothing; siblings are never selected on their own.
/// Symlinked documents refuse the selection, matching the walk's no-follow
/// posture.
fn select_atif_agent_dir(
    agent_dir: &Path,
    files: &mut Vec<(PathBuf, ImportedSessionFamily)>,
) -> Result<(), ImportedAgentError> {
    let push_file = |candidate: PathBuf,
                     files: &mut Vec<(PathBuf, ImportedSessionFamily)>|
     -> Result<(), ImportedAgentError> {
        if files.len() >= MAX_ATIF_TRAJECTORIES {
            return Err(error(
                &candidate,
                0,
                "harbor_atif",
                "unknown",
                "ATIF trajectory count budget exceeded (4096 trajectories)",
            ));
        }
        files.push((candidate, ImportedSessionFamily::Session));
        Ok(())
    };
    let main = agent_dir.join("trajectory.json");
    let Ok(main_metadata) = fs::symlink_metadata(&main) else {
        return Ok(());
    };
    if main_metadata.file_type().is_symlink() {
        return Err(error(
            &main,
            0,
            "harbor_atif",
            "unknown",
            "symlink source entries are forbidden",
        ));
    }
    if !main_metadata.is_file() {
        return Ok(());
    }
    push_file(main, files)?;
    let mut entries = fs::read_dir(agent_dir)
        .map_err(|_| {
            error(
                agent_dir,
                0,
                "harbor_atif",
                "unknown",
                "cannot read source directory",
            )
        })?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| {
            error(
                agent_dir,
                0,
                "harbor_atif",
                "unknown",
                "cannot read source directory",
            )
        })?;
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if name == "trajectory.json"
            || !(name.starts_with("trajectory.") && name.ends_with(".json"))
        {
            continue;
        }
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path).map_err(|_| {
            error(
                &path,
                0,
                "harbor_atif",
                "unknown",
                "cannot inspect source entry",
            )
        })?;
        if metadata.file_type().is_symlink() {
            return Err(error(
                &path,
                0,
                "harbor_atif",
                "unknown",
                "symlink source entries are forbidden",
            ));
        }
        if metadata.is_file() {
            push_file(path, files)?;
        }
    }
    Ok(())
}

fn enumerate_codex(
    root: &Path,
) -> Result<Vec<(PathBuf, ImportedSessionFamily)>, ImportedAgentError> {
    let mut stack = vec![root.to_path_buf()];
    let mut files = Vec::new();
    while let Some(directory) = stack.pop() {
        let mut entries = fs::read_dir(&directory)
            .map_err(|_| {
                error(
                    &directory,
                    0,
                    "codex",
                    "unknown",
                    "cannot read source directory",
                )
            })?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| {
                error(
                    &directory,
                    0,
                    "codex",
                    "unknown",
                    "cannot read source directory",
                )
            })?;
        entries.sort_by_key(|entry| entry.file_name());
        for entry in entries.into_iter().rev() {
            let path = entry.path();
            let metadata = fs::symlink_metadata(&path)
                .map_err(|_| error(&path, 0, "codex", "unknown", "cannot inspect source entry"))?;
            if metadata.file_type().is_symlink() {
                return Err(error(
                    &path,
                    0,
                    "codex",
                    "unknown",
                    "symlink source entries are forbidden",
                ));
            }
            if metadata.is_dir() {
                stack.push(path);
            } else if metadata.is_file() && is_jsonl(&path) {
                files.push((path, ImportedSessionFamily::Session));
            }
        }
    }
    files.sort_by(|left, right| left.0.cmp(&right.0));
    Ok(files)
}

fn enumerate_claude(
    root: &Path,
    include_subagents: bool,
) -> Result<Vec<(PathBuf, ImportedSessionFamily)>, ImportedAgentError> {
    let mut entries = fs::read_dir(root)
        .map_err(|_| {
            error(
                root,
                0,
                "claude_code",
                "unknown",
                "cannot read source directory",
            )
        })?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| {
            error(
                root,
                0,
                "claude_code",
                "unknown",
                "cannot read source directory",
            )
        })?;
    entries.sort_by_key(|entry| entry.file_name());
    let mut mains = Vec::new();
    for entry in entries {
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path).map_err(|_| {
            error(
                &path,
                0,
                "claude_code",
                "unknown",
                "cannot inspect source entry",
            )
        })?;
        if metadata.file_type().is_symlink() {
            return Err(error(
                &path,
                0,
                "claude_code",
                "unknown",
                "symlink source entries are forbidden",
            ));
        }
        if metadata.is_file() && is_jsonl(&path) {
            mains.push(path);
        }
    }
    let mut files = mains
        .iter()
        .cloned()
        .map(|path| (path, ImportedSessionFamily::Session))
        .collect::<Vec<_>>();
    if include_subagents {
        for main in mains {
            let Some(stem) = main.file_stem() else {
                continue;
            };
            let subagents = root.join(stem).join("subagents");
            if !subagents.exists() {
                continue;
            }
            super::super::path_safety::reject_symlink_components(&subagents).map_err(|path| {
                error(
                    &path,
                    0,
                    "unknown",
                    "unknown",
                    "symlink source entries are forbidden",
                )
            })?;
            let metadata = fs::symlink_metadata(&subagents).map_err(|_| {
                error(
                    &subagents,
                    0,
                    "claude_code",
                    "unknown",
                    "cannot inspect subagent directory",
                )
            })?;
            if !metadata.is_dir() {
                return Err(error(
                    &subagents,
                    0,
                    "claude_code",
                    "unknown",
                    "subagent path must be a directory",
                ));
            }
            let mut subagent_entries = fs::read_dir(&subagents)
                .map_err(|_| {
                    error(
                        &subagents,
                        0,
                        "claude_code",
                        "unknown",
                        "cannot read subagent directory",
                    )
                })?
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| {
                    error(
                        &subagents,
                        0,
                        "claude_code",
                        "unknown",
                        "cannot read subagent directory",
                    )
                })?;
            subagent_entries.sort_by_key(|entry| entry.file_name());
            for entry in subagent_entries {
                let path = entry.path();
                let metadata = fs::symlink_metadata(&path).map_err(|_| {
                    error(
                        &path,
                        0,
                        "claude_code",
                        "unknown",
                        "cannot inspect subagent entry",
                    )
                })?;
                if metadata.file_type().is_symlink() {
                    return Err(error(
                        &path,
                        0,
                        "claude_code",
                        "unknown",
                        "symlink source entries are forbidden",
                    ));
                }
                if metadata.is_file() && is_agent_subagent_name(&path) {
                    files.push((path, ImportedSessionFamily::Subagent));
                }
            }
        }
    }
    Ok(files)
}

/// Enumerate one trajectory trial directory's members: the log plus its
/// payload index and content-addressed store. The log's parent is the trial
/// directory.
fn trajectory_attempt_candidates(
    log: &Path,
) -> Result<Vec<(PathBuf, ImportedSessionFamily)>, ImportedAgentError> {
    let mut files = vec![(log.to_path_buf(), ImportedSessionFamily::Session)];
    let trial_dir = log.parent().ok_or_else(|| {
        error(
            log,
            0,
            "aiperf_trajectory",
            "unknown",
            "selected trajectory log has no parent directory",
        )
    })?;
    files.extend(trajectory_payload_files(trial_dir)?);
    Ok(files)
}

/// Select `blobs.idx` and the flat `blobs/` store beside a trajectory log, when
/// present. A Summary/Off-mode log has no payload store; the parser's resolver
/// refuses it there, so discovery selects what exists without inventing files.
fn trajectory_payload_files(
    trial_dir: &Path,
) -> Result<Vec<(PathBuf, ImportedSessionFamily)>, ImportedAgentError> {
    let mut files = Vec::new();
    let index = trial_dir.join("blobs.idx");
    match fs::symlink_metadata(&index) {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            return Err(error(
                &index,
                0,
                "aiperf_trajectory",
                "unknown",
                "symlink source entries are forbidden",
            ));
        }
        Ok(metadata) if metadata.is_file() => {
            files.push((index, ImportedSessionFamily::Payload));
        }
        _ => {}
    }
    let blobs = trial_dir.join("blobs");
    match fs::symlink_metadata(&blobs) {
        Ok(metadata) if metadata.is_dir() => {
            let mut entries = fs::read_dir(&blobs)
                .map_err(|_| {
                    error(
                        &blobs,
                        0,
                        "aiperf_trajectory",
                        "unknown",
                        "cannot read trajectory blob store",
                    )
                })?
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| {
                    error(
                        &blobs,
                        0,
                        "aiperf_trajectory",
                        "unknown",
                        "cannot read trajectory blob store",
                    )
                })?;
            entries.sort_by_key(|entry| entry.file_name());
            let mut blob_count = 0_usize;
            for entry in entries {
                let path = entry.path();
                let metadata = fs::symlink_metadata(&path).map_err(|_| {
                    error(
                        &path,
                        0,
                        "aiperf_trajectory",
                        "unknown",
                        "cannot inspect trajectory blob",
                    )
                })?;
                if metadata.file_type().is_symlink() {
                    return Err(error(
                        &path,
                        0,
                        "aiperf_trajectory",
                        "unknown",
                        "symlink source entries are forbidden",
                    ));
                }
                if metadata.is_file() {
                    blob_count += 1;
                    if blob_count > MAX_TRAJECTORY_PAYLOAD_FILES {
                        return Err(error(
                            &blobs,
                            0,
                            "aiperf_trajectory",
                            "unknown",
                            "trajectory payload file count budget exceeded (65536 blobs per attempt)",
                        ));
                    }
                    files.push((path, ImportedSessionFamily::Payload));
                }
            }
        }
        Ok(_) => {
            return Err(error(
                &blobs,
                0,
                "aiperf_trajectory",
                "unknown",
                "trajectory blob store must be a directory",
            ));
        }
        Err(_) => {}
    }
    Ok(files)
}

/// Walk a directory tree for `aiperf.trajectory/1` trial directories (a
/// directory holding a regular `trajectory.jsonl`), selecting each trial's
/// log, index and payload store. Deterministic: candidates are path-sorted.
fn enumerate_trajectory_tree(
    root: &Path,
) -> Result<Vec<(PathBuf, ImportedSessionFamily)>, ImportedAgentError> {
    let mut stack = vec![(root.to_path_buf(), 0_usize)];
    let mut attempt_dirs = Vec::new();
    while let Some((directory, depth)) = stack.pop() {
        let mut entries = fs::read_dir(&directory)
            .map_err(|_| {
                error(
                    &directory,
                    0,
                    "aiperf_trajectory",
                    "unknown",
                    "cannot read source directory",
                )
            })?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| {
                error(
                    &directory,
                    0,
                    "aiperf_trajectory",
                    "unknown",
                    "cannot read source directory",
                )
            })?;
        entries.sort_by_key(|entry| entry.file_name());
        let mut has_log = false;
        let mut subdirs = Vec::new();
        for entry in entries {
            let path = entry.path();
            let metadata = fs::symlink_metadata(&path).map_err(|_| {
                error(
                    &path,
                    0,
                    "aiperf_trajectory",
                    "unknown",
                    "cannot inspect source entry",
                )
            })?;
            if metadata.file_type().is_symlink() {
                return Err(error(
                    &path,
                    0,
                    "aiperf_trajectory",
                    "unknown",
                    "symlink source entries are forbidden",
                ));
            }
            if metadata.is_dir() {
                subdirs.push(path);
            } else if metadata.is_file()
                && path.file_name().and_then(|n| n.to_str()) == Some("trajectory.jsonl")
            {
                has_log = true;
            }
        }
        if has_log {
            // A trial directory's subtree (blobs/, artifacts/, verifier
            // output) is payload, never a nest of trials: do not descend.
            attempt_dirs.push(directory);
            if attempt_dirs.len() > MAX_TRAJECTORY_ATTEMPTS {
                return Err(error(
                    root,
                    0,
                    "aiperf_trajectory",
                    "unknown",
                    "trajectory attempt count budget exceeded (4096 per tree)",
                ));
            }
        } else if depth < MAX_TRAJECTORY_WALK_DEPTH {
            for subdir in subdirs {
                stack.push((subdir, depth + 1));
            }
        }
    }
    attempt_dirs.sort();
    if attempt_dirs.is_empty() {
        return Err(error(
            root,
            0,
            "aiperf_trajectory",
            "unknown",
            "no aiperf.trajectory/1 attempt directory (trajectory.jsonl) under the selected path",
        ));
    }
    let mut files = Vec::new();
    for trial_dir in attempt_dirs {
        files.extend(trajectory_attempt_candidates(
            &trial_dir.join("trajectory.jsonl"),
        )?);
    }
    Ok(files)
}

/// The `aiperf.trajectory/1` record shape: integer `seq`, array `path`,
/// integer `at_ns`, single-key object `event`.
fn has_trajectory_record_shape(bytes: &[u8]) -> bool {
    serde_json::from_slice::<Value>(bytes)
        .ok()
        .is_some_and(|value| {
            value.as_object().is_some_and(|object| {
                object.get("seq").is_some_and(Value::is_number)
                    && object.get("path").is_some_and(Value::is_array)
                    && object.get("at_ns").is_some_and(Value::is_number)
                    && object
                        .get("event")
                        .and_then(Value::as_object)
                        .is_some_and(|event| event.len() == 1)
            })
        })
}

/// Prove one trajectory log's format before it is copied: the first non-empty
/// line must carry the `aiperf.trajectory/1` record shape (integer `seq`,
/// array `path`, integer `at_ns`, single-key object `event`). Strict decoding
/// stays with the parser, so a record whose event variant postdates this
/// build still reaches the parser's typed refusal.
fn scan_trajectory_header(path: &Path, file: &mut fs::File) -> Result<(), ImportedAgentError> {
    let mut reader = BufReader::new(file);
    let mut bytes = Vec::new();
    let mut line = 0;
    loop {
        bytes.clear();
        let read = reader
            .by_ref()
            .take(aiperf_core::model::agent::trajectory::MAX_INLINE_RECORD_BYTES as u64 + 1)
            .read_until(b'\n', &mut bytes)
            .map_err(|_| {
                error(
                    path,
                    line.max(1),
                    "aiperf_trajectory",
                    "unknown",
                    "cannot read source file",
                )
            })?;
        if read == 0 {
            break;
        }
        line += 1;
        if bytes.len() > aiperf_core::model::agent::trajectory::MAX_INLINE_RECORD_BYTES {
            return Err(error(
                path,
                line,
                "aiperf_trajectory",
                "unknown",
                "trajectory record exceeds the inline byte bound",
            ));
        }
        if bytes.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        if !has_trajectory_record_shape(&bytes) {
            return Err(error(
                path,
                line,
                "aiperf_trajectory",
                "unknown",
                "source marker does not match selected source",
            ));
        }
        return Ok(());
    }
    Err(error(
        path,
        0,
        "aiperf_trajectory",
        "unknown",
        "no recognized source marker in scan",
    ))
}

fn open_source_file(path: &Path, source: &'static str) -> Result<fs::File, ImportedAgentError> {
    #[cfg(unix)]
    let file = {
        use std::os::unix::fs::OpenOptionsExt;
        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(path)
    }
    .map_err(|_| error(path, 0, source, "unknown", "cannot read source file"))?;
    #[cfg(not(unix))]
    let file = std::fs::File::open(path)
        .map_err(|_| error(path, 0, source, "unknown", "cannot read source file"))?;
    let metadata = file
        .metadata()
        .map_err(|_| error(path, 0, source, "unknown", "cannot inspect source file"))?;
    if !metadata.is_file() {
        return Err(error(
            path,
            0,
            source,
            "unknown",
            "source must be a regular file",
        ));
    }
    Ok(file)
}

#[cfg(unix)]
fn open_directory_nofollow(path: &Path) -> Result<fs::File, ImportedAgentError> {
    use std::os::unix::fs::OpenOptionsExt;

    let mut directory = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_CLOEXEC | libc::O_NOFOLLOW | directory_open_flags())
        .open(Path::new("/"))
        .map_err(|_| error(path, 0, "unknown", "unknown", "cannot read replay root"))?;
    let relative = path.strip_prefix(Path::new("/")).map_err(|_| {
        error(
            path,
            0,
            "unknown",
            "unknown",
            "replay root must be absolute",
        )
    })?;
    for component in relative.components() {
        let Component::Normal(name) = component else {
            return Err(error(
                path,
                0,
                "unknown",
                "unknown",
                "invalid replay root component",
            ));
        };
        directory = openat_nofollow(
            directory.as_raw_fd(),
            name,
            directory_open_flags(),
            path,
            "unknown",
        )?;
    }
    Ok(directory)
}

#[cfg(unix)]
fn open_source_file_beneath(
    root: &fs::File,
    relative_path: &Path,
    source_path: &Path,
    source: &'static str,
) -> Result<fs::File, ImportedAgentError> {
    let mut components = relative_path.components().peekable();
    let mut directory = None;
    while let Some(component) = components.next() {
        let directory_fd = directory
            .as_ref()
            .map_or_else(|| root.as_raw_fd(), AsRawFd::as_raw_fd);
        let Component::Normal(name) = component else {
            return Err(error(
                source_path,
                0,
                source,
                "unknown",
                "invalid root-relative source path",
            ));
        };
        if components.peek().is_none() {
            let file = openat_nofollow(
                directory_fd,
                name,
                libc::O_RDONLY | libc::O_NONBLOCK,
                source_path,
                source,
            )?;
            let metadata = file.metadata().map_err(|_| {
                error(
                    source_path,
                    0,
                    source,
                    "unknown",
                    "cannot inspect source file",
                )
            })?;
            if !metadata.is_file() {
                return Err(error(
                    source_path,
                    0,
                    source,
                    "unknown",
                    "source must be a regular file",
                ));
            }
            return Ok(file);
        }
        let next = openat_nofollow(
            directory_fd,
            name,
            directory_open_flags(),
            source_path,
            source,
        )?;
        directory = Some(next);
    }
    Err(error(
        source_path,
        0,
        source,
        "unknown",
        "invalid root-relative source path",
    ))
}

pub(super) fn open_atif_read_set_file(
    read_set: &ImportedAgentReadSet,
    file: &ImportedAgentSourceFile,
) -> Result<fs::File, ImportedAgentError> {
    #[cfg(unix)]
    {
        let root = open_directory_nofollow(&read_set.root)?;
        open_source_file_beneath(&root, &file.relative_path, &file.path, "harbor_atif")
    }
    #[cfg(not(unix))]
    {
        let _ = read_set;
        Err(error(
            &file.path,
            0,
            "harbor_atif",
            "unknown",
            "secure ATIF source reads are unavailable on this platform",
        ))
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
const fn directory_open_flags() -> libc::c_int {
    libc::O_PATH | libc::O_DIRECTORY
}

#[cfg(target_vendor = "apple")]
const fn directory_open_flags() -> libc::c_int {
    libc::O_SEARCH | libc::O_DIRECTORY
}

#[cfg(all(
    unix,
    not(any(target_os = "linux", target_os = "android", target_vendor = "apple"))
))]
const fn directory_open_flags() -> libc::c_int {
    libc::O_RDONLY | libc::O_DIRECTORY
}

#[cfg(unix)]
fn openat_nofollow(
    directory_fd: RawFd,
    name: &std::ffi::OsStr,
    flags: libc::c_int,
    source_path: &Path,
    source: &'static str,
) -> Result<fs::File, ImportedAgentError> {
    let name = CString::new(name.as_bytes()).map_err(|_| {
        error(
            source_path,
            0,
            source,
            "unknown",
            "invalid source path component",
        )
    })?;
    // SAFETY: `directory_fd` is borrowed from a live `File`, `name` is NUL-terminated, and
    // `openat` does not retain either argument after returning.
    let descriptor = unsafe {
        libc::openat(
            directory_fd,
            name.as_ptr(),
            flags | libc::O_CLOEXEC | libc::O_NOFOLLOW,
        )
    };
    if descriptor < 0 {
        return Err(error(
            source_path,
            0,
            source,
            "unknown",
            "cannot read source file",
        ));
    }
    // SAFETY: a nonnegative `openat` result is a newly owned descriptor transferred exactly once.
    let descriptor = unsafe { OwnedFd::from_raw_fd(descriptor) };
    Ok(fs::File::from(descriptor))
}

fn scan_source<R: std::io::Read>(
    path: &Path,
    source_bytes: R,
    mode: SourceScanMode,
) -> Result<Option<ImportedAgentSource>, ImportedAgentError> {
    let source = match mode {
        SourceScanMode::Detect => "unknown",
        SourceScanMode::Validate(expected) => resolved_source_name(expected),
    };
    if path
        .extension()
        .is_some_and(|extension| extension == "json")
    {
        return scan_atif_document(path, source_bytes, mode);
    }
    let mut reader = BufReader::new(source_bytes);
    let mut bytes = Vec::new();
    let mut line = 0;
    let mut records = 0;
    let mut detected = None;
    loop {
        if matches!(mode, SourceScanMode::Detect) && records == SCAN_RECORD_LIMIT {
            break;
        }
        bytes.clear();
        let read = reader.read_until(b'\n', &mut bytes).map_err(|_| {
            error(
                path,
                line.max(1),
                source,
                "unknown",
                "cannot read source file",
            )
        })?;
        if read == 0 {
            break;
        }
        line += 1;
        if bytes.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        records += 1;
        let value: Value = serde_json::from_slice(&bytes)
            .map_err(|_| error(path, line, source, "unknown", "invalid JSON"))?;
        let object = value.as_object().ok_or_else(|| {
            error(
                path,
                line,
                source,
                "unknown",
                "record must be a JSON object",
            )
        })?;
        let record_type = object.get("type").and_then(Value::as_str);
        let has_object_payload = object.get("payload").is_some_and(Value::is_object);
        let is_codex = matches!(
            record_type,
            Some("session_meta" | "event_msg" | "response_item" | "turn_context")
        ) && has_object_payload;
        let is_claude = object.contains_key("sessionId")
            && (object.contains_key("parentUuid")
                || matches!(
                    record_type,
                    Some("permission-mode" | "file-history-snapshot" | "summary")
                ));
        if is_codex && is_claude {
            return Err(error(
                path,
                line,
                "unknown",
                "unknown",
                "ambiguous source markers",
            ));
        }
        let marker = if is_codex {
            Some(ImportedAgentSource::Codex)
        } else if is_claude {
            Some(ImportedAgentSource::ClaudeCode)
        } else {
            None
        };
        #[allow(clippy::collapsible_if)]
        if let Some(marker) = marker {
            if let SourceScanMode::Validate(expected) = mode
                && marker != expected
            {
                return Err(error(
                    path,
                    line,
                    resolved_source_name(expected),
                    "unknown",
                    "source marker does not match selected source",
                ));
            }
            if let Some(previous) = detected
                && previous != marker
            {
                return Err(error(
                    path,
                    line,
                    "unknown",
                    "unknown",
                    "ambiguous source markers",
                ));
            }
            detected = Some(marker);
        }
    }
    Ok(detected)
}

fn scan_atif_document<R: Read>(
    path: &Path,
    source_bytes: R,
    mode: SourceScanMode,
) -> Result<Option<ImportedAgentSource>, ImportedAgentError> {
    let source = match mode {
        SourceScanMode::Detect => "unknown",
        SourceScanMode::Validate(expected) => resolved_source_name(expected),
    };
    let mut bytes = Vec::new();
    source_bytes
        .take(ATIF_MAX_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| error(path, 0, source, "unknown", "cannot read source file"))?;
    if bytes.len() as u64 > ATIF_MAX_BYTES {
        return Err(error(
            path,
            0,
            source,
            "unknown",
            "ATIF byte budget exceeded (8 MiB per trajectory)",
        ));
    }
    let value: Value = serde_json::from_slice(&bytes)
        .map_err(|json_error| error(path, json_error.line(), source, "unknown", "invalid JSON"))?;
    if !super::atif::has_supported_atif_trajectory_shape(&value) {
        return Ok(None);
    }
    let marker = ImportedAgentSource::HarborAtif;
    if let SourceScanMode::Validate(expected) = mode
        && marker != expected
    {
        return Err(error(
            path,
            1,
            resolved_source_name(expected),
            "unknown",
            "source marker does not match selected source",
        ));
    }
    Ok(Some(marker))
}

fn is_jsonl(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.ends_with(".jsonl"))
}

fn is_agent_subagent_name(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    let Some(stem) = name.strip_suffix(".jsonl") else {
        return false;
    };
    stem.strip_prefix("agent-")
        .is_some_and(|identifier| !identifier.is_empty())
}

fn resolved_source_name(source: ImportedAgentSource) -> &'static str {
    match source {
        ImportedAgentSource::Codex => "codex",
        ImportedAgentSource::ClaudeCode => "claude_code",
        ImportedAgentSource::AiperfTrajectory => "aiperf_trajectory",
        ImportedAgentSource::HarborAtif => "harbor_atif",
    }
}

fn error(
    path: &Path,
    line: usize,
    source: &'static str,
    record_label: &'static str,
    detail: &'static str,
) -> ImportedAgentError {
    ImportedAgentError::new(path, line, source, record_label, detail)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use aiperf_core::config::model::dataset::AtifAggregatedStepPolicy;
    use std::os::unix::fs::symlink;

    const DESCRIPTOR_LIMIT_CHILD_ENV: &str = "AIPERF_IMPORTED_ACQUISITION_DESCRIPTOR_LIMIT";

    fn auto_atif_fixture() -> Value {
        serde_json::json!({
            "schema_version": "ATIF-v1.8",
            "session_id": "atif-auto-session",
            "trajectory_id": "atif-auto-trajectory",
            "agent": {
                "name": "harbor-test-agent",
                "version": "1.0.0",
                "model_name": "test-model"
            },
            "steps": [
                {
                    "step_id": 1,
                    "source": "system",
                    "message": "Follow the task instructions."
                },
                {
                    "step_id": 2,
                    "source": "user",
                    "message": "Summarize the recording."
                },
                {
                    "step_id": 3,
                    "source": "agent",
                    "message": "Done.",
                    "model_name": "test-model",
                    "llm_call_count": 1
                }
            ]
        })
    }

    #[test]
    fn imported_acquisition_materializes_explicit_sources_with_bounded_descriptors() {
        if std::env::var_os(DESCRIPTOR_LIMIT_CHILD_ENV).is_some() {
            let mut limit = std::mem::MaybeUninit::<libc::rlimit>::uninit();
            unsafe {
                assert_eq!(libc::getrlimit(libc::RLIMIT_NOFILE, limit.as_mut_ptr()), 0);
            }
            let mut limit = unsafe { limit.assume_init() };
            limit.rlim_cur = limit.rlim_cur.min(32);
            unsafe {
                assert_eq!(libc::setrlimit(libc::RLIMIT_NOFILE, &limit), 0);
            }
            let temporary = tempfile::tempdir().unwrap();
            for index in 0..64 {
                std::fs::write(
                    temporary.path().join(format!("session-{index:03}.jsonl")),
                    b"{\"type\":\"session_meta\",\"payload\":{}}\n",
                )
                .unwrap();
            }
            let request = ImportedAgentSelectionRequest::new(
                temporary.path().to_path_buf(),
                None,
                RecordedAgentSourceFormat::Codex,
                None,
            )
            .unwrap();
            let selection = request.acquire().expect("acquire all explicit sources");
            assert_eq!(selection.read_set().files.len(), 64);
            return;
        }

        let exact_test = "graph::recorded_agent::agent_recording::import::discovery::tests::imported_acquisition_materializes_explicit_sources_with_bounded_descriptors";
        let executable = std::env::current_exe().unwrap();
        let listed = std::process::Command::new(&executable)
            .arg("--list")
            .output()
            .expect("list descriptor-limited acquisition child");
        assert!(listed.status.success(), "listing child tests failed");
        let listed = String::from_utf8(listed.stdout).expect("child test list is UTF-8");
        assert!(
            listed
                .lines()
                .any(|line| line.strip_suffix(": test") == Some(exact_test)),
            "descriptor-limited child test is registered"
        );
        let status = std::process::Command::new(executable)
            .arg("--exact")
            .arg(exact_test)
            .arg("--nocapture")
            .env(DESCRIPTOR_LIMIT_CHILD_ENV, "1")
            .status()
            .expect("run descriptor-limited acquisition child");
        assert!(
            status.success(),
            "descriptor-limited child failed: {status}"
        );
    }

    #[test]
    fn imported_acquisition_opened_source_copy_is_bound_to_open_inode() {
        let temporary = tempfile::tempdir().unwrap();
        let source = temporary.path().join("session.jsonl");
        let replacement = temporary.path().join("replacement.jsonl");
        let original = b"{\"type\":\"session_meta\",\"payload\":{\"id\":\"original\"}}\n";
        std::fs::write(&source, original).unwrap();

        let mut discovered = discover_selection(
            &ImportedAgentSelectionRequest::new(
                source.clone(),
                None,
                RecordedAgentSourceFormat::Codex,
                None,
            )
            .unwrap(),
        )
        .unwrap();
        let (source_path, relative_path, family) = discovered.candidates.remove(0);
        let opened =
            OpenedImportedAgentSource::open(&discovered, source_path, relative_path, family)
                .expect("open original source once");
        std::fs::write(
            &replacement,
            b"{\"type\":\"session_meta\",\"payload\":{\"id\":\"replacement\"}}\n",
        )
        .unwrap();
        std::fs::rename(&replacement, &source).unwrap();

        let scratch = tempfile::tempdir().unwrap();
        let file = opened
            .materialize(scratch.path(), ImportedAgentSource::Codex)
            .expect("materialize opened source");
        assert_eq!(std::fs::read(file.path).unwrap(), original);
    }

    #[test]
    fn imported_acquisition_refuses_ancestor_symlink_swap_after_discovery() {
        let root = tempfile::tempdir().unwrap();
        let sessions = root.path().join("sessions");
        std::fs::create_dir(&sessions).unwrap();
        let source = sessions.join("session.jsonl");
        std::fs::write(
            &source,
            b"{\"type\":\"session_meta\",\"payload\":{\"id\":\"original\"}}\n",
        )
        .unwrap();
        let outside = tempfile::tempdir().unwrap();
        let outside_bytes = b"{\"type\":\"session_meta\",\"payload\":{\"id\":\"outside\"}}\n";
        std::fs::write(outside.path().join("session.jsonl"), outside_bytes).unwrap();
        let request = ImportedAgentSelectionRequest::new(
            root.path().to_path_buf(),
            None,
            RecordedAgentSourceFormat::Codex,
            None,
        )
        .unwrap();
        let mut discovered = discover_selection(&request).unwrap();
        let (source_path, relative_path, family) = discovered.candidates.remove(0);

        std::fs::rename(&sessions, root.path().join("validated-sessions")).unwrap();
        symlink(outside.path(), &sessions).unwrap();

        let snapshot = tempfile::tempdir().unwrap();
        let result = OpenedImportedAgentSource::open(
            &discovered,
            source_path,
            relative_path.clone(),
            family,
        )
        .and_then(|opened| opened.materialize(snapshot.path(), ImportedAgentSource::Codex));

        assert!(
            result.is_err(),
            "acquisition must refuse a source whose validated ancestor became a symlink"
        );
        assert_ne!(
            std::fs::read(snapshot.path().join(relative_path))
                .ok()
                .as_deref(),
            Some(outside_bytes.as_slice()),
            "outside bytes must not enter the acquired snapshot"
        );
    }

    #[test]
    fn imported_acquisition_refuses_fifo_replacement_without_blocking() {
        use std::sync::mpsc::RecvTimeoutError;
        use std::time::Duration;

        let temporary = tempfile::tempdir().unwrap();
        let source = temporary.path().join("session.jsonl");
        std::fs::write(&source, b"{\"type\":\"session_meta\",\"payload\":{}}\n").unwrap();
        let mut discovered = discover_selection(
            &ImportedAgentSelectionRequest::new(
                source.clone(),
                None,
                RecordedAgentSourceFormat::Codex,
                None,
            )
            .unwrap(),
        )
        .unwrap();
        let (source_path, relative_path, family) = discovered.candidates.remove(0);
        std::fs::remove_file(&source).unwrap();
        let fifo = CString::new(source.as_os_str().as_bytes()).unwrap();
        // SAFETY: `fifo` is a live, NUL-free temporary path and the mode is valid.
        assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);

        let (sender, receiver) = std::sync::mpsc::channel();
        let reader = std::thread::spawn(move || {
            let result =
                OpenedImportedAgentSource::open(&discovered, source_path, relative_path, family);
            let _ = sender.send(result);
        });
        let result = match receiver.recv_timeout(Duration::from_secs(1)) {
            Ok(result) => result,
            Err(RecvTimeoutError::Timeout) => {
                let _writer = std::fs::OpenOptions::new()
                    .write(true)
                    .open(&source)
                    .expect("unblock FIFO reader");
                let _ = receiver.recv_timeout(Duration::from_secs(1));
                reader.join().expect("reader thread");
                panic!("recording FIFO open blocked before rejecting its file type");
            }
            Err(RecvTimeoutError::Disconnected) => panic!("reader disconnected"),
        };
        reader.join().expect("reader thread");
        assert!(result.is_err());
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[test]
    fn imported_acquisition_supports_source_beneath_search_only_ancestor() {
        let temporary = tempfile::tempdir().unwrap();
        let search_only = temporary.path().join("search-only");
        std::fs::create_dir(&search_only).unwrap();
        let source = search_only.join("session.jsonl");
        std::fs::write(&source, b"{\"type\":\"session_meta\",\"payload\":{}}\n").unwrap();
        std::fs::set_permissions(&search_only, std::fs::Permissions::from_mode(0o111)).unwrap();

        let result = ImportedAgentSelectionRequest::new(
            source,
            None,
            RecordedAgentSourceFormat::Codex,
            None,
        )
        .and_then(ImportedAgentSelectionRequest::acquire);

        std::fs::set_permissions(&search_only, std::fs::Permissions::from_mode(0o700)).unwrap();
        let error = result.err();
        assert!(error.is_none(), "search-only ancestors failed: {error:?}");
    }

    #[test]
    fn imported_acquisition_auto_jsonl_owns_original_after_path_replacement() {
        let temporary = tempfile::tempdir().unwrap();
        let source = temporary.path().join("session.jsonl");
        std::fs::write(
            &source,
            concat!(
                "{\"type\":\"session_meta\",\"payload\":{\"id\":\"original\"}}\n",
                "{\"type\":\"response_item\",\"payload\":{\"type\":\"message\",\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"prompt\"}]}}\n",
                "{\"type\":\"response_item\",\"payload\":{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"answer\"}]}}\n",
            ),
        )
        .unwrap();
        let request = ImportedAgentSelectionRequest::new(
            source.clone(),
            None,
            RecordedAgentSourceFormat::Auto,
            None,
        )
        .unwrap();
        let selection = request.acquire().unwrap();
        std::fs::write(
            &source,
            b"{\"type\":\"session_meta\",\"payload\":{\"id\":\"replacement\"}}\n",
        )
        .unwrap();

        let sessions = super::super::parse_imported_agent_sessions(
            selection.read_set(),
            AtifAggregatedStepPolicy::Refuse,
        )
        .unwrap();
        assert_eq!(selection.read_set().source, ImportedAgentSource::Codex);
        assert_eq!(sessions[0].session_id, "original");
    }

    #[test]
    fn auto_discovery_imports_compact_and_pretty_atif_json() {
        let document = auto_atif_fixture();
        for bytes in [
            serde_json::to_vec(&document).unwrap(),
            serde_json::to_vec_pretty(&document).unwrap(),
        ] {
            let temporary = tempfile::tempdir().unwrap();
            let source = temporary.path().join("trajectory.json");
            std::fs::write(&source, &bytes).unwrap();

            assert_eq!(
                detect_imported_agent_source(&source).unwrap(),
                ImportedAgentSource::HarborAtif
            );
            let read_set = discover_imported_agent_read_set(
                &source,
                None,
                RecordedAgentSourceFormat::Auto,
                None,
            )
            .unwrap();
            assert_eq!(read_set.source, ImportedAgentSource::HarborAtif);
            let sessions = super::super::parse_imported_agent_sessions(
                &read_set,
                AtifAggregatedStepPolicy::Refuse,
            )
            .unwrap();
            assert_eq!(sessions.len(), 1);
            assert_eq!(sessions[0].session_id, "atif-auto-trajectory");

            let selection = ImportedAgentSelectionRequest::new(
                source,
                None,
                RecordedAgentSourceFormat::Auto,
                None,
            )
            .and_then(ImportedAgentSelectionRequest::acquire)
            .unwrap();
            assert_eq!(selection.read_set().source, ImportedAgentSource::HarborAtif);
            assert_eq!(
                std::fs::read(&selection.read_set().files[0].path).unwrap(),
                bytes
            );
            let sessions = super::super::parse_imported_agent_sessions(
                selection.read_set(),
                AtifAggregatedStepPolicy::Refuse,
            )
            .unwrap();
            assert_eq!(sessions.len(), 1);
            assert_eq!(sessions[0].session_id, "atif-auto-trajectory");
        }
    }

    #[test]
    fn auto_discovery_rejects_unsupported_json_document() {
        let temporary = tempfile::tempdir().unwrap();
        let source = temporary.path().join("trajectory.json");
        std::fs::write(&source, br#"{"kind":"unsupported","items":[]}"#).unwrap();

        let error = detect_imported_agent_source(&source).unwrap_err();
        assert!(
            error.to_string().contains("no recognized source marker"),
            "{error}"
        );
        let error =
            discover_imported_agent_read_set(&source, None, RecordedAgentSourceFormat::Auto, None)
                .unwrap_err();
        assert!(
            error.to_string().contains("no recognized source marker"),
            "{error}"
        );
        let error =
            ImportedAgentSelectionRequest::new(source, None, RecordedAgentSourceFormat::Auto, None)
                .and_then(ImportedAgentSelectionRequest::acquire)
                .map(|_| ())
                .expect_err("unsupported JSON must not be acquired");
        assert!(
            error.to_string().contains("no recognized source marker"),
            "{error}"
        );
    }

    #[test]
    fn auto_atif_detection_enforces_byte_budget() {
        let temporary = tempfile::tempdir().unwrap();
        let source = temporary.path().join("trajectory.json");
        std::fs::write(&source, vec![b' '; ATIF_MAX_BYTES as usize + 1]).unwrap();

        let error = detect_imported_agent_source(&source).unwrap_err();
        assert!(
            error.to_string().contains("ATIF byte budget exceeded"),
            "{error}"
        );
        let error =
            ImportedAgentSelectionRequest::new(source, None, RecordedAgentSourceFormat::Auto, None)
                .and_then(ImportedAgentSelectionRequest::acquire)
                .map(|_| ())
                .expect_err("oversize ATIF input must not be acquired");
        assert!(
            error.to_string().contains("ATIF byte budget exceeded"),
            "{error}"
        );
    }

    #[test]
    fn imported_acquisition_validates_late_explicit_records() {
        let temporary = tempfile::tempdir().unwrap();
        let source = temporary.path().join("session.jsonl");
        std::fs::write(
            &source,
            format!(
                "{}{{not-json}}\n",
                "{\"type\":\"session_meta\",\"payload\":{}}\n".repeat(SCAN_RECORD_LIMIT)
            ),
        )
        .unwrap();

        let request = ImportedAgentSelectionRequest::new(
            source,
            None,
            RecordedAgentSourceFormat::Codex,
            None,
        )
        .unwrap();
        assert!(request.acquire().is_err());
    }

    #[test]
    fn snapshot_read_rejects_symlink_replacement() {
        let temporary = tempfile::tempdir().unwrap();
        let source = temporary.path().join("session.jsonl");
        let outside = temporary.path().join("outside.jsonl");
        std::fs::write(&outside, b"outside").unwrap();
        symlink(&outside, &source).unwrap();

        let error = open_source_file(&source, "codex").unwrap_err().to_string();
        assert!(error.contains("cannot read source file"), "{error}");
    }
}
