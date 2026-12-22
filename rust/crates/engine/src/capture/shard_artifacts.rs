// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-shard artifact merging for sharded exact-fold execution.
//!
//! Streamed per-record artifacts are emitted in completion order. A shard's rows
//! are a disjoint subset of the run's records (the two-level partition tiles
//! `0..total` exactly once — see [`crate::phase::sharded_scheduled`]), and
//! each shard builds its rows with the SAME shared row builders the batch writers
//! use. Format-specific merge rules below preserve the required run-wide ordering.
//!
//! - `records.jsonl`: in-process shards are k-way merged by each row's transport
//!   terminal into run-wide completion order (the reference writer's arrival
//!   order); worker-group directories are byte-appended. `raw.jsonl`: byte-append
//!   each shard file in shard-id order (one compact JSON object + `\n` per row), and
//!   on the in-process path delete each raw shard as soon as its bytes are appended.
//!   Successful early deletes avoid holding two full copies of the raw corpus on
//!   disk; a failed delete warns and can retain both copies for final cleanup. The
//!   JSONL lane creates its file eagerly, so an empty shard contributes an empty file; the
//!   final file is always created (matching the batch writer's unconditional
//!   `File::create`).
//! - records CSV: lazy (no file when zero displayable rows across ALL shards). Write
//!   the header once (from the first shard file's first physical line), then append
//!   every shard file's DATA bytes (everything after its first `\n`). Skipping the
//!   header by the first newline is byte-safe even though a quoted error-message worker group
//!   may itself contain an embedded newline.
//! - `profile_export.parquet`: row-group concatenation via
//!   [`aiperf_results::records::per_record_parquet::concat_per_record_parquet`] (schema + KV
//!   metadata from the first shard file).
//! - `outputs.json`: stream both `data` and `warmup` rows into the records-owned
//!   bounded spool, then atomically publish stable
//!   `(phase, session_num, turn_index, arrival_ordinal)` ordering. Shard order only
//!   breaks otherwise equal keys; unique-coordinate output is byte-identical to
//!   the batch writer over the union.
//!
//! `inputs.json` is generated once at the coordinator from the resident dataset, so shards
//! never capture it.

use std::borrow::Cow;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use aiperf_core::protocol::protocol_dto::ArtifactSpec;

/// The per-shard temp directory under the run's artifact tree. Each shard streams its
/// artifact lane here; the coordinator concatenates and then removes these.
pub fn shard_dir(artifact_dir: &Path, shard_id: usize) -> PathBuf {
    artifact_dir.join(format!(".shard-{shard_id}"))
}

/// This shard's temp path for the artifact whose FINAL relative path is `relative`
/// (its file name is reused inside the per-shard directory).
pub fn shard_artifact_path(artifact_dir: &Path, shard_id: usize, relative: &Path) -> PathBuf {
    let name = relative
        .file_name()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(relative));
    shard_dir(artifact_dir, shard_id).join(name)
}

/// The `0..workers` shard temp paths for one artifact's FINAL relative path.
fn shard_paths_for(artifact_dir: &Path, relative: &Path, workers: usize) -> Vec<PathBuf> {
    (0..workers)
        .map(|id| shard_artifact_path(artifact_dir, id, relative))
        .collect()
}

/// Run-owned shard directories, reserved before any native lane opens.
///
/// Cleanup is explicit: dropping an execution future is not proof that its
/// processors or output writer joined. The outer run closes these only after
/// output supervision returns, including failed startup and failed seals.
#[derive(Default)]
pub struct ShardArtifactDirectories {
    root: Option<(PathBuf, std::fs::File)>,
    directories: Vec<(PathBuf, std::fs::File)>,
    #[cfg(test)]
    before_cleanup_capture: Option<fn(&Path)>,
    #[cfg(test)]
    before_raw_shard_identity_check: Option<fn(&Path)>,
    #[cfg(test)]
    after_raw_shard_identity_check: Option<fn(&Path)>,
}

impl ShardArtifactDirectories {
    pub fn reserve(&mut self, artifact_dir: &Path, workers: usize) -> Result<()> {
        anyhow::ensure!(self.root.is_none(), "shard directories already reserved");
        let root = pin_shard_directory(artifact_dir)?;
        self.root = Some((artifact_dir.to_path_buf(), root.try_clone()?));
        for id in 0..workers {
            // Exclusively created relative to the retained root descriptor: a
            // taken name — including a symlink — is refused rather than adopted,
            // and the create is relative to the pinned root instead of
            // re-resolving the parent by path the way `staged_dir` does.
            //
            // Deliberately NOT `staged_dir`'s no-replace rename. That install is
            // refused outright by filesystems that reject `RENAME_NOREPLACE`
            // (Lustre and NFS return `EINVAL`), which would fail the run for a
            // directory it merely needs as run-local scratch. Measured on two
            // real Lustre mounts on a production cluster:
            // `renameat2(..., RENAME_NOREPLACE)` returned `EINVAL` there while
            // `mkdirat` succeeded on the same directory.
            //
            // This IS weaker than the staged install, and the difference is
            // accepted rather than denied: the name is resolved twice in a root
            // other processes can reach, so a writer that renames the lane away
            // and moves another directory into `.shard-N` between the create and
            // the open is adopted, and cleanup then removes that substitute's
            // top-level files — the held descriptor IS the substitute, so the
            // identity check cannot see it. Accepted because the staged install
            // defends a custody boundary this is not: these are run-local
            // scratch lanes, lane writes already go by path
            // (`shard_artifact_path`), so the held descriptor only ever governed
            // cleanup; the damage is bounded to one level because deletion never
            // descends and never uses `AT_REMOVEDIR` on a child; and an actor
            // able to swap a directory into the root already holds the write
            // access to delete those files directly. The eval suite's fresh run
            // root keeps the staged install, where adopting another root's
            // evidence is the actual threat.
            let name = format!(".shard-{id}");
            let directory =
                aiperf_core::fsio::artifact_file::create_private_directory_at(&root, &name)
                    .with_context(|| format!("reserving per-shard artifact directory {id}"))?;
            self.directories
                .push((shard_dir(artifact_dir, id), directory));
        }
        Ok(())
    }

    /// Clone the retained shard-directory descriptors so finalisation can move
    /// to the blocking pool without borrowing the run's cleanup owner.
    pub fn try_clone(&self) -> Result<Self> {
        let root = self
            .root
            .as_ref()
            .map(|(path, file)| Ok::<_, anyhow::Error>((path.clone(), file.try_clone()?)))
            .transpose()
            .context("cloning shard artifact root directory handle")?;
        let directories = self
            .directories
            .iter()
            .map(|(path, file)| Ok::<_, anyhow::Error>((path.clone(), file.try_clone()?)))
            .collect::<Result<Vec<_>>>()
            .context("cloning per-shard artifact directory handles")?;
        Ok(Self {
            root,
            directories,
            #[cfg(test)]
            before_cleanup_capture: self.before_cleanup_capture,
            #[cfg(test)]
            before_raw_shard_identity_check: self.before_raw_shard_identity_check,
            #[cfg(test)]
            after_raw_shard_identity_check: self.after_raw_shard_identity_check,
        })
    }

    /// Release a copied raw shard through the descriptor retained at reservation.
    /// The identity check preserves an already-moved source for recovery; safety
    /// does not depend on it because deletion below uses the retained handle even
    /// if the pathname changes again after the check.
    fn release_raw_shard(&self, shard: &Path) -> Result<()> {
        let (directory_path, name) = shard_file_parts(shard)?;
        let (_, directory) = self
            .directories
            .iter()
            .find(|(path, _)| path == directory_path)
            .with_context(|| {
                format!(
                    "shard directory {} was not reserved",
                    directory_path.display()
                )
            })?;
        #[cfg(test)]
        if let Some(hook) = self.before_raw_shard_identity_check {
            hook(shard);
        }
        let current = pin_shard_directory(directory_path)?;
        anyhow::ensure!(
            same_shard_directory(directory, &current)?,
            "shard directory changed before raw shard release; retaining owned source"
        );
        #[cfg(test)]
        if let Some(hook) = self.after_raw_shard_identity_check {
            hook(shard);
        }
        release_shard_file(directory, name)
    }

    /// Source paths retained after an outputs publication failure. The caller
    /// surfaces each path because it must be removed before the same artifact
    /// directory can reserve these shard names again.
    pub fn recovery_paths(&self) -> Vec<PathBuf> {
        self.directories
            .iter()
            .map(|(path, _)| path.clone())
            .collect()
    }

    /// Called only after execution/processor joins and the run output-writer join.
    /// Unix retains empty cleanup staging even on success rather than deleting
    /// its mutable parent name; failed cleanup can retain captured entries too.
    /// A path-free notice discloses this residual, not a machine-readable receipt.
    pub fn cleanup(&mut self) -> Result<()> {
        let Some((root_path, root)) = self.root.take() else {
            return Ok(());
        };
        let mut errors = Vec::new();
        for (path, directory) in self.directories.drain(..) {
            let result = (|| -> Result<()> {
                // Refuse already-visible substitutions. These checks are only
                // diagnostics: deletion below binds to captured/held custody.
                anyhow::ensure!(
                    same_shard_directory(&root, &pin_shard_directory(&root_path)?)?,
                    "shard artifact root changed"
                );
                anyhow::ensure!(
                    same_shard_directory(&directory, &pin_shard_directory(&path)?)?,
                    "owned shard directory changed"
                );
                #[cfg(test)]
                if let Some(hook) = self.before_cleanup_capture.take() {
                    hook(&path);
                }
                cleanup_shard_directory(&root, &path, &directory)
            })();
            if let Err(error) = result {
                errors.push(format!("{error:#}"));
            }
        }
        anyhow::ensure!(
            errors.is_empty(),
            "removing per-shard artifact directories: {}",
            errors.join("; ")
        );
        Ok(())
    }
}

/// Move the mutable source name into private staging before deciding what to
/// delete. Drop removes only the empty owned child through held custody and
/// retains its Unix staging parent, so failed restoration never recursively
/// destroys a captured foreign tree or unlinks a substituted staging name.
#[cfg(unix)]
fn cleanup_shard_directory(root: &std::fs::File, path: &Path, owned: &std::fs::File) -> Result<()> {
    use std::os::fd::AsRawFd;
    use std::os::unix::ffi::OsStrExt;
    let name = std::ffi::CString::new(path.file_name().context("shard name missing")?.as_bytes())?;
    // Staging only, never `install()`: the staged entry is used as the rename
    // destination's parent, so this step reaches no `renameat2` and works on a
    // filesystem that rejects `RENAME_NOREPLACE`. Installing the staged entry
    // would reintroduce that refusal for no gain here.
    //
    // `restore_captured_shard` below is a different case: it does call
    // `renameat2(RENAME_NOREPLACE)`, so Lustre and NFS refuse it. That
    // is the foreign-entry path, reached only when the captured entry is not the
    // one we own; it fails closed — retaining the quarantine and reporting the
    // failure instead of restoring — and never succeeds on those filesystems.
    let quarantine = aiperf_core::fsio::staged_dir::StagedDirectory::stage_for(path)?;
    tracing::warn!(
        staging_cleanup = "deferred",
        "Unix shard cleanup staging may remain; successful cleanup retains empty staging and failures may retain captured entries. Inspect manually; no retained-path identity or integrity is guaranteed"
    );
    // SAFETY: retained directories, checked single component and a private,
    // initially empty destination. No path prefix is resolved by renameat.
    if unsafe {
        libc::renameat(
            root.as_raw_fd(),
            name.as_ptr(),
            quarantine.held().as_raw_fd(),
            c"captured".as_ptr(),
        )
    } < 0
    {
        return Err(std::io::Error::last_os_error().into());
    }
    let captured =
        aiperf_core::fsio::artifact_file::open_directory_at(quarantine.held(), "captured");
    let identity = captured
        .as_ref()
        .ok()
        .map(|captured| same_shard_directory(owned, captured))
        .transpose()?;
    if identity != Some(true) {
        // Never replace a new occupant while returning the foreign entry. If
        // restoration loses that race, retain the quarantine and report failure.
        restore_captured_shard(quarantine.held(), root, &name)?;
        anyhow::bail!("owned shard directory changed during cleanup capture");
    }
    let captured = captured?;
    // Shard lanes flatten every artifact to a direct child. Refuse unexpected
    // subdirectories; never recursively traverse a substituted directory.
    for name in aiperf_core::fsio::artifact_file::directory::names(&captured)? {
        let name = std::ffi::CString::new(name.as_bytes())?;
        // SAFETY: retained captured directory and an enumerated single component.
        // No AT_REMOVEDIR: a directory substitution fails instead of recursing.
        if unsafe { libc::unlinkat(captured.as_raw_fd(), name.as_ptr(), 0) } < 0 {
            return Err(std::io::Error::last_os_error().into());
        }
    }
    // SAFETY: only the private captured entry is removed, and only when empty.
    if unsafe {
        libc::unlinkat(
            quarantine.held().as_raw_fd(),
            c"captured".as_ptr(),
            libc::AT_REMOVEDIR,
        )
    } < 0
    {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(())
}

#[cfg(unix)]
fn restore_captured_shard(
    from: &std::fs::File,
    to: &std::fs::File,
    name: &std::ffi::CStr,
) -> Result<()> {
    use std::os::fd::AsRawFd;
    #[cfg(target_os = "linux")]
    // SAFETY: retained directories and checked single-component names; no replacement.
    let result = unsafe {
        libc::renameat2(
            from.as_raw_fd(),
            c"captured".as_ptr(),
            to.as_raw_fd(),
            name.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    };
    #[cfg(target_os = "macos")]
    // SAFETY: retained directories and checked single-component names; no replacement.
    let result = unsafe {
        libc::renameatx_np(
            from.as_raw_fd(),
            c"captured".as_ptr(),
            to.as_raw_fd(),
            name.as_ptr(),
            libc::RENAME_EXCL,
        )
    };
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    let result = {
        let _ = (from.as_raw_fd(), to.as_raw_fd(), name);
        -1
    };
    if result < 0 {
        return Err(std::io::Error::last_os_error()).context(
            "foreign shard retained in private cleanup quarantine; no-replace restoration failed",
        );
    }
    Ok(())
}

#[cfg(windows)]
fn cleanup_shard_directory(
    _root: &std::fs::File,
    path: &Path,
    owned: &std::fs::File,
) -> Result<()> {
    use aiperf_core::fsio::windows_nt as nt;
    // Enumeration supplies names only. Every open and deletion is relative to
    // the retained owned directory, never the possibly replaced pathname.
    for entry in std::fs::read_dir(path)? {
        let name = entry?.file_name();
        let (file, _) = nt::open_relative(
            owned,
            &name,
            nt::writable_file_access(),
            nt::FILE_OPEN,
            nt::FILE_NON_DIRECTORY_FILE,
            0,
        )?;
        nt::ensure_kind(&file, false)?;
        nt::delete(&file)?;
    }
    nt::delete(owned)?;
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn cleanup_shard_directory(
    _root: &std::fs::File,
    _path: &Path,
    _owned: &std::fs::File,
) -> Result<()> {
    anyhow::bail!("shard directory cleanup is unsupported on this platform")
}

#[cfg(unix)]
fn pin_shard_directory(path: &Path) -> Result<std::fs::File> {
    aiperf_core::fsio::artifact_file::open_directory_no_follow(path)
}

#[cfg(windows)]
fn pin_shard_directory(path: &Path) -> Result<std::fs::File> {
    Ok(aiperf_core::fsio::windows_nt::open_directory_path(path)?)
}

#[cfg(not(any(unix, windows)))]
fn pin_shard_directory(_path: &Path) -> Result<std::fs::File> {
    anyhow::bail!("shard directory custody is unsupported on this platform")
}

#[cfg(unix)]
fn same_shard_directory(left: &std::fs::File, right: &std::fs::File) -> Result<bool> {
    use std::os::unix::fs::MetadataExt;
    let left = left.metadata()?;
    let right = right.metadata()?;
    Ok(left.dev() == right.dev() && left.ino() == right.ino())
}

#[cfg(windows)]
fn same_shard_directory(left: &std::fs::File, right: &std::fs::File) -> Result<bool> {
    Ok(aiperf_core::fsio::windows_nt::file_identity(left)?
        == aiperf_core::fsio::windows_nt::file_identity(right)?)
}

#[cfg(not(any(unix, windows)))]
fn same_shard_directory(_left: &std::fs::File, _right: &std::fs::File) -> Result<bool> {
    anyhow::bail!("shard directory identity is unsupported on this platform")
}

/// Fuse every per-shard artifact file into the single final artifact. Cleanup
/// belongs to the outer run, after all processors and the output writer join.
/// Raw shards are released after their bytes are appended through the reserved
/// directory handles; failed early release only warns and leaves final cleanup
/// as a best-effort obligation rather than a guarantee.
/// `inputs.json` is handled separately (up-front at the coordinator).
pub fn concatenate_shard_artifacts(
    artifact_dir: &Path,
    artifacts: &ArtifactSpec,
    workers: usize,
    directories: &ShardArtifactDirectories,
) -> Result<()> {
    // Publish outputs first: a later, unrelated artifact failure must not discard
    // unmerged outputs sources or misclassify an already-committed publication.
    if let Some(relative) = &artifacts.outputs_path {
        concat_outputs_json(
            &shard_paths_for(artifact_dir, relative, workers),
            &artifact_dir.join(relative),
        )?;
    }
    // Each shard's records lane is in that shard's completion order; merge them
    // into one run-wide completion order (the reference writer's arrival order)
    // before the remaining artifacts are concatenated.
    if let Some(relative) = &artifacts.records_path {
        merge_jsonl_by_completion(
            &shard_paths_for(artifact_dir, relative, workers),
            &artifact_dir.join(relative),
        )?;
    }
    // Raw shards are the bulk of an `--export-level raw` run. Release each one
    // as soon as it is appended, so peak disk use is one raw corpus plus one
    // shard rather than two full copies. Outputs publish before any raw release,
    // so an outputs publication failure retains its recovery sources.
    if let Some(relative) = &artifacts.raw_path {
        concat_jsonl_releasing_sources(
            &shard_paths_for(artifact_dir, relative, workers),
            &artifact_dir.join(relative),
            directories,
        )?;
    }
    let remaining = ArtifactSpec {
        records_path: None,
        outputs_path: None,
        raw_path: None,
        ..artifacts.clone()
    };
    concatenate_artifacts(
        &remaining,
        artifact_dir,
        MissingJsonlSource::Fail,
        |relative| shard_paths_for(artifact_dir, relative, workers),
    )?;
    Ok(())
}

/// Fuse each worker group's per-record artifact files into the single final artifact in the
/// run's artifact directory.
///
/// Unlike the sharded path, a worker group's `artifact_dir` IS its `temp_root/worker-group-{id}` dir,
/// Under exact-fold or the retain batch tail, each worker group writes its merged
/// per-record artifacts at `worker_group_dir.join(relative)` — the FULL relative path, not the
/// flattened per-shard file name. The controller has every worker group dir locally (same
/// host), so per-worker-group directories are merged as shards: byte-append records/raw
/// JSONL, header-once + data-append CSV, row-group concat parquet, and the same
/// bounded, stable, atomically published outputs.json merge as the in-process path.
///
/// Cleanup of the worker group dirs is owned by the controller's `ScratchTreeGuard` (it removes
/// the whole `temp_root`), so this fn — unlike `concatenate_shard_artifacts` — never
/// deletes its sources. `inputs.json` is NOT merged here: it is a session document rather
/// than per-record rows, so the controller merges it separately (union of the per-worker-group
/// slices, re-interleaved round-robin) via [`merge_worker_group_inputs_json`].
pub fn concatenate_worker_group_artifacts(
    worker_group_dirs: &[PathBuf],
    artifact_dir: &Path,
    artifacts: &ArtifactSpec,
) -> Result<()> {
    if let Some(relative) = &artifacts.outputs_path {
        let sources = worker_group_dirs
            .iter()
            .map(|dir| dir.join(relative))
            .collect::<Vec<_>>();
        concat_outputs_json(&sources, &artifact_dir.join(relative))?;
    }
    let remaining = ArtifactSpec {
        outputs_path: None,
        ..artifacts.clone()
    };
    // Every requested JSONL lane is opened eagerly, so a surviving worker group that
    // reached the merge without its records/raw JSONL did not deliver its rows: fail
    // rather than publish a merged file missing that group's request set.
    concatenate_artifacts(
        &remaining,
        artifact_dir,
        MissingJsonlSource::Fail,
        |relative| {
            worker_group_dirs
                .iter()
                .map(|dir| dir.join(relative))
                .collect()
        },
    )
}

/// Concatenate one worker-owned sidecar JSONL artifact in worker-group order.
///
/// Sidecars are not written by every worker group (media fetch records come from
/// the primary group only), so an absent source is skipped. The per-record request
/// set goes through [`concatenate_worker_group_artifacts`], which fails closed.
pub fn concatenate_worker_group_jsonl(
    worker_group_dirs: &[PathBuf],
    artifact_dir: &Path,
    relative: &Path,
) -> Result<()> {
    let sources = worker_group_dirs
        .iter()
        .map(|dir| dir.join(relative))
        .collect::<Vec<_>>();
    append_jsonl_shards(
        &sources,
        &artifact_dir.join(relative),
        MissingJsonlSource::Skip,
        |_| {},
    )
}

/// How a JSONL concatenation treats a source file that does not exist.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MissingJsonlSource {
    /// The source legitimately may not have written the file; contribute nothing.
    Skip,
    /// Every source writes the file eagerly, so an absent one is an incomplete
    /// source set: fail before creating the merged file.
    Fail,
}

/// Fuse each per-record artifact from N source dirs into the single final
/// artifact, choosing the merge rule per format (byte-append records/raw JSONL,
/// header-once + data-append CSV, row-group concat parquet, data-array merge
/// outputs.json). `sources_for` maps one artifact's relative path to the N
/// source files; the sharded and distributed paths differ only in that map (and in
/// who owns temp-dir cleanup), so the dispatch table lives here once.
fn concatenate_artifacts(
    artifacts: &ArtifactSpec,
    artifact_dir: &Path,
    missing_jsonl: MissingJsonlSource,
    sources_for: impl Fn(&Path) -> Vec<PathBuf>,
) -> Result<()> {
    if let Some(relative) = &artifacts.records_path {
        concat_jsonl(
            &sources_for(relative),
            &artifact_dir.join(relative),
            missing_jsonl,
        )?;
    }
    if let Some(relative) = &artifacts.raw_path {
        concat_jsonl(
            &sources_for(relative),
            &artifact_dir.join(relative),
            missing_jsonl,
        )?;
    }
    if let Some(relative) = &artifacts.records_csv_path {
        concat_csv(&sources_for(relative), &artifact_dir.join(relative))?;
    }
    if let Some(relative) = &artifacts.records_parquet_path {
        aiperf_results::records::per_record_parquet::concat_per_record_parquet(
            &sources_for(relative),
            &artifact_dir.join(relative),
        )?;
    }
    Ok(())
}

/// One worker group's `inputs.json` rows, borrowed from that file's own bytes.
///
/// `payloads` are borrowed [`serde_json::value::RawValue`]s: each payload is
/// validated as exactly one JSON value without building a `Value` tree, and is
/// re-indented from its own bytes at write time, so key order, number spelling,
/// and string escaping survive verbatim instead of being normalized through a
/// parse-and-reserialize round trip.
#[derive(serde::Deserialize)]
struct MergedInputsDocument<'a> {
    #[serde(borrow)]
    data: Vec<MergedInputsRow<'a>>,
}

/// One session row, borrowing its `session_id` and payload bytes from the
/// worker-group file it was read from.
#[derive(serde::Deserialize)]
struct MergedInputsRow<'a> {
    #[serde(borrow)]
    session_id: Cow<'a, str>,
    #[serde(borrow)]
    payloads: Vec<&'a serde_json::value::RawValue>,
}

/// Merge every worker group's `inputs.json` into one full-dataset document.
///
/// A worker group's `inputs.json` covers its round-robin slice of ALL loaded resident
/// positions, including DAG descendants that are not independently sampleable:
/// `position % worker_group_count == worker_group_id`. Worker group `k` lists
/// sessions `k, k+C, k+2C, …` in resident insertion order. The slices are
/// disjoint and tile the dataset exactly once, so their union is the single-process
/// document — which is why this merges rather than copying one worker group's file (copying worker group
/// 0's would emit `ceil(n/C)` of `n` sessions with a stride-`C` id gap).
///
/// The slices are re-INTERLEAVED round-robin (worker group 0 row 0, worker group 1 row 0, …, worker group 0 row 1,
/// …) rather than sorted by `session_id`: interleaving is the exact inverse of the
/// `position % worker_group_count == worker_group_id` partition, so it reproduces the single-process
/// document's dataset order for ANY id scheme. Sorting only works when ids are ordinal
/// (`session_000012`); real datasets carry random UUID session ids, for which the sort
/// order is arbitrary and need not match the single-worker-group document (GenAI-Perf-compatible
/// inputs are always enabled by the direct config). `worker_group_dirs` is indexed by worker group id at the call site, which is
/// what makes the interleave well-defined. Payloads are re-emitted in the single-process
/// writer's layout (orjson `OPT_INDENT_2`-equivalent indentation, no trailing newline), so
/// the merged file never differs from a single-worker-group run on formatting. The
/// document is streamed row by row through
/// [`aiperf_results::records::InputsDocumentWriter`], and each payload is validated once into a
/// borrowed [`serde_json::value::RawValue`] and re-indented from its own bytes, so the
/// merge never holds a parsed `Value` copy of the corpus and key order, number spelling,
/// and string escaping survive verbatim. A no-op when no worker group
/// wrote the file (e.g. inputs export disabled); a partial set removes any stale final artifact,
/// emits a structured warning, and skips publishing `inputs.json` rather than exposing an incomplete
/// artifact. Sources are owned by the controller's `ScratchTreeGuard`, so — like
/// [`concatenate_worker_group_artifacts`] — this never deletes them.
pub fn merge_worker_group_inputs_json(
    worker_group_dirs: &[PathBuf],
    artifact_dir: &Path,
    artifacts: &ArtifactSpec,
) -> Result<()> {
    let Some(relative) = &artifacts.inputs_path else {
        return Ok(());
    };
    // Read every worker group's file up front: the parsed rows borrow from these
    // buffers, so the arena must be complete and stable before any document is parsed.
    let paths: Vec<PathBuf> = worker_group_dirs
        .iter()
        .map(|dir| dir.join(relative))
        .collect();
    let mut sources: Vec<Option<Vec<u8>>> = Vec::with_capacity(paths.len());
    let mut missing_worker_groups = Vec::new();
    for (worker_group_id, source) in paths.iter().enumerate() {
        if !source.exists() {
            missing_worker_groups.push(worker_group_id);
            sources.push(None);
            continue;
        }
        let bytes = std::fs::read(source)
            .with_context(|| format!("reading worker group inputs.json {}", source.display()))?;
        sources.push(Some(bytes));
    }
    if missing_worker_groups.len() == worker_group_dirs.len() {
        // No worker group produced an inputs.json (e.g. inputs export disabled). Remove any
        // prior-run projection in a reused artifact directory, but otherwise remain silent:
        // this is an intentional all-absent no-op rather than a partial infrastructure loss.
        let final_path = artifact_dir.join(relative);
        if let Err(error) = std::fs::remove_file(&final_path)
            && error.kind() != std::io::ErrorKind::NotFound
        {
            return Err(error).with_context(|| {
                format!(
                    "removing stale all-absent distributed inputs.json {}",
                    final_path.display()
                )
            });
        }
        return Ok(());
    }
    if !missing_worker_groups.is_empty() {
        let final_path = artifact_dir.join(relative);
        if let Err(error) = std::fs::remove_file(&final_path)
            && error.kind() != std::io::ErrorKind::NotFound
        {
            return Err(error).with_context(|| {
                format!(
                    "removing stale partial distributed inputs.json {}",
                    final_path.display()
                )
            });
        }
        tracing::warn!(
            artifact = %relative.display(),
            expected_worker_groups = worker_group_dirs.len(),
            present_worker_groups = worker_group_dirs.len() - missing_worker_groups.len(),
            missing_worker_groups = ?missing_worker_groups,
            "skipping distributed inputs.json because some worker groups did not emit it"
        );
        return Ok(());
    }
    // Keep each worker group's rows in their own list, indexed by worker group id, so the
    // interleave below can walk them in lockstep. The rows borrow from `sources`, which is
    // never mutated after this point.
    let mut per_worker_group: Vec<Vec<MergedInputsRow<'_>>> = Vec::with_capacity(sources.len());
    for (worker_group_id, source) in sources.iter().enumerate() {
        let Some(bytes) = source else {
            per_worker_group.push(Vec::new());
            continue;
        };
        let path = &paths[worker_group_id];
        let doc: MergedInputsDocument<'_> = serde_json::from_slice(bytes)
            .with_context(|| format!("parsing worker group inputs.json {}", path.display()))?;
        per_worker_group.push(doc.data);
    }
    // Undo the round-robin partition: dataset position `p` went to worker group `p % worker_group_count` as
    // that worker group's row `p / worker_group_count`, so reading row `r` from every worker group in worker-group-id order
    // walks positions `r*count .. r*count+count-1` — the original dataset order.
    let longest = per_worker_group.iter().map(Vec::len).max().unwrap_or(0);
    let final_path = artifact_dir.join(relative);
    // Publish through the same staged → file-synced → renamed → parent-synced
    // sequence the single-process writer uses, so a crash or write failure
    // during the merge cannot destroy a previous complete `inputs.json` or
    // leave a partial document at the public path.
    aiperf_results::records::publish_inputs_json(&final_path, |writer| {
        // Stream the interleaved document through the layout owner, so the merged file is
        // byte-identical to a single-worker-group run without holding a parsed copy of the
        // corpus: each payload is re-indented from its own bytes as it is written.
        let mut writer = aiperf_results::records::InputsDocumentWriter::new(writer)
            .with_context(|| format!("creating merged inputs.json {}", final_path.display()))?;
        for row in 0..longest {
            for worker_group in &per_worker_group {
                if let Some(session) = worker_group.get(row) {
                    writer
                        .write_row(
                            &session.session_id,
                            session
                                .payloads
                                .iter()
                                .map(|payload| payload.get().as_bytes()),
                        )
                        .with_context(|| {
                            format!("serializing merged inputs.json {}", final_path.display())
                        })?;
                }
            }
        }
        writer
            .finish()
            .with_context(|| format!("flushing merged inputs.json {}", final_path.display()))
    })
    .or_else(|error| {
        // A directory-sync failure after the rename leaves the complete merged
        // document at `final_path`; degrade to a labelled warning rather than
        // failing the controller over unconfirmed namespace durability.
        aiperf_results::records::tolerate_unconfirmed_inputs_publication(
            error,
            "distributed worker-group inputs.json merge",
        )
    })
}

/// Byte-append each existing shard JSONL file into `final_path` in shard order. The
/// final file is always created (matching the eager batch writer), so an all-empty
/// run leaves an empty file rather than none.
const JSONL_COPY_BUFFER_BYTES: usize = 64 * 1024;

fn copy_jsonl_reader<R: Read, W: Write>(mut reader: R, writer: &mut W) -> io::Result<u64> {
    let mut buffer = [0_u8; JSONL_COPY_BUFFER_BYTES];
    let mut copied = 0_u64;
    loop {
        let read = reader.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        writer.write_all(&buffer[..read])?;
        copied += read as u64;
    }
    Ok(copied)
}

fn concat_jsonl(
    shard_paths: &[PathBuf],
    final_path: &Path,
    missing: MissingJsonlSource,
) -> Result<()> {
    // A failed merge must not leave a previous run's artifact in place, where a
    // reader would mistake it for this run's output.
    let result = append_jsonl_shards(shard_paths, final_path, missing, |_| {});
    if result.is_err() {
        let _ = std::fs::remove_file(final_path);
    }
    result
}

/// [`concat_jsonl`], deleting each shard right after its bytes are appended.
///
/// The output bytes are identical to [`concat_jsonl`]. A shard that cannot be
/// released stays for the run's directory cleanup, so a failed release is a
/// warning rather than a failed artifact.
fn concat_jsonl_releasing_sources(
    shard_paths: &[PathBuf],
    final_path: &Path,
    directories: &ShardArtifactDirectories,
) -> Result<()> {
    concat_jsonl_releasing_sources_with(shard_paths, final_path, |shard| {
        directories.release_raw_shard(shard)
    })
}

fn concat_jsonl_releasing_sources_with(
    shard_paths: &[PathBuf],
    final_path: &Path,
    mut release: impl FnMut(&Path) -> Result<()>,
) -> Result<()> {
    let result = append_jsonl_shards(shard_paths, final_path, MissingJsonlSource::Skip, |shard| {
        if let Err(error) = release(shard) {
            tracing::warn!(
                shard = %shard.display(),
                error = %format!("{error:#}"),
                "appended raw shard could not be released early; final cleanup is best effort and may fail or retain entries"
            );
        }
    });
    // A failed merge must not leave a previous run's raw artifact at the final
    // path, where a reader would mistake it for this run's output.
    if result.is_err() {
        let _ = std::fs::remove_file(final_path);
    }
    result
}

fn append_jsonl_shards(
    shard_paths: &[PathBuf],
    final_path: &Path,
    missing: MissingJsonlSource,
    mut appended: impl FnMut(&Path),
) -> Result<()> {
    let parent = final_path.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)
        .with_context(|| format!("creating merged JSONL directory {}", parent.display()))?;
    // Publish a new inode rather than truncating a live checkpoint's hard-linked
    // inode. Normal alias retirement follows successful readiness; a retirement
    // failure still cannot expose a partially truncated file through the alias.
    let mut out = tempfile::NamedTempFile::new_in(parent).with_context(|| {
        format!(
            "creating merged JSONL temporary file in {}",
            parent.display()
        )
    })?;
    for shard in shard_paths {
        if missing == MissingJsonlSource::Skip && !shard.exists() {
            continue;
        }
        let source = std::fs::File::open(shard)
            .with_context(|| format!("opening shard JSONL {}", shard.display()))?;
        copy_jsonl_reader(source, out.as_file_mut())
            .with_context(|| format!("appending shard JSONL {}", shard.display()))?;
        // The source handle is closed by now, which Windows requires before
        // the file can be deleted.
        appended(shard);
    }
    out.as_file_mut()
        .flush()
        .with_context(|| format!("flushing merged JSONL {}", final_path.display()))?;
    out.persist(final_path)
        .map_err(|error| error.error)
        .with_context(|| format!("publishing merged JSONL {}", final_path.display()))?;
    Ok(())
}

/// Delete one shard file relative to its reserved directory handle. A replaced
/// directory pathname cannot redirect the removal; on Unix a symlink entry is
/// removed itself rather than its target.
#[cfg(unix)]
fn release_shard_file(directory: &std::fs::File, name: &str) -> Result<()> {
    aiperf_core::fsio::artifact_file::remove_file_at(directory, name)
}

#[cfg(windows)]
fn release_shard_file(directory: &std::fs::File, name: &str) -> Result<()> {
    use aiperf_core::fsio::windows_nt as nt;
    let (file, _) = nt::open_relative(
        directory,
        std::ffi::OsStr::new(name),
        nt::writable_file_access(),
        nt::FILE_OPEN,
        nt::FILE_NON_DIRECTORY_FILE,
        0,
    )?;
    nt::ensure_kind(&file, false)?;
    nt::delete(&file)?;
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn release_shard_file(_directory: &std::fs::File, _name: &str) -> Result<()> {
    anyhow::bail!("early shard release is unsupported on this platform")
}

fn shard_file_parts(shard: &Path) -> Result<(&Path, &str)> {
    let directory = shard.parent().context("shard file has no directory")?;
    let name = shard
        .file_name()
        .and_then(|name| name.to_str())
        .context("shard file name is not a single UTF-8 component")?;
    Ok((directory, name))
}

/// Canonical completion order shared with the batch records writer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct CompletionKey {
    end_ns: i64,
    global_dispatch_index: Option<usize>,
    uuid: uuid::Uuid,
}

/// One shard `records.jsonl` being merged: yields `(completion key, row bytes)`
/// in canonical order and validates every row it reads.
struct ShardRows {
    path: PathBuf,
    reader: io::BufReader<std::fs::File>,
    /// 1-based number of the last row read, for error context.
    row: u64,
}

impl ShardRows {
    /// Sort one complete shard before joining the k-way merge. Only this shard's
    /// rows are retained in memory; the sorted bytes are spooled to an anonymous
    /// file so previously processed shards consume no row memory.
    fn open(path: &Path, spool_dir: &Path) -> Result<Self> {
        let file = std::fs::File::open(path)
            .with_context(|| format!("opening shard JSONL {}", path.display()))?;
        let mut shard = Self {
            path: path.to_path_buf(),
            reader: io::BufReader::new(file),
            row: 0,
        };
        let mut rows = Vec::new();
        while let Some(row) = shard.next_row()? {
            rows.push(row);
        }
        rows.sort_by_key(|(key, _)| *key);
        let mut sorted = tempfile::tempfile_in(spool_dir)
            .with_context(|| format!("creating sorted shard JSONL spool for {}", path.display()))?;
        for (_, line) in rows {
            sorted
                .write_all(&line)
                .with_context(|| format!("spooling sorted shard JSONL {}", path.display()))?;
        }
        sorted
            .seek(SeekFrom::Start(0))
            .with_context(|| format!("rewinding sorted shard JSONL {}", path.display()))?;
        shard.reader = io::BufReader::new(sorted);
        shard.row = 0;
        Ok(shard)
    }

    /// Read one row's canonical completion key while preserving its JSONL bytes.
    /// Every records-lane row carries all three fields, so a missing or invalid
    /// key is corrupt output that must not be published.
    fn next_row(&mut self) -> Result<Option<(CompletionKey, Vec<u8>)>> {
        use std::io::BufRead;

        #[derive(serde::Deserialize)]
        struct Row {
            metadata: RowMetadata,
        }
        #[derive(serde::Deserialize)]
        struct RowMetadata {
            request_end_monotonic_ns: i64,
            global_dispatch_index: Option<usize>,
            x_request_id: uuid::Uuid,
        }

        let mut line = Vec::new();
        let read = self
            .reader
            .read_until(b'\n', &mut line)
            .with_context(|| format!("reading shard JSONL {}", self.path.display()))?;
        if read == 0 {
            return Ok(None);
        }
        self.row += 1;
        let metadata = serde_json::from_slice::<Row>(line.trim_ascii_end())
            .with_context(|| {
                format!(
                    "shard JSONL {} row {} does not contain a valid completion key \
                     (integer metadata.request_end_monotonic_ns, optional integer \
                     metadata.global_dispatch_index, UUID metadata.x_request_id)",
                    self.path.display(),
                    self.row
                )
            })?
            .metadata;
        let key = CompletionKey {
            end_ns: metadata.request_end_monotonic_ns,
            global_dispatch_index: metadata.global_dispatch_index,
            uuid: metadata.x_request_id,
        };
        if !line.ends_with(b"\n") {
            line.push(b'\n');
        }
        Ok(Some((key, line)))
    }
}

/// K-way merge per-shard `records.jsonl` files by the canonical completion key
/// `(end_ns, global_dispatch_index, uuid)`. Each shard is sorted before it joins
/// the heap, so transport/writer scheduling jitter cannot strand an earlier row
/// behind a later row from the same shard. Rows are copied verbatim; shard order
/// breaks only identical keys (request UUIDs are unique in a valid run).
/// Malformed rows fail the merge and the partial merged file is removed.
fn merge_jsonl_by_completion(shard_paths: &[PathBuf], final_path: &Path) -> Result<()> {
    let result = write_completion_merge(shard_paths, final_path);
    if result.is_err() {
        let _ = std::fs::remove_file(final_path);
    }
    result
}

fn write_completion_merge(shard_paths: &[PathBuf], final_path: &Path) -> Result<()> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    if let Some(absent) = shard_paths.iter().find(|path| !path.exists()) {
        anyhow::bail!(
            "source JSONL {} is missing; refusing to publish {} without that source's rows",
            absent.display(),
            final_path.display()
        );
    }
    if let Some(parent) = final_path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating merged JSONL directory {}", parent.display()))?;
    }
    let spool_dir = final_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut out = io::BufWriter::new(
        std::fs::File::create(final_path)
            .with_context(|| format!("creating merged JSONL {}", final_path.display()))?,
    );
    let mut shards = Vec::new();
    let mut pending = Vec::new();
    let mut heap = BinaryHeap::new();
    for path in shard_paths {
        let mut shard = ShardRows::open(path, spool_dir)?;
        let index = shards.len();
        let first = shard.next_row()?;
        if let Some((key, _)) = &first {
            heap.push(Reverse((*key, index)));
        }
        pending.push(first.map(|(_, line)| line));
        shards.push(shard);
    }
    while let Some(Reverse((_, index))) = heap.pop() {
        if let Some(line) = pending[index].take() {
            out.write_all(&line)
                .with_context(|| format!("writing merged JSONL {}", final_path.display()))?;
        }
        if let Some((key, line)) = shards[index].next_row()? {
            heap.push(Reverse((key, index)));
            pending[index] = Some(line);
        }
    }
    out.flush()
        .with_context(|| format!("flushing merged JSONL {}", final_path.display()))
}

/// Merge shard records-CSV files: header once, then every shard's data bytes. No
/// final file is written when no shard produced one (the zero-displayable-row
/// contract). The header is skipped per shard by the first newline, which is
/// byte-safe even when a quoted worker group holds an embedded newline.
///
/// Each source is streamed through [`copy_jsonl_reader`]'s fixed buffer, like the
/// JSONL merge beside it, so a shard file is never slurped whole: the merged bytes
/// are identical, but peak memory stays O(buffer) instead of O(largest shard).
fn concat_csv(shard_paths: &[PathBuf], final_path: &Path) -> Result<()> {
    let result = write_csv_concat(shard_paths, final_path);
    if result.is_err() {
        let _ = std::fs::remove_file(final_path);
    }
    result
}

fn write_csv_concat(shard_paths: &[PathBuf], final_path: &Path) -> Result<()> {
    use std::io::BufRead;

    let existing: Vec<&PathBuf> = shard_paths.iter().filter(|path| path.exists()).collect();
    if existing.is_empty() {
        return Ok(());
    }
    if let Some(parent) = final_path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating merged CSV directory {}", parent.display()))?;
    }
    let mut out = std::fs::File::create(final_path)
        .with_context(|| format!("creating merged CSV {}", final_path.display()))?;
    let mut expected_header: Option<Vec<u8>> = None;
    let mut header = Vec::new();
    for shard in existing {
        let mut source = io::BufReader::new(
            std::fs::File::open(shard)
                .with_context(|| format!("opening shard CSV {}", shard.display()))?,
        );
        // The header is the first physical line, terminator included. Every shard
        // writer terminates that line, so EOF here means a truncated source.
        header.clear();
        source
            .read_until(b'\n', &mut header)
            .with_context(|| format!("reading shard CSV {}", shard.display()))?;
        anyhow::ensure!(
            header.ends_with(b"\n"),
            "shard CSV {} is missing its header newline; refusing to publish {}",
            shard.display(),
            final_path.display()
        );
        if let Some(expected) = &expected_header {
            anyhow::ensure!(
                &header == expected,
                "shard CSV {} has an incompatible header; refusing to append its columns to {}",
                shard.display(),
                final_path.display()
            );
        } else {
            out.write_all(&header)
                .with_context(|| format!("writing merged CSV header {}", final_path.display()))?;
            expected_header = Some(header.clone());
        }
        // Data portion: everything after the header line (already `\n`-terminated per
        // row by the shard writer).
        copy_jsonl_reader(&mut source, &mut out)
            .with_context(|| format!("appending shard CSV data {}", shard.display()))?;
    }
    out.flush()
        .with_context(|| format!("flushing merged CSV {}", final_path.display()))
}

/// Identifies an outputs shard merge or publication failure whose source files
/// must remain available for recovery. Other execution and terminal outcomes do
/// not retain scratch solely for this exporter.
#[derive(Debug)]
pub struct OutputsJsonMergeError;

impl std::fmt::Display for OutputsJsonMergeError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("merging or publishing shard outputs.json")
    }
}

impl std::error::Error for OutputsJsonMergeError {}

/// Merge shard `outputs.json` documents through the records-owned bounded spool.
/// Rows arrive in shard/document order and publish in stable
/// `(phase, session_num, turn_index, arrival_ordinal)` order.
fn concat_outputs_json(shard_paths: &[PathBuf], final_path: &Path) -> Result<()> {
    aiperf_results::records::merge_outputs_json(shard_paths, final_path)
        .map_err(|error| error.context(OutputsJsonMergeError))
}

/// Fixed wall-clock mapping (run origin at UTC 1.7e18) shared by this crate's
/// outputs tests so batch, lane, and shard documents stay byte-comparable.
///
/// A `test-support` hook, gated with the rest of this crate's fixture surface;
/// it is `pub` rather than `pub(crate)` because the feature exists precisely so
/// a downstream crate's tests can reach it.
#[cfg(any(test, feature = "test-util"))]
#[expect(
    clippy::expect_used,
    reason = "test-util fixture: a failure here aborts the calling test"
)]
pub fn test_outputs_wall_clock() -> aiperf_results::records::OutputsWallClock {
    aiperf_results::records::OutputsWallClock::Anchored(
        aiperf_core::clock::UtcMonotonicAnchor::new(1_700_000_000_000_000_000, 0, 0)
            .expect("fixed test anchor is post-epoch"),
    )
}

#[cfg(test)]
mod tests;
