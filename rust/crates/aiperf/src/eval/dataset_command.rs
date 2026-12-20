// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf eval dataset lock|acquire|inspect`: pinned Harbor dataset locks
//! and their sources. None of these commands provisions a sandbox or runs a
//! task; locked members run through `aiperf eval run` (`dataset.kind:
//! harbor`).
//!
//! - `lock` resolves `NAME[@VERSION]` from an exact commit of a local Git
//!   registry repository and publishes a new lock without replacing any file:
//!   the `harbor-dataset-lock-v1` executable lock (every member acquired and
//!   normalized, its source and package digests recorded) or, with
//!   `--metadata-only`, the `harbor-dataset-metadata-lock-v1` release
//!   metadata alone.
//! - `acquire` re-acquires every locked source at its exact commit. For an
//!   executable lock it normalizes each member and refuses any changed source
//!   or package digest. With `--output DIR` it instead stages the private,
//!   source-only trees and their `harbor-dataset-source-receipt-v1` receipt
//!   without parsing any task file (for an executable lock, each staged
//!   tree's source digest must equal the locked one).
//! - `inspect` validates a lock offline, without Git, and optionally a staged
//!   source artifact against it, or previews an executable lock's selection.
//! - Hub V2 locks retain their acquired selection: `acquire` re-verifies only
//!   those immutable sources and dataset files; `--output` exports that lock,
//!   and `inspect --artifact` validates the complete export offline.

#[cfg(unix)]
use super::hub;
use aiperf_eval::source::import::acquire_dataset_lock;
#[cfg(unix)]
use aiperf_eval::source::import::reacquire_dataset_lock;

use std::path::{Path, PathBuf};

#[cfg(unix)]
use aiperf_eval::source::source_tree;
use aiperf_eval::source::{
    LockDocument, Repositories, acquire_repositories_with_options, cache, fully_mapped,
    is_git_commit_id_shape, read_lock_document, read_registry_blob, registry_git, validate_limits,
    write_new_lock,
};

use aiperf_eval::model::wire::import::{
    HarborDatasetLockV1, HarborDatasetMetadataLockV1, HarborDatasetSourceLimits,
};
use aiperf_eval::source::import::{
    HarborGitCredentials, HarborRegistryResolution, NativeSourceAcquirer,
};
use anyhow::Context as _;
use clap::{Args, Parser, Subcommand};
use serde_json::{Value, json};

use super::git_output_with_limit;

/// The executable lock's schema tag.
const EXECUTABLE_LOCK_KIND: &str = "harbor-dataset-lock-v1";
/// The metadata-only lock's schema tag.
const METADATA_LOCK_KIND: &str = "harbor-dataset-metadata-lock-v1";

#[derive(Debug, Parser)]
#[command(
    name = "dataset",
    about = "Discover, download, lock or inspect Harbor datasets (never runs a task)",
    disable_help_subcommand = true
)]
struct Flags {
    #[command(subcommand)]
    command: Action,
}

#[derive(Debug, Subcommand)]
enum Action {
    /// Discover visible Harbor Hub datasets without downloading task content.
    #[cfg(unix)]
    List,
    /// Resolve Hub metadata and immutable source identities without task execution.
    #[cfg(unix)]
    Info(hub::InfoArgs),
    /// Download selected Hub task sources and publish an immutable executable lock.
    #[cfg(unix)]
    Download(hub::DownloadArgs),
    /// Resolve a pinned registry release into a new dataset lock; an existing path is never replaced.
    Lock(LockArgs),
    /// Re-acquire every locked source and re-verify its identity, or stage private source-only trees.
    Acquire(AcquireArgs),
    /// Validate a dataset lock offline without Git, optionally with a staged source artifact.
    Inspect(InspectArgs),
}

#[derive(Debug, Args)]
struct LockArgs {
    /// NAME[@VERSION]; a bare name resolves as Harbor does (head, else the greatest PEP 440 version).
    #[arg(long = "harbor-dataset", value_name = "NAME[@VERSION]")]
    release: String,
    /// Local Git repository holding `registry.json` at the exact registry commit.
    #[arg(long)]
    registry_repository: PathBuf,
    /// The registry's original Git URL, recorded as operator-supplied provenance.
    #[arg(long)]
    registry_url: String,
    /// Exact full 40- or 64-hex registry commit ID, never a branch or tag.
    #[arg(long)]
    registry_revision: String,
    /// Publish only the release metadata (`harbor-dataset-metadata-lock-v1`); acquire no member.
    #[arg(long, conflicts_with_all = ["repository", "fetch", "cache_dir", "offline", "allow_full_tree", "max_source_bytes", "max_source_entries"])]
    metadata_only: bool,
    #[command(flatten)]
    sources: SourceArgs,
    /// The new lock file.
    #[arg(short = 'o', long)]
    output: PathBuf,
}

#[derive(Debug, Args)]
struct SourceArgs {
    /// Exact locked URL=local-Git-repository mapping; repeat for each distinct locked URL.
    #[arg(long, value_name = "URL=PATH")]
    repository: Vec<String>,
    /// Authorize unmapped URL cache reads (including --offline), and network Git fetching online.
    #[arg(long)]
    fetch: bool,
    /// Eval cache root; defaults to $AIPERF_CACHE_DIR/eval, then the user XDG cache.
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    /// Refuse missing or poisoned source-cache objects without contacting the network.
    #[arg(long)]
    offline: bool,
    /// Explicitly permit a labelled full-tree download if the Git server cannot filter blobs.
    #[arg(long)]
    allow_full_tree: bool,
    /// Optional positive aggregate retained-source byte budget over every member.
    #[arg(long)]
    max_source_bytes: Option<u64>,
    /// Optional positive aggregate retained-source entry budget over every member.
    #[arg(long)]
    max_source_entries: Option<usize>,
}

impl SourceArgs {
    fn cache_options(&self) -> anyhow::Result<cache::CacheOptions> {
        let root = match &self.cache_dir {
            Some(root) => root.clone(),
            None => cache::CacheOptions::from_env()?.root,
        };
        Ok(cache::CacheOptions {
            root,
            offline: self.offline,
            allow_full_tree: self.allow_full_tree,
        })
    }

    fn repositories(
        &self,
        metadata: &HarborDatasetMetadataLockV1,
        credentials: Option<&HarborGitCredentials>,
    ) -> anyhow::Result<Repositories> {
        if let Some(repositories) = fully_mapped(metadata, &self.repository)? {
            return Ok(repositories);
        }
        if !self.fetch {
            anyhow::bail!(
                "every locked URL requires --repository or explicit --fetch (also for --offline cache reads)"
            );
        }
        acquire_repositories_with_options(
            metadata,
            &self.repository,
            self.fetch,
            &self.cache_options()?,
            credentials,
        )
    }

    /// Honor explicit operator budgets without imposing a corpus size policy.
    fn limits(&self) -> anyhow::Result<HarborDatasetSourceLimits> {
        let bytes = self.max_source_bytes.unwrap_or(u64::MAX);
        let entries = self.max_source_entries.unwrap_or(usize::MAX);
        validate_limits(bytes, entries)?;
        Ok(HarborDatasetSourceLimits { bytes, entries })
    }
}

#[derive(Debug, Args)]
struct AcquireArgs {
    /// The existing lock (executable or metadata-only).
    #[arg(long)]
    lock: PathBuf,
    #[command(flatten)]
    sources: SourceArgs,
    /// Stage the private source-only trees and their receipt into this new directory.
    #[arg(long)]
    output: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct InspectArgs {
    /// The existing lock (executable or metadata-only).
    #[arg(long)]
    lock: PathBuf,
    /// A staged source artifact (`acquire --output`) to revalidate against the lock.
    #[arg(long, conflicts_with_all = ["task", "sample"])]
    artifact: Option<PathBuf>,
    /// Preview an executable lock's selection: an exact member name; repeat for more.
    #[arg(long)]
    task: Vec<String>,
    /// Preview a lock-seeded sample of this size, after any --task filter.
    #[arg(long)]
    sample: Option<usize>,
}

/// Acquisition progress for the plain CLI path: a throttled log line every
/// 25 settled package members plus the completion line, so the network phase
/// of `dataset download`/`acquire` is not silent.
#[cfg(unix)]
pub(super) struct CliAcquisitionProgress;

#[cfg(unix)]
impl aiperf_eval::source::AcquisitionProgress for CliAcquisitionProgress {
    fn progressed(&self, completed: usize, total: usize) {
        if completed.is_multiple_of(25) || completed == total {
            tracing::info!(completed, total, "dataset source acquisition progress");
        }
    }
}

/// The `eval dataset` clap command for shell-completion generation.
pub(super) fn cli_command() -> clap::Command {
    <Flags as clap::CommandFactory>::command()
}

/// Dispatch `aiperf eval dataset`.
pub(super) fn run(args: &[String]) -> anyhow::Result<i32> {
    let argv = crate::common::clap_output::invocation_argv("aiperf eval dataset", args);
    let flags = match Flags::try_parse_from(&argv) {
        Ok(flags) => flags,
        Err(error) => {
            return Ok(crate::common::clap_output::clap_namespace_outcome(
                &cli_command(),
                &argv,
                error,
            ));
        }
    };
    let summary = match flags.command {
        #[cfg(unix)]
        Action::List => hub::list()?,
        #[cfg(unix)]
        Action::Info(args) => hub::info(args)?,
        #[cfg(unix)]
        Action::Download(args) => hub::download(args)?,
        Action::Lock(args) => lock(args)?,
        Action::Acquire(args) => acquire(args)?,
        Action::Inspect(args) => inspect(args)?,
    };
    let rendered = if crate::logging::console::stdout_is_terminal() {
        serde_json::to_string_pretty(&summary)?
    } else {
        summary.to_string()
    };
    aiperf_core::terminal::output::emit(&format!("{rendered}\n"))?;
    Ok(0)
}

fn lock(args: LockArgs) -> anyhow::Result<Value> {
    // Every refusal that needs no Git or network runs first: an existing
    // output name (a dangling symlink included) never becomes a new lock,
    // and budgets and the commit shape are checked before any Git read.
    if std::fs::symlink_metadata(&args.output).is_ok() {
        anyhow::bail!(
            "the lock output {} already exists and a lock is never replaced; choose a different \
             --output path",
            args.output.display()
        );
    }
    let limits = (!args.metadata_only)
        .then(|| args.sources.limits())
        .transpose()?;
    if !is_git_commit_id_shape(&args.registry_revision) {
        anyhow::bail!("--registry-revision must be a full 40- or 64-hex Git commit ID");
    }
    let resolution = HarborRegistryResolution::resolve_reference(
        &read_registry_blob(&args.registry_repository, &args.registry_revision)?,
        &args.registry_url,
        &args.registry_revision,
        &args.release,
    )?;
    let Some(limits) = limits else {
        write_new_lock(&args.output, &resolution.metadata.to_json_bytes()?)?;
        return Ok(metadata_summary(&resolution.metadata));
    };
    let repositories = args
        .sources
        .repositories(&resolution.metadata, Some(&resolution.credentials))?;
    // Every member is acquired and normalized before anything is published.
    let (lock, _) = acquire_dataset_lock(
        resolution.metadata,
        &repositories.mappings,
        &NativeSourceAcquirer,
        limits,
    )?;
    write_new_lock(&args.output, &lock.to_json_bytes()?)?;
    let mut summary = executable_summary(&lock);
    summary["source_cache"] = json!(repositories.receipts);
    Ok(summary)
}

#[cfg(unix)]
const METADATA_ONLY_ACQUIRE_MESSAGE: &str = "a metadata-only lock records no content digests to re-verify; stage its sources with \
     --output DIR (plus --repository URL=PATH or --fetch for unmapped sources)";

#[cfg(unix)]
fn acquire(args: AcquireArgs) -> anyhow::Result<Value> {
    let limits = args.sources.limits()?;
    let (document, lock_bytes) = read_lock_document(&args.lock)?;
    if let LockDocument::Selected(lock) = &document {
        return acquire_selected(&args, lock, limits);
    }
    // A metadata-only lock records no content digests, so `acquire` without
    // `--output` cannot do anything whatever the source mappings are. Decide
    // that before resolving repositories: otherwise the operator is told to
    // pass `--repository`/`--fetch`, follows that advice, and only then learns
    // the real reason — after a needless source-acquisition attempt.
    if matches!(&document, LockDocument::Metadata(_)) && args.output.is_none() {
        anyhow::bail!(METADATA_ONLY_ACQUIRE_MESSAGE);
    }
    // An occupied destination (a dangling symlink included) is refused before
    // any source is acquired or staged. The atomic no-replace publication
    // below stays the real guard; this only fails fast, before the expensive
    // work, for the collision the operator can see now.
    if let Some(output) = &args.output {
        anyhow::ensure!(
            std::fs::symlink_metadata(output)
                .is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound),
            "dataset output {} already exists or cannot be inspected; remove it or choose a \
             different --output directory",
            output.display()
        );
    }
    let repositories = args.sources.repositories(document.metadata()?, None)?;
    match (&document, args.output) {
        (_, Some(output)) => {
            let receipt = source_tree::acquire(
                &document,
                &lock_bytes,
                &repositories.mappings,
                limits,
                &output,
            )?;
            Ok(receipt.summary())
        }
        (LockDocument::Executable(lock), None) => {
            let verified = reacquire_dataset_lock(
                lock,
                &repositories.mappings,
                &NativeSourceAcquirer,
                limits,
            )?;
            let mut summary = executable_summary(lock);
            summary["verified_members"] = json!(verified.len());
            summary["source_cache"] = json!(repositories.receipts);
            Ok(summary)
        }
        (LockDocument::Selected(_), None) => anyhow::bail!("V2 lock dispatch mismatch"),
        (LockDocument::Metadata(_), None) => anyhow::bail!(METADATA_ONLY_ACQUIRE_MESSAGE),
    }
}

#[cfg(unix)]
fn acquire_selected(
    args: &AcquireArgs,
    lock: &aiperf_eval::model::wire::dataset::DatasetLockV2,
    limits: HarborDatasetSourceLimits,
) -> anyhow::Result<Value> {
    use aiperf_eval::model::wire::dataset::DatasetTaskSource;
    if let Some(output) = &args.output {
        anyhow::ensure!(
            std::fs::symlink_metadata(output)
                .is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound),
            "dataset output {} already exists or cannot be inspected; remove it or choose a \
             different --output directory",
            output.display()
        );
    }
    let overrides = aiperf_eval::source::repository_mappings(
        &args.sources.repository,
        lock.release()
            .members()
            .iter()
            .filter_map(|member| match &member.source {
                DatasetTaskSource::Git { url, .. } => Some(url.as_str()),
                DatasetTaskSource::Package { .. } => None,
            }),
    )?;
    let needs_cache = !lock.release().files().is_empty()
        || lock.acquired().iter().any(|receipt| {
            match &lock.release().members()[receipt.ordinal as usize].source {
                DatasetTaskSource::Git { url, .. } => !overrides.contains_key(url),
                DatasetTaskSource::Package { .. } => true,
            }
        });
    anyhow::ensure!(
        !needs_cache || args.sources.fetch,
        "immutable source-cache access requires explicit --fetch (also with --offline)"
    );
    let options = args.sources.cache_options()?;
    let client = hub::client_for(lock.release(), options.offline)?;
    let prepared = aiperf_eval::source::selected::reacquire(
        &client,
        lock,
        &options,
        limits,
        &overrides,
        Some(&CliAcquisitionProgress),
    )?;
    if let Some(output) = &args.output {
        aiperf_eval::source::selected::export(&prepared, output)?;
    }
    let mut summary = selected_summary(lock);
    summary["verified_members"] = json!(prepared.tasks.len());
    summary["output"] = json!(args.output);
    Ok(summary)
}

/// Secure no-clobber source staging needs Unix no-follow admission.
#[cfg(not(unix))]
fn acquire(_: AcquireArgs) -> anyhow::Result<Value> {
    anyhow::bail!("eval dataset acquire requires Unix (Linux or macOS) no-follow admission")
}

fn inspect(args: InspectArgs) -> anyhow::Result<Value> {
    let (document, lock_bytes) = read_lock_document(&args.lock)?;
    if let Some(artifact) = &args.artifact {
        #[cfg(unix)]
        return match &document {
            LockDocument::Selected(lock) => {
                aiperf_eval::source::selected::artifact::inspect(lock, artifact)
            }
            _ => Ok(source_tree::inspect(&document, &lock_bytes, artifact)?.summary()),
        };
        #[cfg(not(unix))]
        {
            let _ = (artifact, lock_bytes);
            anyhow::bail!(
                "eval dataset inspect --artifact requires Unix (Linux or macOS) no-follow admission"
            );
        }
    }
    match &document {
        LockDocument::Selected(lock) => {
            let mut summary = selected_summary(lock);
            if !args.task.is_empty() || args.sample.is_some() {
                for name in &args.task {
                    anyhow::ensure!(
                        lock.acquired().iter().any(|receipt| &receipt.name == name),
                        "selection preview names task {name:?}, which is not an acquired member \
                         of this lock"
                    );
                }
                let ordinals = lock
                    .selection()
                    .ordinals()
                    .iter()
                    .copied()
                    .filter(|ordinal| {
                        args.task.is_empty()
                            || args
                                .task
                                .contains(&lock.release().members()[*ordinal as usize].name)
                    })
                    .collect::<Vec<_>>();
                summary["selection"] =
                    json!(lock.release().select_ordinals(&ordinals, args.sample)?);
            }
            Ok(summary)
        }
        LockDocument::Metadata(metadata) => {
            if !args.task.is_empty() || args.sample.is_some() {
                anyhow::bail!("selection previews need an executable lock");
            }
            Ok(metadata_summary(metadata))
        }
        LockDocument::Executable(lock) => {
            // The selection `eval run` would bind for these names (every
            // member when none is named), in upstream order.
            let mut summary = executable_summary(lock);
            summary["selection"] = json!(lock.select(&args.task, args.sample)?);
            Ok(summary)
        }
    }
}

/// Read a shortcut's immutable registry metadata through the lock command's
/// bounded Git path, before any task-source acquisition or publication.
pub(super) fn resolve_shortcut_registry(
    reference: &str,
    repository: &Path,
    revision: Option<&str>,
    url: Option<&str>,
) -> anyhow::Result<HarborRegistryResolution> {
    let revision = revision.unwrap_or("HEAD");
    let output = git_output_with_limit(
        registry_git(repository).args([
            "rev-parse",
            "--verify",
            "--end-of-options",
            &format!("{revision}^{{commit}}"),
        ]),
        64,
    )?;
    let revision = std::str::from_utf8(output.stdout.trim_ascii())
        .ok()
        .filter(|revision| output.status.success() && is_git_commit_id_shape(revision))
        .context("--registry-revision must resolve to an available commit")?;
    let original_url;
    let url = if let Some(url) = url {
        url
    } else {
        let output = git_output_with_limit(
            registry_git(repository).args(["config", "--get", "remote.origin.url"]),
            4096,
        )?;
        if !output.status.success() {
            anyhow::bail!("--registry-url is required when remote.origin.url is absent");
        }
        original_url = String::from_utf8(output.stdout)?.trim().to_owned();
        &original_url
    };
    Ok(HarborRegistryResolution::resolve_reference(
        &read_registry_blob(repository, revision)?,
        url,
        revision,
        reference,
    )?)
}

fn metadata_summary(lock: &HarborDatasetMetadataLockV1) -> Value {
    json!({
        "kind": METADATA_LOCK_KIND,
        "name": lock.name(),
        "version": lock.version(),
        "task_count": lock.members().len(),
        "digest": lock.digest_sha256(),
        "registry_revision": lock.registry_git_commit(),
    })
}

fn selected_summary(lock: &aiperf_eval::model::wire::dataset::DatasetLockV2) -> Value {
    json!({
        "kind": "harbor-dataset-lock-v2", "dataset_lock_sha256": lock.digest_sha256(),
        "name": lock.release().name(), "version": lock.release().version(),
        "member_count": lock.release().members().len(), "acquired_members": lock.acquired().len(),
        // The exact member names `--task` accepts for a selection preview.
        "task_names": lock.acquired().iter().map(|receipt| &receipt.name).collect::<Vec<_>>(),
        "dataset_files": lock.release().files().len(), "selection": lock.selection(),
    })
}

fn executable_summary(lock: &HarborDatasetLockV1) -> Value {
    let metadata = lock.metadata();
    json!({
        "kind": EXECUTABLE_LOCK_KIND,
        "dataset_lock_sha256": lock.digest_sha256(),
        "metadata_lock_sha256": metadata.digest_sha256(),
        "name": metadata.name(),
        "version": metadata.version(),
        "member_count": lock.members().len(),
        // The exact member names `--task` accepts for a selection preview.
        "task_names": lock.members().iter().map(|member| &member.name).collect::<Vec<_>>(),
        "registry_revision": metadata.registry_git_commit(),
    })
}

#[cfg(all(test, unix))]
mod tests {
    #[test]
    fn metadata_only_refuses_cache_execution_options() {
        use clap::Parser as _;
        for option in ["--offline", "--allow-full-tree", "--cache-dir"] {
            let mut args = vec![
                "dataset",
                "lock",
                "--harbor-dataset",
                "fixture",
                "--registry-repository",
                ".",
                "--registry-url",
                "https://example.invalid/registry.git",
                "--registry-revision",
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "--output",
                "lock.json",
                "--metadata-only",
                option,
            ];
            if option == "--cache-dir" {
                args.push("cache");
            }
            assert_eq!(
                super::Flags::try_parse_from(args).unwrap_err().kind(),
                clap::error::ErrorKind::ArgumentConflict
            );
        }
    }
}
