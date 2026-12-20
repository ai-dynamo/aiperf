// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Selected-member Git/package acquisition and computed executable-lock receipts.

pub mod artifact;

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs,
    io::{Read, Write},
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    thread,
};

use crate::model::wire::dataset::{
    AcquiredDatasetMember, DatasetLockV2, DatasetRelease, DatasetSelection, DatasetTaskSource,
    validate_path,
};
use crate::model::wire::import::HarborDatasetSourceLimits;
use crate::source::hub::{HubClient, transport::HubTransport};
use crate::source::import::{
    AcquiredSource, HarborImporter, HarborSource, ImportedTask, acquire_source_tree,
};
use anyhow::Context as _;
use sha2::{Digest, Sha256};

use crate::source::{AcquisitionProgress, cache::CacheOptions};

/// Harbor acquires selected packages up front; this bounds concurrent downloads.
const PACKAGE_FETCH_CONCURRENCY: usize = 16;

/// Selected imported tasks and their exact retained source snapshots, in selection order.
pub struct PreparedDataset {
    /// Complete resolved metadata with receipts for only the selected members.
    pub lock: DatasetLockV2,
    /// Existing native importer outputs; no second execution path.
    pub tasks: Vec<ImportedTask>,
    /// Raw retained source artifacts, available for explicit dataset export.
    pub sources: Vec<AcquiredSource>,
    /// Verified dataset-level files, keyed by their authored relative paths.
    pub files: BTreeMap<String, Vec<u8>>,
}

/// Acquires only selected ordinals. A package cache hit requires no archive-location RPC.
/// Distinct selected packages and selected Git members are prefetched with bounded
/// concurrency and memoized for the sequential receipt pass, so each package is read,
/// unpacked and hashed exactly once and each Git member checks out once; `progress`,
/// when present, observes each settled member against the combined total, delivered
/// monotonically. The prefetch tracks aggregate retained usage across both phases and
/// stops admitting downloads once the acquisition budget is exceeded, failing with the
/// budget error after its workers join; the sequential receipt pass stays the
/// authoritative budget check. Dataset metadata and expected content identities remain
/// separate from computed receipts.
pub fn acquire<T: HubTransport + Sync>(
    hub: &HubClient<T>,
    release: DatasetRelease,
    selection: DatasetSelection,
    options: &CacheOptions,
    limits: HarborDatasetSourceLimits,
    overrides: &HashMap<String, String>,
    progress: Option<&dyn AcquisitionProgress>,
) -> anyhow::Result<PreparedDataset> {
    acquire_inner(
        hub, release, selection, options, limits, overrides, None, progress,
    )
}

#[allow(clippy::too_many_arguments)]
fn acquire_inner<T: HubTransport + Sync>(
    hub: &HubClient<T>,
    release: DatasetRelease,
    selection: DatasetSelection,
    options: &CacheOptions,
    limits: HarborDatasetSourceLimits,
    overrides: &HashMap<String, String>,
    expected: Option<&DatasetLockV2>,
    progress: Option<&dyn AcquisitionProgress>,
) -> anyhow::Result<PreparedDataset> {
    if let crate::model::wire::dataset::DatasetProvenance::Package { service, .. } =
        release.provenance()
    {
        anyhow::ensure!(
            service.trim_end_matches('/') == hub.package_service().as_str().trim_end_matches('/'),
            "configured package authority differs from the locked dataset authority"
        );
    }
    for url in overrides.keys() {
        anyhow::ensure!(release.members().iter().any(|member| matches!(&member.source, DatasetTaskSource::Git { url: source, .. } if source == url)), "repository override is not a locked Git source");
    }
    let mut groups = BTreeMap::<&str, BTreeMap<&str, BTreeSet<&str>>>::new();
    for ordinal in selection.ordinals() {
        let member = release
            .members()
            .get(*ordinal as usize)
            .context("unknown selected ordinal")?;
        if let DatasetTaskSource::Git { url, commit, path } = &member.source {
            groups
                .entry(url)
                .or_default()
                .entry(commit)
                .or_default()
                .insert(if path == "." { "" } else { path });
        }
    }
    let mut repositories = HashMap::new();
    for (url, members) in groups {
        if overrides.contains_key(url) {
            continue;
        }
        let (repository, _) = crate::source::cache::acquire(url, &members, options, None)?;
        repositories.insert(url, repository);
    }
    // Warm the content-hash package cache and prepare Git member sources before
    // the sequential member loop; distinct packages only, in registry order. The
    // loop below reuses the memoized prefetch results instead of re-reading the
    // warmed cache, so receipt and budget accounting order is preserved without a
    // second unpack or checkout.
    let mut packages = Vec::new();
    let mut seen = BTreeSet::new();
    let mut git_members = Vec::new();
    for ordinal in selection.ordinals() {
        let member = release
            .members()
            .get(*ordinal as usize)
            .context("unknown selected ordinal")?;
        match &member.source {
            DatasetTaskSource::Package { name, content_hash } => {
                if seen.insert((name.as_str(), content_hash.as_str())) {
                    packages.push((name.as_str(), content_hash.as_str()));
                }
            }
            DatasetTaskSource::Git { url, commit, path } => {
                git_members.push((
                    *ordinal,
                    member.name.as_str(),
                    url.as_str(),
                    commit.as_str(),
                    path.as_str(),
                ));
            }
        }
    }
    // One settled-member counter across both prefetch phases keeps progress
    // accounting consistent: `total` covers selected packages plus Git
    // members. The aggregate budget counters bound retained prefetch usage
    // across both phases so an over-budget selection stops admitting
    // downloads before the sequential loop's authoritative rejection.
    let settled = AtomicUsize::new(0);
    let delivered = Mutex::new(0_usize);
    let budget_bytes = AtomicU64::new(0);
    let budget_entries = AtomicUsize::new(0);
    let total = packages.len() + git_members.len();
    let shared = PrefetchShared {
        progress,
        settled: &settled,
        delivered: &delivered,
        total,
        limits,
        budget_bytes: &budget_bytes,
        budget_entries: &budget_entries,
    };
    let prefetched = if packages.is_empty() {
        HashMap::new()
    } else {
        prefetch_packages(hub, &packages, options, limits, &shared)?
    };
    let prefetched_git = if git_members.is_empty() {
        HashMap::new()
    } else {
        prefetch_git_members(
            &git_members,
            &repositories,
            overrides,
            expected,
            options,
            limits,
            &shared,
        )?
    };
    let mut receipts = Vec::new();
    let mut tasks = Vec::new();
    let mut sources = Vec::new();
    let mut total_bytes = 0_u64;
    let mut total_entries = 0_usize;
    let members_total = selection.ordinals().len();
    tracing::info!(
        members = members_total,
        "acquiring selected dataset sources"
    );
    let mut members_done = 0_usize;
    for ordinal in selection.ordinals() {
        let member = &release.members()[*ordinal as usize];
        let (acquired, harbor_sha256) = match &member.source {
            DatasetTaskSource::Git { .. } => {
                // Reuse the memoized prefetch result; receipt and budget
                // accounting stay in this sequential selection-order pass.
                let (acquired, hash) = prefetched_git.get(ordinal).with_context(|| {
                    format!(
                        "selected member '{}' Git source was not prefetched",
                        member.name
                    )
                })?;
                (acquired.clone(), hash.clone())
            }
            DatasetTaskSource::Package { name, content_hash } => {
                // Reuse the memoized prefetch result; duplicate members sharing a
                // package clone the same entry (Arc payloads over the spool).
                let (acquired, hash) = prefetched
                    .get(&(name.as_str(), content_hash.as_str()))
                    .with_context(|| {
                        format!(
                            "selected member '{}' package '{name}' was not prefetched",
                            member.name
                        )
                    })?;
                (acquired.clone(), hash.clone())
            }
        };
        let (bytes, entries) = acquired.source_usage();
        total_bytes = total_bytes
            .checked_add(bytes)
            .context("selected source byte overflow")?;
        total_entries = total_entries
            .checked_add(entries)
            .context("selected source entry overflow")?;
        anyhow::ensure!(
            total_bytes <= limits.bytes && total_entries <= limits.entries,
            "selected source exceeds acquisition budget"
        );
        members_done += 1;
        if members_done.is_multiple_of(25) || members_done == members_total {
            tracing::info!(
                completed = members_done,
                total = members_total,
                "dataset source acquisition progress"
            );
        }
        let imported = HarborImporter::import_named_acquired(acquired.clone(), &member.name)?;
        tracing::debug!(
            member = %member.name,
            bytes,
            entries,
            "imported selected member source"
        );
        receipts.push(AcquiredDatasetMember {
            ordinal: *ordinal,
            name: member.name.clone(),
            harbor_sha256,
            source_digest: imported.report.source_digest.clone(),
            normalized_package_digest: imported.report.normalized_digest.clone(),
        });
        tasks.push(imported);
        sources.push(acquired);
    }
    let mut files = BTreeMap::new();
    for file in release.files() {
        let bytes = dataset_file(
            hub,
            &file.storage_path,
            &file.content_hash,
            options,
            limits.bytes,
        )?;
        total_bytes = total_bytes
            .checked_add(bytes.len() as u64)
            .context("dataset file byte overflow")?;
        total_entries = total_entries
            .checked_add(1)
            .context("dataset file entry overflow")?;
        anyhow::ensure!(
            total_bytes <= limits.bytes && total_entries <= limits.entries,
            "dataset files exceed acquisition budget"
        );
        files.insert(file.path.clone(), bytes);
    }
    Ok(PreparedDataset {
        lock: DatasetLockV2::new(release, selection, receipts)?,
        tasks,
        sources,
        files,
    })
}

/// Reopens only the immutable selected sources and compares every computed receipt.
/// `progress`, when present, observes each member source settled by the prefetch.
pub fn reacquire<T: HubTransport + Sync>(
    hub: &HubClient<T>,
    lock: &DatasetLockV2,
    options: &CacheOptions,
    limits: HarborDatasetSourceLimits,
    overrides: &HashMap<String, String>,
    progress: Option<&dyn AcquisitionProgress>,
) -> anyhow::Result<PreparedDataset> {
    let prepared = acquire_inner(
        hub,
        lock.release().clone(),
        lock.selection().clone(),
        options,
        limits,
        overrides,
        Some(lock),
        progress,
    )?;
    anyhow::ensure!(
        &prepared.lock == lock,
        "locked selected source/package digest mismatch"
    );
    Ok(prepared)
}

/// Memoized prefetch results keyed by `(name, content_hash)`.
type PrefetchedPackages<'a> = HashMap<(&'a str, &'a str), (AcquiredSource, String)>;

/// Progress and aggregate-budget state shared by both prefetch phases.
/// `settled` counts every settled package and Git member against `total`;
/// `delivered` clamps delivery to `progress` so concurrent workers can never
/// present a regression. `budget_bytes`/`budget_entries` accumulate the
/// retained usage of every acquired member, so a selection whose first
/// members exhaust the acquisition budget stops admitting downloads instead
/// of caching everything before the sequential loop's authoritative
/// rejection.
struct PrefetchShared<'a> {
    progress: Option<&'a dyn AcquisitionProgress>,
    settled: &'a AtomicUsize,
    delivered: &'a Mutex<usize>,
    total: usize,
    limits: HarborDatasetSourceLimits,
    budget_bytes: &'a AtomicU64,
    budget_entries: &'a AtomicUsize,
}

impl PrefetchShared<'_> {
    /// Counts one settled member and delivers the progress update. Delivery
    /// holds the clamp lock so a later-settled worker cannot overtake an
    /// earlier one between the counter increment and the callback, which
    /// would let the sink observe a regression (N then N-1).
    fn settle(&self) {
        let done = self.settled.fetch_add(1, Ordering::Relaxed) + 1;
        if let Some(progress) = self.progress {
            let mut delivered = self
                .delivered
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if done > *delivered {
                *delivered = done;
                progress.progressed(done, self.total);
            }
        }
    }

    /// Adds one acquired member's retained usage to the aggregate prefetch
    /// budget and reports whether the configured limits are now exceeded.
    /// Each distinct package or Git member is counted once here; the
    /// sequential loop re-accumulates per selected ordinal, so overflow here
    /// implies the sequential loop's rejection and the prefetch can fail
    /// without admitting further downloads.
    fn exceeds_budget(&self, bytes: u64, entries: usize) -> bool {
        let total_bytes = self.budget_bytes.fetch_add(bytes, Ordering::Relaxed) + bytes;
        let total_entries = self.budget_entries.fetch_add(entries, Ordering::Relaxed) + entries;
        total_bytes > self.limits.bytes || total_entries > self.limits.entries
    }
}

/// Warms or verifies the content-hash cache for every distinct selected package
/// with bounded concurrency and returns the memoized results keyed by
/// `(name, content_hash)`. The sequential selection loop reuses these sources
/// instead of re-reading the warmed cache, so each package is read, unpacked and
/// hashed exactly once. `package` publishes through `persist_noclobber`, which is
/// already race-safe. The cache directory is synced once after every worker has
/// joined, not once per package. The first failure stops new work and is
/// returned once every worker has joined. An aggregate-budget overflow also
/// stops new work: the budget error is returned once every worker has joined.
fn prefetch_packages<'a, T: HubTransport + Sync>(
    hub: &HubClient<T>,
    packages: &[(&'a str, &'a str)],
    options: &CacheOptions,
    limits: HarborDatasetSourceLimits,
    shared: &PrefetchShared<'_>,
) -> anyhow::Result<PrefetchedPackages<'a>> {
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let first_error = Mutex::new(None::<anyhow::Error>);
    let memoized = Mutex::new(HashMap::new());
    thread::scope(|scope| {
        for _ in 0..PACKAGE_FETCH_CONCURRENCY.min(packages.len()) {
            scope.spawn(|| {
                loop {
                    if failed.load(Ordering::Relaxed) {
                        return;
                    }
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(name, content_hash)) = packages.get(index) else {
                        return;
                    };
                    match package(hub, name, content_hash, options, limits) {
                        Ok(acquired) => {
                            let (bytes, entries) = acquired.0.source_usage();
                            if shared.exceeds_budget(bytes, entries) {
                                failed.store(true, Ordering::Relaxed);
                                let mut first =
                                    first_error.lock().unwrap_or_else(PoisonError::into_inner);
                                if first.is_none() {
                                    *first = Some(anyhow::anyhow!(
                                        "selected source exceeds acquisition budget"
                                    ));
                                }
                            }
                            memoized
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .insert((name, content_hash), acquired);
                            shared.settle();
                        }
                        Err(error) => {
                            failed.store(true, Ordering::Relaxed);
                            let mut first =
                                first_error.lock().unwrap_or_else(PoisonError::into_inner);
                            if first.is_none() {
                                *first =
                                    Some(error.context(format!("prefetching package '{name}'")));
                            }
                            return;
                        }
                    }
                }
            });
        }
    });
    if let Some(error) = first_error
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take()
    {
        return Err(error);
    }
    // Workers publish cache entries as already-synced staged files via atomic
    // rename; make the directory entries themselves durable with one sync now
    // that every worker has joined, instead of 16-way concurrent fsyncs of the
    // same directory inode.
    let directory = crate::source::cache::open_root(&options.root)?;
    directory.sync_all()?;
    Ok(memoized
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner))
}

/// Prepares every selected Git member's source with bounded concurrency and
/// returns the memoized results keyed by selection ordinal. Work items carry
/// `(ordinal, member name, url, commit, path)`. Members sharing a pinned
/// `(url, commit)` reuse the one cached repository clone: every access to it is
/// read-only Git plumbing, each member's conversion runs in its own private
/// checkout (`checkout::prepare`), LFS objects publish through
/// `persist_noclobber`, and prepared sources publish through
/// `rename_noreplace_at`, so workers never share mutable state. Receipt and
/// per-ordinal budget accounting stay in the sequential selection loop. The
/// first failure — or an aggregate-budget overflow — stops new work and is
/// returned once every worker has joined.
fn prefetch_git_members(
    members: &[(u32, &str, &str, &str, &str)],
    repositories: &HashMap<&str, tempfile::TempDir>,
    overrides: &HashMap<String, String>,
    expected: Option<&DatasetLockV2>,
    options: &CacheOptions,
    limits: HarborDatasetSourceLimits,
    shared: &PrefetchShared<'_>,
) -> anyhow::Result<HashMap<u32, (AcquiredSource, String)>> {
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let first_error = Mutex::new(None::<anyhow::Error>);
    let memoized = Mutex::new(HashMap::new());
    thread::scope(|scope| {
        for _ in 0..PACKAGE_FETCH_CONCURRENCY.min(members.len()) {
            scope.spawn(|| {
                loop {
                    if failed.load(Ordering::Relaxed) {
                        return;
                    }
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(ordinal, name, url, commit, path)) = members.get(index) else {
                        return;
                    };
                    let work = || -> anyhow::Result<(AcquiredSource, String)> {
                        let started = std::time::Instant::now();
                        let repository = overrides
                            .get(url)
                            .map(String::as_str)
                            .or_else(|| {
                                repositories
                                    .get(url)
                                    .and_then(|repository| repository.path().to_str())
                            })
                            .context("selected Git repository mapping missing or not UTF-8")?;
                        let source = HarborSource::pinned_git(
                            repository,
                            commit,
                            if path == "." {
                                "task.toml".to_owned()
                            } else {
                                format!("{path}/task.toml")
                            },
                        )?;
                        let acquired =
                            if let Some(receipt) = expected.and_then(|lock| lock.member(ordinal)) {
                                crate::source::lfs::acquire_locked(
                                    &source,
                                    url,
                                    options,
                                    limits,
                                    &receipt.source_digest,
                                )?
                            } else {
                                crate::source::lfs::acquire(&source, url, options, limits)?
                            };
                        let hash = acquired.harbor_sha256()?;
                        let (bytes, entries) = acquired.source_usage();
                        tracing::debug!(
                            member = name,
                            commit,
                            bytes,
                            entries,
                            elapsed_ms = started.elapsed().as_millis(),
                            "git member source prepared"
                        );
                        Ok((acquired, hash))
                    };
                    match work() {
                        Ok(acquired) => {
                            let (bytes, entries) = acquired.0.source_usage();
                            if shared.exceeds_budget(bytes, entries) {
                                failed.store(true, Ordering::Relaxed);
                                let mut first =
                                    first_error.lock().unwrap_or_else(PoisonError::into_inner);
                                if first.is_none() {
                                    *first = Some(anyhow::anyhow!(
                                        "selected source exceeds acquisition budget"
                                    ));
                                }
                            }
                            memoized
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .insert(ordinal, acquired);
                            shared.settle();
                        }
                        Err(error) => {
                            failed.store(true, Ordering::Relaxed);
                            let mut first =
                                first_error.lock().unwrap_or_else(PoisonError::into_inner);
                            if first.is_none() {
                                *first =
                                    Some(error.context(format!("acquiring Git member '{name}'")));
                            }
                            return;
                        }
                    }
                }
            });
        }
    });
    if let Some(error) = first_error
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take()
    {
        return Err(error);
    }
    Ok(memoized
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner))
}

fn package<T: HubTransport>(
    hub: &HubClient<T>,
    name: &str,
    expected: &str,
    options: &CacheOptions,
    limits: HarborDatasetSourceLimits,
) -> anyhow::Result<(AcquiredSource, String)> {
    let directory = crate::source::cache::open_root(&options.root)?;
    let anchor = crate::source::pinned_dir::anchored_path(&directory)?.join(".");
    let key = format!(
        "hub-package-{:x}.tar.gz",
        Sha256::digest(format!("{}\0{name}\0{expected}", hub.package_service()).as_bytes())
    );
    let path = anchor.join(&key);
    // Serialize this entry's read, repair and publication within the process
    // (see `cache_entry_lock`): the re-verify → discard → re-publish repair
    // sequence below must be atomic with respect to another in-process
    // acquisition publishing a valid replacement for the same entry.
    let entry_lock = cache_entry_lock(&directory, &key)?;
    let _entry_guard = entry_lock.lock().unwrap_or_else(PoisonError::into_inner);
    let cached = match crate::source::read_bounded_lock(&path, limits.bytes) {
        Ok(bytes) => Some(bytes),
        Err(error)
            if error
                .downcast_ref::<std::io::Error>()
                .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound) =>
        {
            None
        }
        Err(error) => return Err(error.context("package cache refused")),
    };
    let mut repaired = false;
    if let Some(bytes) = cached {
        match unpack(&bytes, expected, limits) {
            Ok(acquired) => {
                let (unpacked, entries) = acquired.0.source_usage();
                tracing::debug!(
                    package = name,
                    bytes = unpacked,
                    entries,
                    "task package served from cache"
                );
                return Ok(acquired);
            }
            // A budget rejection describes a valid cached archive that exceeds
            // the configured limits, not corruption: deleting it and
            // re-downloading the identical bytes would fail again and destroy
            // offline availability, so it propagates unchanged.
            Err(error) if is_unpack_budget_rejection(&error) => {
                return Err(error.context(format!(
                    "cached package '{name}' exceeds the acquisition budget: {}",
                    path.display()
                )));
            }
            // An operational I/O failure (tempdir creation, ENOSPC,
            // permission or spool errors) is a local condition, not content
            // corruption: the cached bytes may be perfectly valid, so the
            // error propagates unchanged and the entry is retained —
            // deleting it would destroy offline availability without fixing
            // the local failure. See `is_operational_unpack_failure`.
            Err(error) if is_operational_unpack_failure(&error) => {
                return Err(error.context(format!(
                    "cached package '{name}' unpack failed on a local I/O error: {}",
                    path.display()
                )));
            }
            Err(error) if options.offline => {
                return Err(error.context(format!(
                    "cached package '{name}' content verification failed: {}",
                    path.display()
                )));
            }
            Err(error) => {
                // Mirror the git cache repair: a poisoned entry is discarded and
                // re-downloaded rather than failing the acquisition. A
                // concurrent process may have discarded the same corrupt entry
                // and already published a valid replacement, so re-read and
                // re-verify first and only discard content that still fails.
                match reverify_cached_package(&path, name, expected, limits)? {
                    Some(acquired) => return Ok(acquired),
                    None => {
                        repaired = true;
                        tracing::warn!(
                            package = name,
                            cache_path = %path.display(),
                            error = %error,
                            "cached package failed content verification; re-downloading"
                        );
                        remove_corrupt_cache_entry(&path, name)?;
                    }
                }
            }
        }
    } else {
        tracing::debug!(package = name, "task package cache miss");
    }
    anyhow::ensure!(
        !options.offline,
        "--offline: package '{name}' content not cached at {}; download once online",
        path.display()
    );
    let archive = hub.task_archive(name, &format!("sha256:{expected}"))?;
    anyhow::ensure!(
        archive.content_hash == expected,
        "resolved task archive changed immutable content identity"
    );
    if archive.yanked_at.is_some() {
        tracing::warn!(package = name, "Harbor task version is yanked");
    }
    tracing::debug!(package = name, "downloading task package");
    let started = std::time::Instant::now();
    let bytes = hub.download(&archive.archive_path, limits.bytes)?;
    tracing::debug!(
        package = name,
        bytes = bytes.len(),
        elapsed_ms = started.elapsed().as_millis(),
        "downloaded task package"
    );
    let acquired = unpack(&bytes, expected, limits)?;
    if repaired {
        let (unpacked, _) = acquired.0.source_usage();
        tracing::info!(
            package = name,
            bytes = bytes.len(),
            unpacked_bytes = unpacked,
            "re-downloaded package passed content verification"
        );
    }
    let mut staged = tempfile::NamedTempFile::new_in(&anchor)?;
    staged.write_all(&bytes)?;
    staged.as_file().sync_all()?;
    // The staged file is synced before the atomic rename; the cache directory
    // entry is synced once by `prefetch_packages` after every worker has joined.
    // `package` runs only under `prefetch_packages`, so no per-call directory
    // fsync remains here.
    match staged.persist_noclobber(&path) {
        Ok(_) => {}
        Err(error) if path.try_exists()? => {
            let other = crate::source::read_bounded_lock(&path, limits.bytes)?;
            unpack(&other, expected, limits)
                .with_context(|| format!("concurrent package cache publication failed: {error}"))?;
        }
        Err(error) => return Err(error.error.into()),
    }
    Ok(acquired)
}

/// Classifies an `unpack` failure. Budget rejections describe a perfectly
/// valid archive that exceeds the configured acquisition limits, so the
/// cached bytes must be kept and the error propagated unchanged; local
/// operational I/O failures (`is_operational_unpack_failure`) are likewise
/// preserved, since the cached bytes may be valid. Every remaining failure
/// (content-hash mismatch, malformed archive, duplicate or unsupported
/// entries) is content corruption the self-repair path may discard and
/// re-download. `unpack` raises exactly these budget messages; matching them
/// here keeps the classification local to the two functions.
fn is_unpack_budget_rejection(error: &anyhow::Error) -> bool {
    const BUDGET_MESSAGES: [&str; 3] = [
        "package archive entry budget exceeded",
        "package expansion byte budget exceeded",
        "package expansion byte overflow",
    ];
    error.chain().any(|cause| {
        let message = cause.to_string();
        BUDGET_MESSAGES
            .iter()
            .any(|marker| message.contains(marker))
    })
}

/// Classifies an `unpack` failure as a local operational I/O error: tempdir
/// creation, ENOSPC, permission and spool failures surface as a plain
/// `std::io::Error` in the chain. These are local conditions, not content
/// corruption — the cached bytes may be perfectly valid — so repair must
/// propagate them unchanged and retain the cache entry. Archive-decode
/// failures (truncated or bit-rotted bytes) also surface as `io::Error` but
/// are wrapped in [`CorruptPackageArchive`] at the decode site, keeping them
/// on the evict-and-redownload path; only content failures (decode errors,
/// hash mismatch, duplicate or unsupported entries) may evict.
fn is_operational_unpack_failure(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| cause.is::<std::io::Error>())
}

/// Process-local per-entry locks serializing cache read, repair and
/// publication for one cached package. The key is the pinned cache root's
/// device+inode plus the entry name, so distinct descriptor-anchored
/// spellings of the same entry (`/proc/self/fd/N/...` differs per open)
/// share one lock. Holding the entry lock across
/// re-verify → discard → download → publish closes the in-process TOCTOU in
/// which a concurrent thread publishes a valid replacement after this
/// thread's re-verification but before its unlink: with the lock, the
/// replacement is either published first (and adopted by re-verification) or
/// after the repair completes. Cross-process repair remains best-effort:
/// `persist_noclobber` keeps publication atomic, but a foreign process can
/// still unlink a replacement published after its re-verification, in which
/// case the next acquisition simply re-downloads. Entries are never removed
/// from the map; the bound is one small lock per distinct cached package
/// this process touches.
fn cache_entry_lock(directory: &fs::File, name: &str) -> anyhow::Result<Arc<Mutex<()>>> {
    use std::os::unix::fs::MetadataExt;
    /// Keyed by the pinned cache root's device+inode plus the entry name.
    type CacheEntryLocks = Mutex<BTreeMap<(u64, u64, String), Arc<Mutex<()>>>>;
    static LOCKS: std::sync::OnceLock<CacheEntryLocks> = std::sync::OnceLock::new();
    let metadata = directory.metadata()?;
    Ok(LOCKS
        .get_or_init(|| Mutex::new(BTreeMap::new()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .entry((metadata.dev(), metadata.ino(), name.to_owned()))
        .or_default()
        .clone())
}

/// Re-reads and re-verifies a cached package after its first verification
/// failure. Publication through `persist_noclobber` is atomic, so a
/// concurrent process can replace a corrupt entry with a valid one between
/// the first read and repair. Returns `Ok(Some(_))` with the verified
/// replacement (the re-download is then skipped entirely), `Ok(None)` when
/// the on-disk entry still fails verification or a concurrent repair already
/// removed it, and `Err` when the replacement is rejected by the acquisition
/// budget, the cache read itself is refused, or re-verification hits a local
/// operational I/O failure (which must not discard the entry).
fn reverify_cached_package(
    path: &std::path::Path,
    name: &str,
    expected: &str,
    limits: HarborDatasetSourceLimits,
) -> anyhow::Result<Option<(AcquiredSource, String)>> {
    let current = match crate::source::read_bounded_lock(path, limits.bytes) {
        Ok(bytes) => bytes,
        Err(error)
            if error
                .downcast_ref::<std::io::Error>()
                .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound) =>
        {
            return Ok(None);
        }
        Err(error) => return Err(error.context("package cache refused")),
    };
    match unpack(&current, expected, limits) {
        Ok(acquired) => {
            tracing::info!(
                package = name,
                cache_path = %path.display(),
                "cached package re-verified after repair race; using concurrent replacement"
            );
            Ok(Some(acquired))
        }
        Err(error) if is_unpack_budget_rejection(&error) => Err(error.context(format!(
            "cached package '{name}' exceeds the acquisition budget: {}",
            path.display()
        ))),
        Err(error) if is_operational_unpack_failure(&error) => Err(error.context(format!(
            "cached package '{name}' re-verification failed on a local I/O error: {}",
            path.display()
        ))),
        Err(_) => Ok(None),
    }
}

/// Discards a twice-rejected cache entry. A concurrent repair can remove it
/// first, so an already-missing entry is not an error.
fn remove_corrupt_cache_entry(path: &std::path::Path, name: &str) -> anyhow::Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            tracing::debug!(
                package = name,
                cache_path = %path.display(),
                "corrupt cached package already removed by a concurrent repair"
            );
            Ok(())
        }
        Err(error) => Err(anyhow::Error::new(error).context(format!(
            "cannot discard corrupt cached package '{name}' at {}",
            path.display()
        ))),
    }
}

/// Publishes an immutable executable lock in the source cache and returns its stable path.
pub fn publish_lock(
    lock: &DatasetLockV2,
    options: &CacheOptions,
) -> anyhow::Result<std::path::PathBuf> {
    let bytes = lock.to_json_bytes()?;
    let directory = crate::source::cache::open_root(&options.root)?;
    let name = format!("hub-lock-{}.json", lock.digest_sha256());
    let path = crate::source::pinned_dir::anchored_path(&directory)?.join(&name);
    match crate::source::read_bounded_lock(&path, u64::MAX) {
        Ok(existing) => {
            anyhow::ensure!(
                DatasetLockV2::from_json_bytes(&existing)? == *lock,
                "immutable cached dataset lock mismatch"
            );
            tracing::debug!(lock = %name, "cached dataset lock already published");
        }
        Err(error)
            if error
                .downcast_ref::<std::io::Error>()
                .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound) =>
        {
            let mut staged = tempfile::NamedTempFile::new_in(
                crate::source::pinned_dir::anchored_path(&directory)?,
            )?;
            staged.write_all(&bytes)?;
            staged.as_file().sync_all()?;
            if let Err(error) = staged.persist_noclobber(&path) {
                let existing =
                    crate::source::read_bounded_lock(&path, u64::MAX).context(error.to_string())?;
                anyhow::ensure!(
                    DatasetLockV2::from_json_bytes(&existing)? == *lock,
                    "concurrent immutable cached dataset lock mismatch"
                );
            }
            directory.sync_all()?;
            tracing::debug!(lock = %name, "published dataset lock to cache");
        }
        Err(error) => return Err(error),
    }
    Ok(std::path::absolute(options.root.join(name))?)
}

/// Exports verified selected trees, dataset files and their executable lock atomically.
/// The output must be a new directory; no existing entry is replaced.
pub fn export(prepared: &PreparedDataset, output: &std::path::Path) -> anyhow::Result<()> {
    use std::os::unix::fs::DirBuilderExt;
    let lock = &prepared.lock;
    let bytes = lock.to_json_bytes()?;
    anyhow::ensure!(
        prepared.sources.len() == lock.acquired().len(),
        "export source membership mismatch"
    );
    anyhow::ensure!(
        prepared.files.len() == lock.release().files().len(),
        "export dataset-file membership mismatch"
    );
    crate::source::source_tree::publish_output(output, |stage| {
        let tasks = stage.join("tasks");
        fs::DirBuilder::new().mode(0o700).create(&tasks)?;
        for (source, member) in prepared.sources.iter().zip(lock.acquired()) {
            anyhow::ensure!(
                source.source_digest() == member.source_digest,
                "export source digest mismatch"
            );
            let destination = tasks.join(format!("{:08}", member.ordinal));
            fs::DirBuilder::new().mode(0o700).create(&destination)?;
            source.materialize_into(&destination)?;
        }
        let files = stage.join("files");
        fs::DirBuilder::new().mode(0o700).create(&files)?;
        for file in lock.release().files() {
            let bytes = prepared
                .files
                .get(&file.path)
                .context("export dataset file missing")?;
            anyhow::ensure!(
                format!("{:x}", Sha256::digest(bytes)) == file.content_hash,
                "export dataset-file digest mismatch"
            );
            let path = files.join(&file.path);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(path, bytes)?;
        }
        fs::write(stage.join("dataset.lock.json"), &bytes)?;
        Ok(())
    })
}

fn dataset_file<T: HubTransport>(
    hub: &HubClient<T>,
    storage_path: &str,
    expected: &str,
    options: &CacheOptions,
    limit: u64,
) -> anyhow::Result<Vec<u8>> {
    let directory = crate::source::cache::open_root(&options.root)?;
    let anchor = crate::source::pinned_dir::anchored_path(&directory)?;
    let path = anchor.join(format!(
        "hub-file-{:x}",
        Sha256::digest(format!("{}\0{storage_path}\0{expected}", hub.package_service()).as_bytes())
    ));
    let cached = match crate::source::read_bounded_lock(&path, limit) {
        Ok(bytes) => Some(bytes),
        Err(error)
            if error
                .downcast_ref::<std::io::Error>()
                .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound) =>
        {
            None
        }
        Err(error) => return Err(error),
    };
    if let Some(bytes) = cached {
        anyhow::ensure!(
            format!("{:x}", Sha256::digest(&bytes)) == expected,
            "cached dataset-file digest mismatch"
        );
        tracing::debug!(
            storage_path,
            bytes = bytes.len(),
            "dataset file served from cache"
        );
        return Ok(bytes);
    }
    tracing::debug!(storage_path, "dataset file cache miss");
    anyhow::ensure!(
        !options.offline,
        "--offline: dataset file '{storage_path}' is not cached at {}",
        path.display()
    );
    let started = std::time::Instant::now();
    let bytes = hub.download(storage_path, limit)?;
    tracing::debug!(
        storage_path,
        bytes = bytes.len(),
        elapsed_ms = started.elapsed().as_millis(),
        "downloaded dataset file"
    );
    anyhow::ensure!(
        format!("{:x}", Sha256::digest(&bytes)) == expected,
        "downloaded dataset-file digest mismatch"
    );
    let mut staged = tempfile::NamedTempFile::new_in(&anchor)?;
    staged.write_all(&bytes)?;
    staged.as_file().sync_all()?;
    if let Err(error) = staged.persist_noclobber(&path) {
        let existing = crate::source::read_bounded_lock(&path, limit).context(error.to_string())?;
        anyhow::ensure!(
            format!("{:x}", Sha256::digest(&existing)) == expected,
            "concurrent dataset-file digest mismatch"
        );
    }
    directory.sync_all()?;
    Ok(bytes)
}

/// Test-only instrumentation: this crate's unit tests count package unpacks to
/// prove the prefetch memoization unpacks each distinct package exactly once.
#[cfg(test)]
static UNPACK_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Test-only one-shot fault injection: the next unpack fails with an
/// operational I/O error, exercising the cache-retention classification.
#[cfg(test)]
static FORCE_OPERATIONAL_UNPACK_FAILURE: AtomicBool = AtomicBool::new(false);

/// Marks an archive-decode failure: the cached bytes themselves could not be
/// decompressed or parsed, which is content corruption the repair path may
/// evict and re-download. Kept distinct from the operational I/O failures
/// `unpack` can also raise (tempdir creation, ENOSPC, permission or spool
/// errors), which are local conditions that must propagate with the cached
/// entry retained; the inner error is deliberately not chained as `source`
/// so `is_operational_unpack_failure` never sees it as a plain `io::Error`.
#[derive(Debug)]
struct CorruptPackageArchive(std::io::Error);

impl std::fmt::Display for CorruptPackageArchive {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "package archive decode failed: {}", self.0)
    }
}

impl std::error::Error for CorruptPackageArchive {}

fn unpack(
    bytes: &[u8],
    expected: &str,
    limits: HarborDatasetSourceLimits,
) -> anyhow::Result<(AcquiredSource, String)> {
    #[cfg(test)]
    UNPACK_COUNT.fetch_add(1, Ordering::Relaxed);
    #[cfg(test)]
    if FORCE_OPERATIONAL_UNPACK_FAILURE.swap(false, Ordering::Relaxed) {
        return Err(anyhow::Error::new(std::io::Error::new(
            std::io::ErrorKind::StorageFull,
            "simulated package spool exhaustion",
        )));
    }
    let root = tempfile::tempdir()?;
    let mut archive = tar::Archive::new(flate2::read::GzDecoder::new(bytes));
    let mut files = BTreeMap::new();
    let mut entries = BTreeSet::new();
    let mut total = 0_u64;
    for entry in archive.entries().map_err(CorruptPackageArchive)? {
        let mut entry = entry.map_err(CorruptPackageArchive)?;
        let path = entry.path().map_err(CorruptPackageArchive)?.into_owned();
        let relative = path.to_str().context("package archive path is not UTF-8")?;
        // Python tar writers can spell directory entries with a trailing slash.
        let relative = relative.trim_end_matches('/');
        validate_path(relative)?;
        anyhow::ensure!(
            entries.insert(relative.to_owned()),
            "duplicate package archive entry"
        );
        anyhow::ensure!(
            entries.len() <= limits.entries,
            "package archive entry budget exceeded"
        );
        let target = root.path().join(relative);
        if entry.header().entry_type().is_dir() {
            fs::create_dir_all(&target)?;
            continue;
        }
        anyhow::ensure!(
            entry.header().entry_type().is_file(),
            "unsupported package archive special entry"
        );
        total = total
            .checked_add(entry.size())
            .context("package expansion byte overflow")?;
        anyhow::ensure!(
            total <= limits.bytes,
            "package expansion byte budget exceeded"
        );
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&target)?;
        let mut hash = Sha256::new();
        let mut buffer = [0_u8; 65536];
        loop {
            let count = entry.read(&mut buffer).map_err(CorruptPackageArchive)?;
            if count == 0 {
                break;
            }
            file.write_all(&buffer[..count])?;
            hash.update(&buffer[..count]);
        }
        use std::os::unix::fs::PermissionsExt;
        file.set_permissions(fs::Permissions::from_mode(
            if entry.header().mode().map_err(CorruptPackageArchive)? & 0o111 == 0 {
                0o644
            } else {
                0o755
            },
        ))?;
        files.insert(relative.to_owned(), format!("{:x}", hash.finalize()));
    }
    let mut hash = Sha256::new();
    for (path, digest) in files {
        hash.update(path.as_bytes());
        hash.update([0]);
        hash.update(digest.as_bytes());
        hash.update(b"\n");
    }
    let observed = format!("{:x}", hash.finalize());
    anyhow::ensure!(
        observed == expected,
        "Harbor published package content hash mismatch"
    );
    // The archive already contains Packager's selected files. Reapplying default
    // ignores here would falsely discard files explicitly unignored at publication.
    Ok((acquire_source_tree(root.path(), "task.toml")?, observed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::wire::dataset::{DatasetProvenance, DatasetReleaseMember};
    use crate::source::hub::{
        HubError,
        config::HubConfig,
        transport::{HubRequest, HubResponse},
    };
    use std::collections::VecDeque;

    struct Fake {
        responses: Mutex<VecDeque<HubResponse>>,
    }

    impl HubTransport for &Fake {
        fn send(&self, _: HubRequest) -> Result<HubResponse, HubError> {
            Ok(self
                .responses
                .lock()
                .unwrap()
                .pop_front()
                .expect("unexpected network request"))
        }
    }

    /// Builds a real published package archive and its content hash from
    /// explicit file payloads, mirroring the integration suite's helper.
    fn archive_of(files: BTreeMap<&str, Vec<u8>>) -> (Vec<u8>, String) {
        let mut hash = Sha256::new();
        let mut archive = tar::Builder::new(flate2::write::GzEncoder::new(
            Vec::new(),
            flate2::Compression::default(),
        ));
        for (path, bytes) in files {
            hash.update(path.as_bytes());
            hash.update([0]);
            hash.update(format!("{:x}", Sha256::digest(&bytes)).as_bytes());
            hash.update(b"\n");
            let mut header = tar::Header::new_gnu();
            header.set_size(bytes.len() as u64);
            header.set_mode(0o755);
            header.set_cksum();
            archive
                .append_data(&mut header, path, bytes.as_slice())
                .unwrap();
        }
        let bytes = archive.into_inner().unwrap().finish().unwrap();
        (bytes, format!("{:x}", hash.finalize()))
    }

    /// Builds a real published package archive and its content hash from the
    /// swe-style fixture, mirroring the integration suite's helper.
    fn package_bytes() -> (Vec<u8>, String) {
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../aiperf/fixtures/harbor_samples/swe-style/known-good");
        let mut files = BTreeMap::new();
        for path in [
            "task.toml",
            "instruction.md",
            "environment/Dockerfile",
            "environment/buggy.txt",
            "environment/case.txt",
            "solution/gold.txt",
            "tests/test.sh",
        ] {
            files.insert(path, std::fs::read(fixture.join(path)).unwrap());
        }
        archive_of(files)
    }

    /// A transport that serves every selected package the same archive and
    /// counts archive downloads; metadata RPCs are uncounted.
    struct CountingFake {
        archive: Vec<u8>,
        hash: String,
        downloads: AtomicUsize,
    }

    impl HubTransport for &CountingFake {
        fn send(&self, request: HubRequest) -> Result<HubResponse, HubError> {
            if request.url.path().contains("/storage/") {
                self.downloads.fetch_add(1, Ordering::Relaxed);
                return Ok(HubResponse {
                    status: 200,
                    body: self.archive.clone(),
                    retry_after: None,
                    location: None,
                    upload_offset: None,
                });
            }
            Ok(HubResponse {
                status: 200,
                body: serde_json::to_vec(&serde_json::json!({
                    "id": "task",
                    "archive_path": "example/task/hash/dist.tar.gz",
                    "content_hash": self.hash,
                }))
                .unwrap(),
                retry_after: None,
                location: None,
                upload_offset: None,
            })
        }
    }

    /// A transport that fails and counts every request, proving no network
    /// access happens on the path under test.
    struct RefusingFake {
        requests: AtomicUsize,
    }

    impl HubTransport for &RefusingFake {
        fn send(&self, _: HubRequest) -> Result<HubResponse, HubError> {
            self.requests.fetch_add(1, Ordering::Relaxed);
            Err(HubError::Unavailable)
        }
    }

    fn release_of_packages(count: u32, hash: &str) -> DatasetRelease {
        DatasetRelease::new(
            "example/suite".into(),
            format!("sha256:{}", "e".repeat(64)),
            DatasetProvenance::Package {
                service: "https://ofhuhcpkvzjlejydnvyd.supabase.co/".into(),
                content_hash: "e".repeat(64),
                revision: Some(1),
            },
            (0..count)
                .map(|ordinal| DatasetReleaseMember {
                    ordinal,
                    name: format!("member-{ordinal}"),
                    root_filter_name: None,
                    source: DatasetTaskSource::Package {
                        name: format!("example/pkg-{ordinal:02}"),
                        content_hash: hash.to_owned(),
                    },
                })
                .collect(),
            Vec::new(),
            Vec::new(),
        )
        .unwrap()
    }

    fn test_options(root: &std::path::Path) -> CacheOptions {
        CacheOptions {
            root: root.to_owned(),
            offline: false,
            allow_full_tree: false,
        }
    }

    /// Creates the cache root with the owner-private mode `open_root` requires.
    fn private_cache_root(parent: &std::path::Path) -> std::path::PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let root = parent.join("cache");
        std::fs::create_dir(&root).unwrap();
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700)).unwrap();
        root
    }

    /// Computes the on-disk cache path `package` uses for one package.
    fn package_cache_path<T: HubTransport>(
        hub: &HubClient<T>,
        root: &std::path::Path,
        name: &str,
        expected: &str,
    ) -> std::path::PathBuf {
        root.join(format!(
            "hub-package-{:x}.tar.gz",
            Sha256::digest(format!("{}\0{name}\0{expected}", hub.package_service()).as_bytes())
        ))
    }

    /// Extracts the error from a result whose success payload carries no
    /// `Debug` implementation.
    fn expect_error<T>(result: anyhow::Result<T>) -> anyhow::Error {
        match result {
            Ok(_) => panic!("expected an error"),
            Err(error) => error,
        }
    }

    #[test]
    fn memoized_prefetch_unpacks_shared_package_once() {
        // UNPACK_COUNT is process-global; sibling tests also unpack. Run the
        // counting assertion in a fresh single-threaded child process.
        if crate::source::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(memoized_prefetch_unpacks_shared_package_once)
            ),
            &[],
        ) {
            return;
        }
        let (archive, hash) = package_bytes();
        let fake = Fake {
            responses: Mutex::new(VecDeque::from([
                HubResponse {
                    status: 200,
                    body: serde_json::to_vec(&serde_json::json!({
                        "id": "task",
                        "archive_path": "example/task/hash/dist.tar.gz",
                        "content_hash": hash,
                    }))
                    .unwrap(),
                    retry_after: None,
                    location: None,
                    upload_offset: None,
                },
                HubResponse {
                    status: 200,
                    body: archive,
                    retry_after: None,
                    location: None,
                    upload_offset: None,
                },
            ])),
        };
        let hub = HubClient::with_transport(HubConfig::anonymous().unwrap(), &fake);
        let root = tempfile::tempdir().unwrap();
        let options = CacheOptions {
            root: root.path().join("cache"),
            offline: false,
            allow_full_tree: false,
        };
        let release = DatasetRelease::new(
            "example/suite".into(),
            format!("sha256:{}", "e".repeat(64)),
            DatasetProvenance::Package {
                service: "https://ofhuhcpkvzjlejydnvyd.supabase.co/".into(),
                content_hash: "e".repeat(64),
                revision: Some(1),
            },
            ["first", "second"]
                .into_iter()
                .enumerate()
                .map(|(ordinal, name)| DatasetReleaseMember {
                    ordinal: ordinal as u32,
                    name: name.into(),
                    root_filter_name: None,
                    source: DatasetTaskSource::Package {
                        name: "example/shared".into(),
                        content_hash: hash.clone(),
                    },
                })
                .collect(),
            Vec::new(),
            Vec::new(),
        )
        .unwrap();
        let selection = release.select_ordinals(&[0, 1], None).unwrap();
        let before = UNPACK_COUNT.load(Ordering::Relaxed);
        let prepared = acquire(
            &hub,
            release,
            selection,
            &options,
            HarborDatasetSourceLimits {
                bytes: 1024 * 1024,
                entries: 100,
            },
            &HashMap::new(),
            None,
        )
        .unwrap();
        assert_eq!(prepared.tasks.len(), 2);
        assert_eq!(
            UNPACK_COUNT.load(Ordering::Relaxed) - before,
            1,
            "two selected members sharing one package must unpack exactly once"
        );
    }

    #[test]
    fn aggregate_budget_excess_stops_prefetch_admission_early() {
        let (archive, hash) = package_bytes();
        let generous = HarborDatasetSourceLimits {
            bytes: u64::MAX,
            entries: usize::MAX,
        };
        let (usage_bytes, _) = unpack(&archive, &hash, generous).unwrap().0.source_usage();
        // One package fits the per-package budget exactly; the aggregate of
        // two exceeds it, so the prefetch budget trips on the second settle.
        let limits = HarborDatasetSourceLimits {
            bytes: usage_bytes,
            entries: usize::MAX,
        };
        unpack(&archive, &hash, limits).unwrap();
        const PACKAGES: u32 = 24;
        let release = release_of_packages(PACKAGES, &hash);
        let selection = release
            .select_ordinals(&(0..PACKAGES).collect::<Vec<_>>(), None)
            .unwrap();
        let root = tempfile::tempdir().unwrap();
        let options = test_options(&root.path().join("cache"));
        let fake = CountingFake {
            archive,
            hash,
            downloads: AtomicUsize::new(0),
        };
        let hub = HubClient::with_transport(HubConfig::anonymous().unwrap(), &fake);
        let error = expect_error(acquire(
            &hub,
            release,
            selection,
            &options,
            limits,
            &HashMap::new(),
            None,
        ));
        assert!(
            format!("{error:#}").contains("selected source exceeds acquisition budget"),
            "{error:#}"
        );
        // With 16 workers, only a worker whose own settle preceded the budget
        // trip can re-admit one more package, so far fewer than every selected
        // package is downloaded.
        let downloads = fake.downloads.load(Ordering::Relaxed);
        assert!(
            downloads < PACKAGES as usize,
            "budget-exceeded prefetch must stop admitting downloads, saw {downloads}"
        );
    }

    #[test]
    fn budget_rejection_preserves_cached_archive_and_skips_download() {
        let (archive, hash) = archive_of(BTreeMap::from([
            ("task.toml", b"[task]\n".to_vec()),
            ("payload.bin", vec![0_u8; 2 * 1024 * 1024]),
        ]));
        let temp = tempfile::tempdir().unwrap();
        let root = private_cache_root(temp.path());
        let fake = RefusingFake {
            requests: AtomicUsize::new(0),
        };
        let hub = HubClient::with_transport(HubConfig::anonymous().unwrap(), &fake);
        let options = test_options(&root);
        // The compressed archive passes the bounded read; expansion exceeds
        // the byte budget.
        let limits = HarborDatasetSourceLimits {
            bytes: 64 * 1024,
            entries: 100,
        };
        let path = package_cache_path(&hub, &root, "example/big", &hash);
        std::fs::write(&path, &archive).unwrap();
        for offline in [false, true] {
            let options = CacheOptions {
                offline,
                ..options.clone()
            };
            let error = expect_error(package(&hub, "example/big", &hash, &options, limits));
            assert!(
                format!("{error:#}").contains("package expansion byte budget exceeded"),
                "{error:#}"
            );
            assert_eq!(
                std::fs::read(&path).unwrap(),
                archive,
                "a budget-rejected cached archive must be retained"
            );
            assert_eq!(
                fake.requests.load(Ordering::Relaxed),
                0,
                "a budget rejection must not trigger a re-download"
            );
        }
    }

    #[test]
    fn corrupt_cached_archive_is_replaced_by_verified_download() {
        let (archive, hash) = package_bytes();
        let temp = tempfile::tempdir().unwrap();
        let root = private_cache_root(temp.path());
        let fake = CountingFake {
            archive: archive.clone(),
            hash: hash.clone(),
            downloads: AtomicUsize::new(0),
        };
        let hub = HubClient::with_transport(HubConfig::anonymous().unwrap(), &fake);
        let options = test_options(&root);
        let limits = HarborDatasetSourceLimits {
            bytes: 1024 * 1024,
            entries: 100,
        };
        let path = package_cache_path(&hub, &root, "example/shared", &hash);
        std::fs::write(&path, b"corrupt").unwrap();
        let (_, observed) = package(&hub, "example/shared", &hash, &options, limits).unwrap();
        assert_eq!(observed, hash);
        assert_eq!(fake.downloads.load(Ordering::Relaxed), 1);
        assert_eq!(
            std::fs::read(&path).unwrap(),
            archive,
            "repair must publish the verified replacement"
        );
    }

    #[test]
    fn repair_reverification_uses_concurrent_valid_replacement() {
        let (archive, hash) = package_bytes();
        let temp = tempfile::tempdir().unwrap();
        let root = private_cache_root(temp.path());
        let path = root.join("entry.tar.gz");
        let limits = HarborDatasetSourceLimits {
            bytes: 1024 * 1024,
            entries: 100,
        };
        // A replacement that now verifies is used as-is; no re-download.
        std::fs::write(&path, &archive).unwrap();
        let (_, observed) = reverify_cached_package(&path, "example/shared", &hash, limits)
            .unwrap()
            .expect("a valid replacement must verify");
        assert_eq!(observed, hash);
        // Content that still fails verification is left for the caller to discard.
        std::fs::write(&path, b"corrupt").unwrap();
        assert!(
            reverify_cached_package(&path, "example/shared", &hash, limits)
                .unwrap()
                .is_none()
        );
        // An entry already removed by a concurrent repair is not an error.
        std::fs::remove_file(&path).unwrap();
        assert!(
            reverify_cached_package(&path, "example/shared", &hash, limits)
                .unwrap()
                .is_none()
        );
        remove_corrupt_cache_entry(&path, "example/shared").unwrap();
        // A valid replacement rejected by the budget propagates and is retained.
        let (big, big_hash) = archive_of(BTreeMap::from([
            ("task.toml", b"[task]\n".to_vec()),
            ("payload.bin", vec![0_u8; 2 * 1024 * 1024]),
        ]));
        std::fs::write(&path, &big).unwrap();
        let tight = HarborDatasetSourceLimits {
            bytes: 64 * 1024,
            entries: 100,
        };
        let error = expect_error(reverify_cached_package(
            &path,
            "example/big",
            &big_hash,
            tight,
        ));
        assert!(
            format!("{error:#}").contains("package expansion byte budget exceeded"),
            "{error:#}"
        );
        assert_eq!(std::fs::read(&path).unwrap(), big);
    }

    #[test]
    fn an_operational_unpack_failure_retains_the_valid_cached_archive() {
        // The one-shot injection flag is process-global; sibling tests also
        // unpack. Run the assertion in a fresh single-threaded child process.
        if crate::source::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(an_operational_unpack_failure_retains_the_valid_cached_archive)
            ),
            &[],
        ) {
            return;
        }
        let (archive, hash) = package_bytes();
        let temp = tempfile::tempdir().unwrap();
        let root = private_cache_root(temp.path());
        let fake = CountingFake {
            archive: archive.clone(),
            hash: hash.clone(),
            downloads: AtomicUsize::new(0),
        };
        let hub = HubClient::with_transport(HubConfig::anonymous().unwrap(), &fake);
        let options = test_options(&root);
        let limits = HarborDatasetSourceLimits {
            bytes: 1024 * 1024,
            entries: 100,
        };
        let path = package_cache_path(&hub, &root, "example/shared", &hash);
        std::fs::write(&path, &archive).unwrap();
        FORCE_OPERATIONAL_UNPACK_FAILURE.store(true, Ordering::Relaxed);
        let error = expect_error(package(&hub, "example/shared", &hash, &options, limits));
        assert!(
            format!("{error:#}").contains("local I/O error"),
            "{error:#}"
        );
        assert_eq!(
            std::fs::read(&path).unwrap(),
            archive,
            "an operational unpack failure must not evict the valid cached archive"
        );
        assert_eq!(
            fake.downloads.load(Ordering::Relaxed),
            0,
            "an operational unpack failure must not trigger a re-download"
        );
        // With the local failure cleared, the retained archive serves offline.
        let offline = CacheOptions {
            offline: true,
            ..options.clone()
        };
        let (_, observed) = package(&hub, "example/shared", &hash, &offline, limits).unwrap();
        assert_eq!(observed, hash);
        assert_eq!(fake.downloads.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn a_concurrent_repair_cannot_evict_a_valid_replacement() {
        let (archive, hash) = package_bytes();
        let temp = tempfile::tempdir().unwrap();
        let root = private_cache_root(temp.path());
        let fake = CountingFake {
            archive: archive.clone(),
            hash: hash.clone(),
            downloads: AtomicUsize::new(0),
        };
        let hub = HubClient::with_transport(HubConfig::anonymous().unwrap(), &fake);
        let options = test_options(&root);
        let limits = HarborDatasetSourceLimits {
            bytes: 1024 * 1024,
            entries: 100,
        };
        let path = package_cache_path(&hub, &root, "example/shared", &hash);
        std::fs::write(&path, b"corrupt").unwrap();
        let barrier = std::sync::Barrier::new(2);
        let results: Vec<anyhow::Result<String>> = thread::scope(|scope| {
            let handles: Vec<_> = (0..2)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        package(&hub, "example/shared", &hash, &options, limits)
                            .map(|(_, observed)| observed)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap())
                .collect()
        });
        for result in results {
            assert_eq!(result.unwrap(), hash);
        }
        assert_eq!(
            fake.downloads.load(Ordering::Relaxed),
            1,
            "the per-entry repair lock serializes repair and publication: the \
             second acquisition must adopt the first one's verified \
             replacement instead of re-downloading"
        );
        assert_eq!(
            std::fs::read(&path).unwrap(),
            archive,
            "a concurrent repair must not evict the valid replacement"
        );
    }

    #[test]
    fn prefetch_progress_delivery_is_monotonic_under_concurrency() {
        struct Recorder {
            seen: Mutex<Vec<usize>>,
        }

        impl AcquisitionProgress for Recorder {
            fn progressed(&self, completed: usize, _: usize) {
                self.seen.lock().unwrap().push(completed);
            }
        }

        let (archive, hash) = package_bytes();
        const PACKAGES: u32 = 24;
        let release = release_of_packages(PACKAGES, &hash);
        let selection = release
            .select_ordinals(&(0..PACKAGES).collect::<Vec<_>>(), None)
            .unwrap();
        let root = tempfile::tempdir().unwrap();
        let options = test_options(&root.path().join("cache"));
        let fake = CountingFake {
            archive,
            hash,
            downloads: AtomicUsize::new(0),
        };
        let hub = HubClient::with_transport(HubConfig::anonymous().unwrap(), &fake);
        let recorder = Recorder {
            seen: Mutex::new(Vec::new()),
        };
        let limits = HarborDatasetSourceLimits {
            bytes: u64::MAX,
            entries: usize::MAX,
        };
        acquire(
            &hub,
            release,
            selection,
            &options,
            limits,
            &HashMap::new(),
            Some(&recorder),
        )
        .unwrap();
        let seen = recorder.seen.lock().unwrap();
        assert!(!seen.is_empty());
        assert!(
            seen.windows(2).all(|pair| pair[0] < pair[1]),
            "progress deliveries must be strictly increasing: {seen:?}"
        );
        assert_eq!(*seen.last().unwrap(), PACKAGES as usize);
    }
}
