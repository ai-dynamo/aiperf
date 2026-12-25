// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native results-readiness and artifact publication with retained filesystem identities.
//!
//! [`PreparedResultsRoot`] is pinned before benchmark work and owns every
//! publication below it; [`SelectedPublicationState`] is one run's
//! revoke-versus-commit right for selected outputs.

use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
#[cfg(unix)]
use std::ffi::CString;
#[cfg(unix)]
use std::os::fd::{AsRawFd, FromRawFd};
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;

const READY_MARKER_NAME: &str = ".aiperf_results_ready.json";

/// Artifact integrity verification failed after a destination may have been installed.
///
/// This is fail-closed: the installed bytes or their containing root could not be
/// matched to the publication this process authorized. It is never downgraded to
/// a successful terminal.
#[derive(Debug)]
pub struct ResultsArtifactPostPublicationError {
    detail: String,
}

impl std::fmt::Display for ResultsArtifactPostPublicationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.detail)
    }
}

impl std::error::Error for ResultsArtifactPostPublicationError {}

/// The verified artifact was installed, but its directory could not be synced.
///
/// Callers may retain the already-attested terminal with an explicit degraded
/// durability diagnostic. This type never covers identity or root substitution.
#[derive(Debug)]
pub struct ResultsArtifactDurabilityError {
    detail: String,
}

impl std::fmt::Display for ResultsArtifactDurabilityError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.detail)
    }
}

impl std::error::Error for ResultsArtifactDurabilityError {}

/// The terminal facts a complete readiness marker attests.
#[derive(Clone, Copy, Debug)]
pub struct ResultsReadyAttestation<'a> {
    /// The settled outcome the marker must attest.
    pub outcome: crate::protocol::runner_v2::RunOutcomeV2,
    /// Required and non-empty for `Failed`; absent for the other outcomes.
    pub terminal_error: Option<&'a str>,
    /// Primary exporter failures, which also make the marker partial.
    pub failed_exporters: &'a [String],
}

/// Actual selected-publication lifecycle, distinct from run success or queue drain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SelectedPublicationStatus {
    Open,
    Revoked,
    Committing,
    Published,
    Failed,
    Uncertain,
    Skipped,
    Installed,
}

/// Revocation never undoes an authorized filesystem commit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PublicationAbort {
    Revoked,
    CommitAlreadyStarted,
}

/// One run's selected-artifact commit right. Abort only touches this atomic;
/// filesystem operations never hold a lock needed by the reactor's abort path.
#[derive(Debug)]
pub struct SelectedPublicationState {
    state: std::sync::atomic::AtomicU8,
    #[cfg(any(test, feature = "test-util"))]
    gate: std::sync::Mutex<Option<(PublicationTestPoint, PublicationTestGate)>>,
}

impl Default for SelectedPublicationState {
    fn default() -> Self {
        Self::new()
    }
}

impl SelectedPublicationState {
    pub fn new() -> Self {
        Self {
            state: std::sync::atomic::AtomicU8::new(SelectedPublicationStatus::Open as u8),
            #[cfg(any(test, feature = "test-util"))]
            gate: std::sync::Mutex::new(None),
        }
    }

    pub fn status(&self) -> SelectedPublicationStatus {
        use SelectedPublicationStatus::*;
        match self.state.load(std::sync::atomic::Ordering::Acquire) {
            0 => Open,
            1 => Revoked,
            2 => Committing,
            3 => Published,
            4 => Failed,
            5 => Uncertain,
            6 => Skipped,
            7 => Installed,
            _ => Uncertain,
        }
    }

    pub fn revoke(&self) -> PublicationAbort {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        match self.state.compare_exchange(
            SelectedPublicationStatus::Open as u8,
            SelectedPublicationStatus::Revoked as u8,
            AcqRel,
            Acquire,
        ) {
            Ok(_) => PublicationAbort::Revoked,
            Err(_) => match self.status() {
                SelectedPublicationStatus::Revoked
                | SelectedPublicationStatus::Failed
                | SelectedPublicationStatus::Skipped => PublicationAbort::Revoked,
                _ => PublicationAbort::CommitAlreadyStarted,
            },
        }
    }

    fn authorize_commit(&self) -> Result<()> {
        #[cfg(any(test, feature = "test-util"))]
        self.wait_for_test(PublicationTestPoint::BeforeCommit)?;
        self.state
            .compare_exchange(
                SelectedPublicationStatus::Open as u8,
                SelectedPublicationStatus::Committing as u8,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            )
            .map_err(|_| {
                anyhow::anyhow!(
                    "selected artifact publication is not authorized: {:?}",
                    self.status()
                )
            })?;
        #[cfg(any(test, feature = "test-util"))]
        self.wait_for_test(PublicationTestPoint::AfterCommit)?;
        Ok(())
    }

    fn note_installed(&self) -> Result<()> {
        self.state
            .compare_exchange(
                SelectedPublicationStatus::Committing as u8,
                SelectedPublicationStatus::Installed as u8,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            )
            .map_err(|_| {
                anyhow::anyhow!(
                    "selected publication state changed after installation; destination may exist"
                )
            })?;
        Ok(())
    }

    fn finish_attempt(&self, succeeded: bool) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        if succeeded {
            let _ = self.state.compare_exchange(
                SelectedPublicationStatus::Installed as u8,
                SelectedPublicationStatus::Published as u8,
                AcqRel,
                Acquire,
            );
            return;
        }
        let mut current = self.state.load(Acquire);
        loop {
            let next = match current {
                0 | 2 => SelectedPublicationStatus::Failed,
                7 => SelectedPublicationStatus::Uncertain,
                _ => return,
            };
            match self
                .state
                .compare_exchange_weak(current, next as u8, AcqRel, Acquire)
            {
                Ok(_) => return,
                Err(actual) => current = actual,
            }
        }
    }

    pub fn mark_panicked(&self) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let mut current = self.state.load(Acquire);
        while matches!(current, 2 | 7) {
            match self.state.compare_exchange_weak(
                current,
                SelectedPublicationStatus::Uncertain as u8,
                AcqRel,
                Acquire,
            ) {
                Ok(_) => return,
                Err(actual) => current = actual,
            }
        }
    }

    pub fn skip_empty(&self) -> Result<()> {
        self.state
            .compare_exchange(
                SelectedPublicationStatus::Open as u8,
                SelectedPublicationStatus::Skipped as u8,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            )
            .map_err(|_| {
                anyhow::anyhow!(
                    "selected empty publication is not authorized: {:?}",
                    self.status()
                )
            })?;
        Ok(())
    }

    #[cfg(any(test, feature = "test-util"))]
    #[expect(
        clippy::expect_used,
        reason = "test-util gate: a poisoned gate lock means a test thread already panicked"
    )]
    pub fn gate_for_test(
        &self,
        point: PublicationTestPoint,
    ) -> (
        tokio::sync::oneshot::Receiver<()>,
        std::sync::mpsc::Sender<()>,
    ) {
        let (entered, wait) = tokio::sync::oneshot::channel();
        let (release, receiver) = std::sync::mpsc::channel();
        *self.gate.lock().expect("test publication gate lock") = Some((
            point,
            PublicationTestGate {
                entered,
                release: receiver,
            },
        ));
        (wait, release)
    }

    #[cfg(any(test, feature = "test-util"))]
    #[expect(
        clippy::expect_used,
        reason = "test-util gate: a poisoned gate lock means a test thread already panicked"
    )]
    fn wait_for_test(&self, point: PublicationTestPoint) -> Result<()> {
        let gate = {
            let mut slot = self.gate.lock().expect("test publication gate lock");
            if slot
                .as_ref()
                .is_some_and(|(configured, _)| *configured == point)
            {
                slot.take().map(|(_, gate)| gate)
            } else {
                None
            }
        };
        if let Some(gate) = gate {
            let _ = gate.entered.send(());
            gate.release
                .recv()
                .context("test publication controller dropped")?;
        }
        Ok(())
    }
}

#[cfg(any(test, feature = "test-util"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PublicationTestPoint {
    BeforeCommit,
    AfterCommit,
}

#[cfg(any(test, feature = "test-util"))]
#[derive(Debug)]
struct PublicationTestGate {
    entered: tokio::sync::oneshot::Sender<()>,
    release: std::sync::mpsc::Receiver<()>,
}

#[cfg(test)]
static FAIL_SYNC_DIRECTORY: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
#[cfg(test)]
static TEST_MARKER_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Runtime-only canonical artifact root retained before benchmark preparation.
///
/// Authored existing aliases are resolved once. Publication never canonicalizes
/// again: it verifies the canonical target against this retained identity.
#[derive(Debug)]
pub struct PreparedResultsRoot {
    path: PathBuf,
    directory: File,
}

impl PreparedResultsRoot {
    /// Resolve the existing prefix, create missing directories, and pin the
    /// canonical target before any benchmark work. Validation must not call this.
    pub fn prepare(artifact_dir: &Path) -> Result<Self> {
        let path = resolve_existing_prefix(artifact_dir)?;
        std::fs::create_dir_all(&path)
            .context("create results artifact directory before execution")?;
        let path =
            std::fs::canonicalize(&path).context("resolve created results artifact directory")?;
        let directory = pin_directory(&path).context("prepare canonical results artifact root")?;
        Ok(Self { path, directory })
    }

    /// Duplicate the pinned directory handle without resolving the path again.
    pub fn try_clone(&self) -> Result<Self> {
        let directory = self
            .directory
            .try_clone()
            .context("clone results artifact directory handle")?;
        Ok(Self {
            path: self.path.clone(),
            directory,
        })
    }

    /// Canonical execution target shared by report and exporter writers.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Publish a finalized artifact below the prepared root without replacing
    /// an existing leaf. Unix parent traversal is descriptor-relative/no-follow;
    /// Windows retains handles but uses qualified pathname operations. Named
    /// sources detect substitution rather than preventing it, exactly as for
    /// readiness publication. Private temporary leaves are retained, never unlinked.
    pub fn publish_artifact(&self, relative: &Path, payload: &[u8]) -> Result<PathBuf> {
        let (parent, leaf) = self.artifact_parent(relative)?;
        let published = publish_payload_at(&parent, &leaf, payload, |_, _| Ok(()))?;
        let observed = pin_directory(&self.path)
            .context("results artifact root changed; artifact publication may exist")?;
        ensure!(
            same_identity(&self.directory, &observed)?,
            "results artifact root changed; artifact publication may exist"
        );
        Ok(published)
    }

    /// Atomically replace one live, advisory artifact below the prepared root.
    /// This is for a single-writer rotating snapshot, not an authoritative
    /// write-once report. Unix parent traversal and replacement are
    /// descriptor-relative/no-follow; other platforms reject replacement rather
    /// than degrading to a check-then-remove sequence.
    pub fn publish_artifact_replace(&self, relative: &Path, payload: &[u8]) -> Result<PathBuf> {
        let (parent, leaf) = self.artifact_parent(relative)?;
        let published = replace_payload_at(&parent, &leaf, payload)?;
        let observed = pin_directory(&self.path)
            .context("results artifact root changed; artifact replacement may exist")?;
        ensure!(
            same_identity(&self.directory, &observed)?,
            "results artifact root changed; artifact replacement may exist"
        );
        Ok(published)
    }

    /// Stream one artifact into a retained private inode and publish only after
    /// the producer succeeds and the inode is synced. The producer must not
    /// publish or reopen paths itself. Named initial/copy fallback leaves use the
    /// reserved selected-output scratch namespace, retaining the same identity
    /// detection and no-racy-unlink qualifications as byte-slice publication.
    pub fn publish_artifact_stream(
        &self,
        relative: &Path,
        produce: impl FnOnce(&mut dyn Write) -> Result<()>,
    ) -> Result<PathBuf> {
        let (parent, leaf) = self.artifact_parent(relative)?;
        let published = publish_stream_at(&parent, &leaf, produce, |_, _| Ok(()), None)?;
        let observed = pin_directory(&self.path)
            .context("results artifact root changed; artifact publication may exist")?;
        ensure!(
            same_identity(&self.directory, &observed)?,
            "results artifact root changed; artifact publication may exist"
        );
        Ok(published)
    }

    /// Publish selected output with one atomic revoke-versus-commit decision.
    /// Successful installation is recorded before identity/directory checks, so
    /// later failure retains uncertainty instead of pretending no effect occurred.
    pub fn publish_selected_artifact_stream(
        &self,
        relative: &Path,
        publication: &SelectedPublicationState,
        produce: impl FnOnce(&mut dyn Write) -> Result<()>,
    ) -> Result<PathBuf> {
        let result = (|| {
            ensure!(
                publication.status() == SelectedPublicationStatus::Open,
                "selected publication is not open: {:?}",
                publication.status()
            );
            let (parent, leaf) = self.artifact_parent(relative)?;
            let published =
                publish_stream_at(&parent, &leaf, produce, |_, _| Ok(()), Some(publication))?;
            let observed = pin_directory(&self.path)
                .context("results artifact root changed; artifact publication may exist")?;
            ensure!(
                same_identity(&self.directory, &observed)?,
                "results artifact root changed; artifact publication may exist"
            );
            Ok(published)
        })();
        publication.finish_attempt(result.is_ok());
        if result.is_ok() {
            ensure!(
                publication.status() == SelectedPublicationStatus::Published,
                "selected publication lacks a completed commit receipt"
            );
        }
        result
    }

    /// Create exactly the three private scratch files selected outputs use
    /// (payload and two indexes), in that order, below the verified root.
    /// Linux prefers unnamed inodes. Named fallbacks are private retained leaves,
    /// never artifact candidates or silently removed through mutable path names.
    pub fn selected_scratch_files(&self) -> Result<[File; 3]> {
        let observed = pin_directory(&self.path).context("verify selected outputs scratch root")?;
        ensure!(
            same_identity(&self.directory, &observed)?,
            "selected outputs scratch root changed"
        );
        let create = || {
            create_temporary_with_access(
                &self.directory,
                &self.path,
                OsStr::new(".aiperf_selected_outputs"),
                true,
            )
            .map(|(file, _)| file)
        };
        let files = [create()?, create()?, create()?];
        let observed = pin_directory(&self.path)
            .context("verify selected outputs scratch root after creation")?;
        ensure!(
            same_identity(&self.directory, &observed)?,
            "selected outputs scratch root changed"
        );
        Ok(files)
    }

    /// Check for an existing artifact without creating parents or reserving the
    /// leaf. Missing parents are available; publication must still use no-replace
    /// because this advisory check does not prevent namespace changes.
    pub fn ensure_artifact_available(&self, relative: &Path) -> Result<()> {
        let (components, leaf) = artifact_components(relative)?;
        let mut directory = pin_directory(&self.path)
            .context("verify prepared results artifact root before preflight")?;
        ensure!(
            same_identity(&self.directory, &directory)?,
            "results artifact root changed before artifact preflight"
        );
        let mut path = self.path.clone();
        for component in components {
            path.push(&component);
            let Some(child) = open_existing_artifact_child(&directory, &path, &component)? else {
                return Ok(());
            };
            directory = child;
        }
        ensure_artifact_leaf_absent(&directory, &path, &leaf)?;
        let observed =
            pin_directory(&path).context("verify results artifact parent after preflight")?;
        ensure!(
            same_identity(&directory, &observed)?,
            "results artifact parent changed during artifact preflight"
        );
        let observed = pin_directory(&self.path)
            .context("verify prepared results artifact root after preflight")?;
        ensure!(
            same_identity(&self.directory, &observed)?,
            "results artifact root changed during artifact preflight"
        );
        Ok(())
    }

    fn artifact_parent(&self, relative: &Path) -> Result<(Self, OsString)> {
        let (components, leaf) = artifact_components(relative)?;
        let observed = pin_directory(&self.path)
            .context("verify prepared results artifact root before publication")?;
        ensure!(
            same_identity(&self.directory, &observed)?,
            "results artifact root changed before artifact publication"
        );
        let mut parent = Self {
            path: self.path.clone(),
            directory: self
                .directory
                .try_clone()
                .context("duplicate prepared results artifact root")?,
        };
        for component in components {
            let path = parent.path.join(&component);
            let directory = open_artifact_child(&parent.directory, &path, &component)?;
            parent = Self { path, directory };
        }
        Ok((parent, leaf))
    }

    /// Remove a previous run's request checkpoint without enabling a new one.
    pub fn remove_stale_request_checkpoint(&self, relative_output: &Path) -> Result<()> {
        let filename = relative_output
            .file_name()
            .context("request checkpoint output has no filename")?;
        if std::fs::symlink_metadata(self.path.join("checkpoints"))
            .is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound)
        {
            return Ok(());
        }
        let (checkpoint_parent, checkpoint_leaf) =
            self.artifact_parent(&Path::new("checkpoints").join(filename))?;
        remove_artifact_leaf(&checkpoint_parent, &checkpoint_leaf)
    }

    /// Create the controller-local live request export and its checkpoint alias.
    pub fn expose_request_checkpoint(
        &self,
        relative_output: &Path,
        interval_ns: i64,
        now_ns: i64,
    ) -> Result<LiveRequestCheckpoint> {
        ensure!(
            interval_ns > 0,
            "request checkpoint interval must be positive"
        );
        let filename = relative_output
            .file_name()
            .context("request checkpoint output has no filename")?;
        let (output_parent, output_leaf) = self.artifact_parent(relative_output)?;
        let checkpoint_relative = Path::new("checkpoints").join(filename);
        let (checkpoint_parent, checkpoint_leaf) = self.artifact_parent(&checkpoint_relative)?;
        // Admit and create the new output before retiring the previous alias.
        // If the old output cannot be reset or a new inode cannot be created,
        // the old hard link still preserves its recoverable bytes.
        remove_artifact_leaf(&output_parent, &output_leaf)?;
        let output = create_artifact_file(&output_parent, &output_leaf)?;
        let result = (|| {
            remove_artifact_leaf(&checkpoint_parent, &checkpoint_leaf)?;
            hard_link_artifact(
                &output_parent,
                &output_leaf,
                &checkpoint_parent,
                &checkpoint_leaf,
            )?;
            verify_destination(
                &checkpoint_parent.directory,
                &output,
                checkpoint_parent.path(),
                &checkpoint_leaf,
            )?;
            let output_path = output_parent.path().join(&output_leaf);
            let checkpoint_path = checkpoint_parent.path().join(&checkpoint_leaf);
            Ok(LiveRequestCheckpoint {
                output: BufWriter::new(output),
                checkpoint_directory: Some(checkpoint_parent.directory.try_clone()?),
                checkpoint_leaf: Some(checkpoint_leaf.clone()),
                output_path,
                checkpoint_path,
                next_flush_ns: now_ns.saturating_add(interval_ns),
                interval_ns,
                row_count: 0,
                byte_length: 0,
                finished: false,
                degraded: None,
            })
        })();
        if result.is_err() {
            // Both names are cleared immediately above, so these are only
            // this attempt's partial artifacts, never preexisting user data.
            let _ = remove_artifact_leaf(&checkpoint_parent, &checkpoint_leaf);
            let _ = remove_artifact_leaf(&output_parent, &output_leaf);
        }
        result
    }

    /// Publish partial readiness, retaining sorted exporter failures/cancellation.
    /// Named-source fallbacks detect rather than prevent source substitution.
    ///
    /// A partial publication is written only when the run reached a terminal
    /// outcome: every caller publishes it either for a cancelled run or for one
    /// whose terminal verdict is `Failed`. The marker attests that outcome, with
    /// the incomplete contributors named in `terminal_error`, so a disk-only
    /// reconcile does not have to guess.
    pub fn commit_partial_ready_marker(
        &self,
        failed_exporters: &[String],
        was_cancelled: bool,
    ) -> Result<PathBuf> {
        if failed_exporters.is_empty() {
            bail!("partial-ready marker requires at least one failed exporter");
        }
        if was_cancelled {
            // `marker_attestation` drops the error for a cancellation.
            return commit_marker(self, failed_exporters, true, true, "Cancelled", None);
        }
        let mut named = failed_exporters.to_vec();
        named.sort();
        named.dedup();
        let error = format!("results incomplete: {}", named.join(", "));
        commit_marker(self, failed_exporters, false, true, "Failed", Some(&error))
    }

    /// Publish a committed cancelled report, retaining any primary export failures.
    /// This is terminal readiness, not a claim of a completed benchmark workload.
    pub fn commit_cancelled_ready_marker(&self, failed_exporters: &[String]) -> Result<PathBuf> {
        commit_marker(
            self,
            failed_exporters,
            true,
            !failed_exporters.is_empty(),
            "Cancelled",
            None,
        )
    }

    /// Publish a failed partial report whose surviving contributors are committed.
    ///
    /// A lost worker group makes the report partial even if every configured
    /// exporter succeeded. Preserve the material-loss reason independently of
    /// exporter failures so disk-only readers cannot attest a complete report.
    pub fn commit_failed_partial_ready_marker(
        &self,
        failed_exporters: &[String],
        terminal_error: &str,
    ) -> Result<PathBuf> {
        ensure!(
            !terminal_error.trim().is_empty(),
            "failed partial readiness requires a terminal error"
        );
        commit_marker(
            self,
            failed_exporters,
            false,
            true,
            "Failed",
            Some(terminal_error),
        )
    }

    /// Publish complete readiness after the authoritative report and primary local exports.
    ///
    /// The marker attests the caller's actual terminal outcome, including a
    /// committed `Failed` report. Post-link errors may leave a marker; mutable
    /// public names are never unlinked. Only [`ResultsArtifactDurabilityError`]
    /// may be degraded by a caller; identity/root failures remain fail-closed.
    pub fn commit_ready_marker(&self, attestation: ResultsReadyAttestation<'_>) -> Result<PathBuf> {
        use crate::protocol::runner_v2::RunOutcomeV2;
        let (phase, was_cancelled) = match attestation.outcome {
            RunOutcomeV2::Succeeded => {
                ensure!(
                    attestation.terminal_error.is_none() && attestation.failed_exporters.is_empty(),
                    "successful readiness cannot attest failures"
                );
                ("Succeeded", false)
            }
            RunOutcomeV2::Failed => {
                ensure!(
                    attestation
                        .terminal_error
                        .is_some_and(|error| !error.trim().is_empty()),
                    "failed readiness requires a terminal error"
                );
                ("Failed", false)
            }
            RunOutcomeV2::Cancelled => {
                ensure!(
                    attestation.terminal_error.is_none(),
                    "cancelled readiness cannot attest a terminal error"
                );
                ("Cancelled", true)
            }
        };
        commit_marker(
            self,
            attestation.failed_exporters,
            was_cancelled,
            !attestation.failed_exporters.is_empty(),
            phase,
            attestation.terminal_error,
        )
    }
}

/// Controller-local live request JSONL and its registered checkpoint alias.
pub struct LiveRequestCheckpoint {
    output: BufWriter<File>,
    checkpoint_directory: Option<File>,
    checkpoint_leaf: Option<OsString>,
    output_path: PathBuf,
    checkpoint_path: PathBuf,
    next_flush_ns: i64,
    interval_ns: i64,
    row_count: u64,
    byte_length: u64,
    finished: bool,
    degraded: Option<String>,
}

/// Final live-stream counts and original pinned filesystem identity.
#[derive(Debug)]
pub struct LiveRequestCheckpointReceipt {
    /// Top-level export path retained for final concatenation.
    pub output_path: PathBuf,
    /// Complete rows delivered by the stream.
    pub row_count: u64,
    /// Complete JSONL bytes delivered by the stream.
    pub byte_length: u64,
    /// First transport/assembly degradation; `Some` means the live rows are incomplete.
    pub degraded: Option<String>,
    original: File,
    checkpoint_parent: PreparedResultsRoot,
    checkpoint_leaf: OsString,
}

impl LiveRequestCheckpoint {
    /// Append complete JSONL rows and flush when the injected clock reaches the tick.
    pub fn append(&mut self, bytes: &[u8], rows: u64, now_ns: i64) -> Result<()> {
        ensure!(!self.finished, "request checkpoint is already closed");
        ensure!(
            !bytes.is_empty(),
            "request checkpoint chunk cannot be empty"
        );
        self.output
            .write_all(bytes)
            .context("write live request checkpoint")?;
        self.row_count = self
            .row_count
            .checked_add(rows)
            .context("request checkpoint row count overflow")?;
        self.byte_length = self
            .byte_length
            .checked_add(bytes.len() as u64)
            .context("request checkpoint byte count overflow")?;
        self.maybe_flush(now_ns)
    }

    /// Flush a quiet stream on its own cadence, not only when another row arrives.
    pub fn maybe_flush(&mut self, now_ns: i64) -> Result<()> {
        if now_ns >= self.next_flush_ns {
            self.output
                .flush()
                .context("flush live request checkpoint")?;
            self.next_flush_ns = now_ns.saturating_add(self.interval_ns);
        }
        Ok(())
    }

    /// Flush and close before the canonical final artifact writer takes over.
    pub fn finish(mut self) -> Result<LiveRequestCheckpointReceipt> {
        if let Err(error) = self.output.flush() {
            self.degraded
                .get_or_insert_with(|| format!("request checkpoint final flush failed: {error}"));
            tracing::warn!(%error, "request checkpoint final flush failed; retaining pinned recovery alias");
        }
        self.finished = true;
        if self.row_count == 0
            && let Err(error) = self.remove_empty_alias_if_original()
        {
            tracing::warn!(%error, "request checkpoint empty-alias cleanup failed");
        }
        self.receipt_snapshot()
    }

    fn remove_empty_alias_if_original(&self) -> Result<()> {
        let parent = PreparedResultsRoot {
            path: self
                .checkpoint_path
                .parent()
                .context("checkpoint parent")?
                .to_path_buf(),
            directory: self
                .checkpoint_directory
                .as_ref()
                .context("checkpoint directory remains installed until finish")?
                .try_clone()?,
        };
        let leaf = self
            .checkpoint_leaf
            .as_ref()
            .context("checkpoint leaf remains installed until finish")?;
        remove_leaf_if_original(
            &parent.directory,
            parent.path(),
            leaf,
            self.output.get_ref(),
        )
    }

    /// Preserve independent alias-retirement custody before writer close. This
    /// handle carries the original inode and pinned directories, not a claim
    /// that the stream completed or its counts were certified.
    pub fn retirement_handle(&self) -> Result<LiveRequestCheckpointReceipt> {
        self.receipt_snapshot()
    }

    fn receipt_snapshot(&self) -> Result<LiveRequestCheckpointReceipt> {
        Ok(LiveRequestCheckpointReceipt {
            output_path: self.output_path.clone(),
            row_count: self.row_count,
            byte_length: self.byte_length,
            degraded: self.degraded.clone(),
            original: self.output.get_ref().try_clone()?,
            checkpoint_parent: PreparedResultsRoot {
                path: self
                    .checkpoint_path
                    .parent()
                    .context("checkpoint parent")?
                    .to_path_buf(),
                directory: self
                    .checkpoint_directory
                    .as_ref()
                    .context("checkpoint directory remains installed until finish")?
                    .try_clone()?,
            },
            checkpoint_leaf: self
                .checkpoint_leaf
                .clone()
                .context("checkpoint leaf remains installed until finish")?,
        })
    }
}

impl LiveRequestCheckpointReceipt {
    /// Retire the live alias only after verified readiness commits. A cleanup
    /// error is reported by the caller as checkpoint-retirement degradation
    /// without changing the already-attested terminal; failed pre-commit or
    /// integrity publication leaves the alias available for recovery. Atomic
    /// publication may give canonical output a new inode; the old live alias is
    /// then stale. A failed canonical export does not block retirement.
    pub fn retire(&self) -> Result<()> {
        self.retire_inner()
    }

    fn retire_inner(&self) -> Result<()> {
        remove_leaf_if_original(
            &self.checkpoint_parent.directory,
            self.checkpoint_parent.path(),
            self.checkpoint_leaf.as_os_str(),
            &self.original,
        )
    }
}

impl Drop for LiveRequestCheckpoint {
    fn drop(&mut self) {
        if !self.finished && self.row_count == 0 {
            let _ = self.remove_empty_alias_if_original();
        }
    }
}

#[cfg(unix)]
fn remove_artifact_leaf(parent: &PreparedResultsRoot, leaf: &OsStr) -> Result<()> {
    let name = CString::new(leaf.as_bytes()).context("artifact leaf contains NUL")?;
    // SAFETY: the pinned parent and NUL-terminated single component remain live.
    let result = unsafe { libc::unlinkat(parent.directory.as_raw_fd(), name.as_ptr(), 0) };
    if result == 0 {
        return Ok(());
    }
    let error = std::io::Error::last_os_error();
    if error.kind() == std::io::ErrorKind::NotFound {
        return Ok(());
    }
    Err(error).context("remove artifact leaf")
}

#[cfg(not(unix))]
fn remove_artifact_leaf(parent: &PreparedResultsRoot, leaf: &OsStr) -> Result<()> {
    match std::fs::remove_file(parent.path().join(leaf)) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error).context("remove artifact leaf"),
    }
}

/// Remove `leaf` only while its directory entry still names the inode behind
/// `original`.
///
/// Proving identity and then unlinking by name is not atomic: an entry installed
/// between the two steps is what the `unlink` removes, so cleanup can delete
/// another writer's successor after correctly concluding the entry it inspected
/// was its own. This claims the entry first — renaming whatever currently holds
/// `leaf` onto a private, exclusively created placeholder name — and only then
/// re-opens that private name and compares identities. A match is deleted under
/// the private name, which no other writer can be using. A mismatch restores the
/// entry to `leaf` without replacing anything that arrived meanwhile.
///
/// The alias is identified first, without moving it: a foreign, unidentifiable
/// or directory entry at `leaf` is left in place and reported as it always was.
/// Only an entry that proved to be `original` is claimed, so a foreign entry
/// moves aside solely when it replaces the writer's own inside the window between
/// that proof and the claim. A claimed entry that then cannot be re-opened or
/// compared is restored the same way as a mismatch, and a directory that took the
/// alias in that window cannot be renamed onto the placeholder and stays put.
///
/// The tradeoff is deliberate: unrelated writers are not serialized behind a
/// lock. A foreign entry is instead moved aside for the duration of the identity
/// check. If a third writer takes `leaf` inside that window, the no-replace
/// restore fails closed: the entry is retained under the generated name and the
/// error reports it, rather than either replacing the third writer's entry or
/// unlinking anything unverified.
fn remove_leaf_if_original(
    directory: &File,
    path: &Path,
    leaf: &OsStr,
    original: &File,
) -> Result<()> {
    // Prove the alias is this writer's own entry before moving anything. A
    // foreign or unidentifiable entry is left exactly where it is, as a plain
    // identity check would: claiming it first and restoring afterwards could
    // strand it (restoring a hard link to another user's file is refused under
    // `fs.protected_hardlinks`). The claim below exists only to close the window
    // between this proof and the unlink.
    let current = match open_entry_no_follow(directory, path, leaf) {
        Ok(current) => current,
        Err(error) if is_not_found(&error) => return Ok(()),
        Err(error) => return Err(error.context("open artifact alias for identity check")),
    };
    if !same_identity(original, &current).context("compare artifact alias identity")? {
        return Ok(());
    }
    drop(current);
    #[cfg(test)]
    note_alias_claim(&path.join(leaf));
    // The placeholder's own exclusive creation reserves a name only this caller
    // can be holding; the claim rename below replaces that placeholder.
    let (placeholder, claimed) = create_named_temporary(directory, path, leaf)?;
    drop(placeholder);
    let claimed = claimed.context("artifact removal requires a named placeholder")?;
    let claimed = OsStr::new(&claimed);
    match claim_entry(directory, path, leaf, claimed) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            // Nothing holds the name any more; the removal goal is already met.
            discard_entry(directory, path, claimed)?;
            return Ok(());
        }
        #[cfg(unix)]
        Err(error) if error.raw_os_error() == Some(libc::ENOTDIR) => {
            // A directory cannot be renamed onto the file placeholder, so it
            // never moved: it is not this writer's file, and it stays in place
            // exactly as an identity mismatch would have left it.
            discard_entry(directory, path, claimed)?;
            return Ok(());
        }
        Err(error) => {
            let _ = discard_entry(directory, path, claimed);
            return Err(error).context("claim artifact entry for removal");
        }
    }
    let is_original = match open_entry_no_follow(directory, path, claimed)
        .context("re-open claimed artifact entry")
        .and_then(|claimed_entry| {
            same_identity(original, &claimed_entry).context("compare claimed artifact entry")
        }) {
        Ok(is_original) => is_original,
        Err(error) => {
            // The entry could not be identified, so it is not ours to delete:
            // put it back exactly as the mismatch arm does. Only when even that
            // fails does it stay under the generated name, and the error says so.
            #[cfg(test)]
            note_foreign_alias_restore(&path.join(leaf));
            return match restore_entry(directory, path, claimed, leaf) {
                Ok(()) => Err(error.context("claimed artifact entry restored to its alias")),
                Err(restore_error) => Err(error.context(format!(
                    "claimed artifact entry retained at '{}' ({restore_error:#})",
                    path.join(claimed).display(),
                ))),
            };
        }
    };
    if is_original {
        #[cfg(test)]
        note_alias_removal(&path.join(leaf));
        discard_entry(directory, path, claimed)
    } else {
        #[cfg(test)]
        note_foreign_alias_restore(&path.join(leaf));
        restore_entry(directory, path, claimed, leaf).with_context(|| {
            format!(
                "artifact entry was replaced while being claimed; retained at '{}' rather \
                 than replacing the successor now holding '{}'",
                path.join(claimed).display(),
                path.join(leaf).display(),
            )
        })
    }
}

fn is_not_found(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause
            .downcast_ref::<std::io::Error>()
            .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound)
    })
}

#[cfg(unix)]
fn claim_entry(directory: &File, _path: &Path, from: &OsStr, to: &OsStr) -> std::io::Result<()> {
    let from = CString::new(from.as_bytes())
        .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidInput, error))?;
    let to = CString::new(to.as_bytes())
        .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidInput, error))?;
    // SAFETY: both single-component names remain live beside the pinned parent;
    // renameat moves the entry itself, never a symlink target.
    if unsafe {
        libc::renameat(
            directory.as_raw_fd(),
            from.as_ptr(),
            directory.as_raw_fd(),
            to.as_ptr(),
        )
    } < 0
    {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(not(unix))]
fn claim_entry(_directory: &File, path: &Path, from: &OsStr, to: &OsStr) -> std::io::Result<()> {
    std::fs::rename(path.join(from), path.join(to))
}

#[cfg(unix)]
fn open_entry_no_follow(directory: &File, _path: &Path, name: &OsStr) -> Result<File> {
    let encoded = CString::new(name.as_bytes()).context("artifact entry name contains NUL")?;
    // SAFETY: the pinned parent and NUL-terminated single component remain live.
    let fd = unsafe {
        libc::openat(
            directory.as_raw_fd(),
            encoded.as_ptr(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK,
        )
    };
    if fd < 0 {
        return Err(std::io::Error::last_os_error()).context("open claimed artifact entry inode");
    }
    // SAFETY: successful openat returned one uniquely owned file descriptor.
    Ok(unsafe { File::from_raw_fd(fd) })
}

#[cfg(not(unix))]
fn open_entry_no_follow(_directory: &File, path: &Path, name: &OsStr) -> Result<File> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.custom_flags(0x0020_0000);
    }
    options
        .open(path.join(name))
        .context("open claimed artifact entry inode")
}

#[cfg(unix)]
fn discard_entry(directory: &File, _path: &Path, name: &OsStr) -> Result<()> {
    let encoded = CString::new(name.as_bytes()).context("artifact entry name contains NUL")?;
    // SAFETY: the pinned parent and NUL-terminated single component remain live;
    // unlinkat removes only that directory entry.
    if unsafe { libc::unlinkat(directory.as_raw_fd(), encoded.as_ptr(), 0) } < 0 {
        let error = std::io::Error::last_os_error();
        if error.kind() == std::io::ErrorKind::NotFound {
            return Ok(());
        }
        return Err(error).context("remove artifact entry");
    }
    Ok(())
}

#[cfg(not(unix))]
fn discard_entry(_directory: &File, path: &Path, name: &OsStr) -> Result<()> {
    match std::fs::remove_file(path.join(name)) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error).context("remove artifact entry"),
    }
}

#[cfg(unix)]
fn restore_entry(directory: &File, path: &Path, from: &OsStr, to: &OsStr) -> Result<()> {
    let encoded_from = CString::new(from.as_bytes()).context("artifact entry name contains NUL")?;
    let encoded_to = CString::new(to.as_bytes()).context("artifact entry name contains NUL")?;
    // `linkat` creates the second name only when it is free, so a successor that
    // arrived while the entry was claimed is never replaced.
    // SAFETY: both single-component names remain live beside the pinned parent.
    if unsafe {
        libc::linkat(
            directory.as_raw_fd(),
            encoded_from.as_ptr(),
            directory.as_raw_fd(),
            encoded_to.as_ptr(),
            0,
        )
    } < 0
    {
        return Err(std::io::Error::last_os_error())
            .context("restore artifact entry without replacing a successor");
    }
    discard_entry(directory, path, from)
}

#[cfg(not(unix))]
fn restore_entry(directory: &File, path: &Path, from: &OsStr, to: &OsStr) -> Result<()> {
    std::fs::hard_link(path.join(from), path.join(to))
        .context("restore artifact entry without replacing a successor")?;
    discard_entry(directory, path, from)
}

#[cfg(unix)]
fn create_artifact_file(parent: &PreparedResultsRoot, leaf: &OsStr) -> Result<File> {
    let name = CString::new(leaf.as_bytes()).context("artifact leaf contains NUL")?;
    // SAFETY: the pinned parent and NUL-terminated single component remain live.
    let fd = unsafe {
        libc::openat(
            parent.directory.as_raw_fd(),
            name.as_ptr(),
            libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            0o600,
        )
    };
    if fd < 0 {
        return Err(std::io::Error::last_os_error()).context("create live request export");
    }
    // SAFETY: successful openat returned one uniquely owned file descriptor.
    Ok(unsafe { File::from_raw_fd(fd) })
}

#[cfg(not(unix))]
fn create_artifact_file(parent: &PreparedResultsRoot, leaf: &OsStr) -> Result<File> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.custom_flags(0x0020_0000);
    }
    options
        .open(parent.path().join(leaf))
        .context("create live request export")
}

#[cfg(unix)]
fn hard_link_artifact(
    output_parent: &PreparedResultsRoot,
    output_leaf: &OsStr,
    checkpoint_parent: &PreparedResultsRoot,
    checkpoint_leaf: &OsStr,
) -> Result<()> {
    let output = CString::new(output_leaf.as_bytes()).context("artifact leaf contains NUL")?;
    let checkpoint =
        CString::new(checkpoint_leaf.as_bytes()).context("artifact leaf contains NUL")?;
    // SAFETY: both pinned parents and encoded single-component names remain live.
    let result = unsafe {
        libc::linkat(
            output_parent.directory.as_raw_fd(),
            output.as_ptr(),
            checkpoint_parent.directory.as_raw_fd(),
            checkpoint.as_ptr(),
            0,
        )
    };
    if result == 0 {
        return Ok(());
    }
    Err(std::io::Error::last_os_error()).context("link live request checkpoint")
}

#[cfg(not(unix))]
fn hard_link_artifact(
    output_parent: &PreparedResultsRoot,
    output_leaf: &OsStr,
    checkpoint_parent: &PreparedResultsRoot,
    checkpoint_leaf: &OsStr,
) -> Result<()> {
    std::fs::hard_link(
        output_parent.path().join(output_leaf),
        checkpoint_parent.path().join(checkpoint_leaf),
    )
    .context("link live request checkpoint")
}

fn artifact_components(relative: &Path) -> Result<(Vec<OsString>, OsString)> {
    let mut components = relative
        .components()
        .map(|component| match component {
            std::path::Component::Normal(name) => Ok(name.to_os_string()),
            _ => bail!("results artifact path must contain only normal relative components"),
        })
        .collect::<Result<Vec<_>>>()?;
    let leaf = components
        .pop()
        .context("results artifact path cannot be empty")?;
    ensure!(
        !leaf.to_str().is_some_and(|name| {
            name.starts_with(".aiperf_selected_outputs.") && name.ends_with(".tmp")
        }),
        "results artifact target uses the reserved selected outputs scratch namespace"
    );
    Ok((components, leaf))
}

#[cfg(unix)]
fn open_existing_artifact_child(
    parent: &File,
    _path: &Path,
    component: &OsStr,
) -> Result<Option<File>> {
    let name = CString::new(component.as_bytes()).context("artifact component contains NUL")?;
    // SAFETY: the retained parent and NUL-terminated single component remain live.
    let fd = unsafe {
        libc::openat(
            parent.as_raw_fd(),
            name.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        let error = std::io::Error::last_os_error();
        if error.kind() == std::io::ErrorKind::NotFound {
            return Ok(None);
        }
        return Err(error).context("opening existing artifact directory component");
    }
    // SAFETY: successful openat returned one uniquely owned directory descriptor.
    Ok(Some(unsafe { File::from_raw_fd(fd) }))
}

#[cfg(not(unix))]
fn open_existing_artifact_child(
    _parent: &File,
    path: &Path,
    _component: &OsStr,
) -> Result<Option<File>> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => pin_directory(path).map(Some),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error).context("inspect existing artifact directory component"),
    }
}

#[cfg(unix)]
fn ensure_artifact_leaf_absent(parent: &File, _path: &Path, leaf: &OsStr) -> Result<()> {
    let leaf = CString::new(leaf.as_bytes()).context("artifact leaf contains NUL")?;
    let mut metadata = std::mem::MaybeUninit::<libc::stat>::uninit();
    // SAFETY: the retained parent, encoded leaf, and writable stat buffer are live.
    // No leaf is opened, followed, or read, including symlinks and special files.
    let result = unsafe {
        libc::fstatat(
            parent.as_raw_fd(),
            leaf.as_ptr(),
            metadata.as_mut_ptr(),
            libc::AT_SYMLINK_NOFOLLOW,
        )
    };
    if result == 0 {
        return Err(std::io::Error::from(std::io::ErrorKind::AlreadyExists))
            .context("results artifact leaf already exists");
    }
    let error = std::io::Error::last_os_error();
    if error.kind() == std::io::ErrorKind::NotFound {
        return Ok(());
    }
    Err(error).context("inspect results artifact leaf without following links")
}

#[cfg(not(unix))]
fn ensure_artifact_leaf_absent(_parent: &File, path: &Path, leaf: &OsStr) -> Result<()> {
    match std::fs::symlink_metadata(path.join(leaf)) {
        Ok(_) => Err(std::io::Error::from(std::io::ErrorKind::AlreadyExists))
            .context("results artifact leaf already exists"),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error).context("inspect results artifact leaf without following links"),
    }
}

#[cfg(unix)]
fn open_artifact_child(parent: &File, _path: &Path, component: &OsStr) -> Result<File> {
    let name = CString::new(component.as_bytes()).context("artifact component contains NUL")?;
    let flags = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
    // SAFETY: the pinned parent and NUL-terminated single component remain live.
    let open = || unsafe { libc::openat(parent.as_raw_fd(), name.as_ptr(), flags) };
    let mut fd = open();
    if fd < 0 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::NotFound {
        // SAFETY: the same retained parent and validated component are used.
        if unsafe { libc::mkdirat(parent.as_raw_fd(), name.as_ptr(), 0o700) } != 0
            && std::io::Error::last_os_error().kind() != std::io::ErrorKind::AlreadyExists
        {
            return Err(std::io::Error::last_os_error())
                .context("create artifact directory component");
        }
        sync_directory(parent).context("sync artifact parent after creating directory")?;
        fd = open();
    }
    if fd < 0 {
        return Err(std::io::Error::last_os_error())
            .context("opening artifact directory component");
    }
    // SAFETY: successful openat returned one uniquely owned directory descriptor.
    Ok(unsafe { File::from_raw_fd(fd) })
}

#[cfg(not(unix))]
fn open_artifact_child(_parent: &File, path: &Path, _component: &OsStr) -> Result<File> {
    // Windows retains directory identities, but these operations still resolve
    // ambient paths. Exclusive file creation/linking never truncates a blocker;
    // reparse/identity checks detect rather than prevent namespace substitution.
    match std::fs::create_dir(path) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(error) => return Err(error).context("create artifact directory component"),
    }
    pin_directory(path)
}

fn resolve_existing_prefix(path: &Path) -> Result<PathBuf> {
    let mut prefix =
        std::path::absolute(path).context("resolve absolute results artifact directory")?;
    let mut suffix = Vec::new();
    loop {
        match std::fs::canonicalize(&prefix) {
            Ok(mut canonical) => {
                for component in suffix.iter().rev() {
                    canonical.push(component);
                }
                return Ok(canonical);
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                // A dangling authored link is not a missing directory to create.
                if std::fs::symlink_metadata(&prefix).is_ok() {
                    return Err(error).context("resolve existing results artifact alias");
                }
                let component = prefix
                    .components()
                    .next_back()
                    .context("missing existing results artifact prefix")?;
                suffix.push(component.as_os_str().to_os_string());
                ensure!(prefix.pop(), "missing existing results artifact prefix");
            }
            Err(error) => return Err(error).context("resolve existing results artifact prefix"),
        }
    }
}

/// Longest ready-marker terminal error kept verbatim, in characters.
pub const MAX_TERMINAL_ERROR_CHARS: usize = 65_536;
/// Characters a truncated terminal error keeps before its length suffix.
pub const TERMINAL_ERROR_KEPT_CHARS: usize = 4_096;

/// Bound retained terminal diagnostics by Unicode scalar count, not bytes.
pub fn bound_terminal_error(error: &str) -> std::borrow::Cow<'_, str> {
    let length = error.chars().count();
    if length > MAX_TERMINAL_ERROR_CHARS {
        let kept: String = error.chars().take(TERMINAL_ERROR_KEPT_CHARS).collect();
        std::borrow::Cow::Owned(format!("{kept} [truncated from {length} characters]"))
    } else {
        std::borrow::Cow::Borrowed(error)
    }
}

fn commit_marker(
    root: &PreparedResultsRoot,
    failed_exporters: &[String],
    was_cancelled: bool,
    is_partial: bool,
    terminal_phase: &str,
    terminal_error: Option<&str>,
) -> Result<PathBuf> {
    let mut failed_exporters = failed_exporters.to_vec();
    failed_exporters.sort();
    failed_exporters.dedup();
    // Reference key order: `ready, was_cancelled, partial, terminal_phase,
    // terminal_error`, then `failed_exporters` only when an exporter failed.
    // The terminal fields come from the caller's actual outcome at the point it
    // writes readiness; a marker that omitted them left the runs index unable
    // to attest anything but cancellation, so every ordinary success
    // reconciled to `Unknown`.
    let mut marker = serde_json::Map::new();
    marker.insert("ready".to_owned(), serde_json::Value::Bool(true));
    marker.insert(
        "was_cancelled".to_owned(),
        serde_json::Value::Bool(was_cancelled),
    );
    marker.insert("partial".to_owned(), serde_json::Value::Bool(is_partial));
    marker.insert(
        "terminal_phase".to_owned(),
        serde_json::Value::String(terminal_phase.to_owned()),
    );
    if let Some(error) = terminal_error {
        marker.insert(
            "terminal_error".to_owned(),
            serde_json::Value::String(bound_terminal_error(error).into_owned()),
        );
    }
    if !failed_exporters.is_empty() {
        marker.insert(
            "failed_exporters".to_owned(),
            serde_json::json!(failed_exporters),
        );
    }
    let payload = serde_json::to_vec(&marker).context("serialize results-ready marker")?;
    publish_payload(root, &payload, |_, _| Ok(()))
}

fn publish_payload(
    root: &PreparedResultsRoot,
    payload: &[u8],
    before_publish: impl FnOnce(&File, &File) -> Result<()>,
) -> Result<PathBuf> {
    publish_payload_at(root, OsStr::new(READY_MARKER_NAME), payload, before_publish)
}

fn publish_payload_at(
    root: &PreparedResultsRoot,
    leaf: &OsStr,
    payload: &[u8],
    before_publish: impl FnOnce(&File, &File) -> Result<()>,
) -> Result<PathBuf> {
    let artifact_dir = root.path();
    let directory = &root.directory;
    let (mut file, temporary_name) = create_temporary(directory, artifact_dir, leaf)?;
    file.write_all(payload).context("write results artifact")?;
    file.sync_all().context("sync results artifact")?;
    publish_synced_file(
        root,
        leaf,
        &file,
        temporary_name.as_deref(),
        || {
            let (mut named, name) = create_named_temporary(directory, artifact_dir, leaf)?;
            named
                .write_all(payload)
                .context("write fallback results artifact")?;
            Ok((named, name.context("missing fallback artifact name")?))
        },
        before_publish,
        None,
    )
}

fn replace_payload_at(root: &PreparedResultsRoot, leaf: &OsStr, payload: &[u8]) -> Result<PathBuf> {
    #[cfg(not(unix))]
    let _ = (root, leaf, payload);
    #[cfg(not(unix))]
    bail!("rotating artifact replacement requires Unix descriptor-relative rename");
    #[cfg(unix)]
    {
        let artifact_dir = root.path();
        let directory = &root.directory;
        let (mut file, temporary_name) = create_named_temporary(directory, artifact_dir, leaf)?;
        let result = (|| {
            file.write_all(payload)
                .context("write rotating results artifact")?;
            file.sync_all().context("sync rotating results artifact")?;
            let temporary_name = temporary_name
                .as_deref()
                .context("rotating artifact requires a named temporary")?;
            replace_named(directory, artifact_dir, temporary_name, leaf)?;
            verify_destination(directory, &file, artifact_dir, leaf)
                .context("rotating results artifact identity mismatch; destination may exist")?;
            let observed_root = pin_directory(artifact_dir)
                .context("results artifact root changed; replacement may exist in pinned root")?;
            ensure!(
                same_identity(directory, &observed_root)?,
                "results artifact root changed; replacement may exist in pinned root"
            );
            sync_directory(directory).context(
                "sync results artifact directory; replacement may exist, durability unknown",
            )?;
            Ok(artifact_dir.join(leaf))
        })();
        // The temporary is a generated name this writer created exclusively, so
        // no identity claim is needed, and removing it must not allocate (it has
        // to succeed on a full disk, which is when this path usually runs).
        if result.is_err()
            && let Some(name) = temporary_name.as_deref()
            && let Err(error) = discard_entry(directory, artifact_dir, OsStr::new(name))
        {
            tracing::warn!(%error, "Failed to remove rotating results artifact temporary");
        }
        result
    }
}

#[cfg(unix)]
fn replace_named(directory: &File, _path: &Path, temporary: &str, leaf: &OsStr) -> Result<()> {
    let name = CString::new(temporary)?;
    let destination = CString::new(leaf.as_bytes()).context("artifact leaf contains NUL")?;
    // SAFETY: both single-component names remain live beside the pinned parent.
    // renameat replaces the destination entry itself, never a symlink target.
    let result = unsafe {
        libc::renameat(
            directory.as_raw_fd(),
            name.as_ptr(),
            directory.as_raw_fd(),
            destination.as_ptr(),
        )
    };
    if result < 0 {
        Err(std::io::Error::last_os_error()).context("results artifact atomic replacement")
    } else {
        Ok(())
    }
}

fn publish_stream_at(
    root: &PreparedResultsRoot,
    leaf: &OsStr,
    produce: impl FnOnce(&mut dyn Write) -> Result<()>,
    before_publish: impl FnOnce(&File, &File) -> Result<()>,
    publication: Option<&SelectedPublicationState>,
) -> Result<PathBuf> {
    let (mut file, temporary_name) = create_temporary_with_access(
        &root.directory,
        root.path(),
        OsStr::new(".aiperf_selected_outputs"),
        true,
    )?;
    produce(&mut file).context("write streamed results artifact")?;
    #[cfg(test)]
    ensure!(
        !FAIL_STREAM_SYNC.with(std::cell::Cell::get),
        "injected streamed artifact sync failure"
    );
    file.sync_all().context("sync results artifact")?;
    publish_synced_file(
        root,
        leaf,
        &file,
        temporary_name.as_deref(),
        || create_streamed_fallback(root, &file),
        before_publish,
        publication,
    )
}

#[cfg(test)]
thread_local! {
    static FAIL_STREAM_SYNC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Runs between proving a checkpoint alias is this writer's own entry and
    /// removing it, so a test can install a successor in exactly that window.
    static BEFORE_ALIAS_REMOVAL: std::cell::Cell<Option<fn(&Path)>> = const { std::cell::Cell::new(None) };
    /// Runs after the alias proves to be this writer's own entry and before it is
    /// claimed, so a test can swap a foreign entry in during that window.
    static BEFORE_ALIAS_CLAIM: std::cell::Cell<Option<fn(&Path)>> = const { std::cell::Cell::new(None) };
    /// Runs after a claimed entry proves foreign or unidentifiable and before its
    /// no-replace restore; it never runs for an entry that was never claimed.
    static BEFORE_FOREIGN_ALIAS_RESTORE: std::cell::Cell<Option<fn(&Path)>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn set_before_alias_removal(hook: Option<fn(&Path)>) {
    BEFORE_ALIAS_REMOVAL.with(|slot| slot.set(hook));
}

#[cfg(all(test, unix))]
fn set_before_alias_claim(hook: Option<fn(&Path)>) {
    BEFORE_ALIAS_CLAIM.with(|slot| slot.set(hook));
}

#[cfg(test)]
fn note_alias_claim(path: &Path) {
    BEFORE_ALIAS_CLAIM.with(|slot| {
        if let Some(hook) = slot.get() {
            hook(path);
        }
    });
}

#[cfg(all(test, unix))]
fn set_before_foreign_alias_restore(hook: Option<fn(&Path)>) {
    BEFORE_FOREIGN_ALIAS_RESTORE.with(|slot| slot.set(hook));
}

#[cfg(test)]
fn note_foreign_alias_restore(path: &Path) {
    BEFORE_FOREIGN_ALIAS_RESTORE.with(|slot| {
        if let Some(hook) = slot.get() {
            hook(path);
        }
    });
}

#[cfg(test)]
fn note_alias_removal(path: &Path) {
    BEFORE_ALIAS_REMOVAL.with(|slot| {
        if let Some(hook) = slot.get() {
            hook(path);
        }
    });
}

#[cfg(test)]
#[path = "results_root/selected_outputs_tests.rs"]
mod selected_outputs_tests;

fn publish_synced_file(
    root: &PreparedResultsRoot,
    leaf: &OsStr,
    file: &File,
    temporary_name: Option<&str>,
    fallback: impl FnOnce() -> Result<(File, String)>,
    before_publish: impl FnOnce(&File, &File) -> Result<()>,
    publication: Option<&SelectedPublicationState>,
) -> Result<PathBuf> {
    let artifact_dir = root.path();
    let directory = &root.directory;
    before_publish(directory, file)?;
    if let Some(publication) = publication {
        publication.authorize_commit()?;
    }
    let fallback_source = publish_no_replace(
        directory,
        file,
        artifact_dir,
        temporary_name,
        fallback,
        leaf,
    )
    .context("install results artifact")?;
    let published = (|| {
        if let Some(publication) = publication {
            publication.note_installed()?;
        }
        // Descriptor publication prevents source substitution; named publication
        // detects it. Neither path removes a foreign destination after an error.
        verify_destination(
            directory,
            fallback_source.as_ref().unwrap_or(file),
            artifact_dir,
            leaf,
        )
        .context("results artifact publication identity mismatch; destination may exist")?;
        let observed_root = pin_directory(artifact_dir)
            .context("results artifact root changed; publication may exist in pinned root")?;
        ensure!(
            same_identity(directory, &observed_root)?,
            "results artifact root changed; publication may exist in pinned root"
        );
        sync_directory(directory).map_err(|error| ResultsArtifactDurabilityError {
            detail: format!(
                "sync results artifact directory; publication may exist, durability unknown: {error:#}"
            ),
        })?;
        // An unnamed Linux inode needs no cleanup. On pathname-link platforms the
        // exclusively created `<pid>-<ordinal>` temporary leaf is retained:
        // check-then-unlink is itself racy and could delete a replacement owned by
        // another local actor. The name is predictable, so creation is the
        // control: `O_EXCL|O_NOFOLLOW` skips a pre-created name instead of
        // adopting it. Alias cleanup follows the same preservation rule when a
        // claimed foreign entry cannot be restored because a successor took its
        // leaf: it stays under the generated name in this artifact directory,
        // the error names both paths, one entry accumulates per occurrence, and
        // no automatic reaper removes it. This preserves another writer's data;
        // it is not residue that AIPerf can safely sweep.
        Ok(artifact_dir.join(leaf))
    })();
    published.map_err(|error| {
        if error
            .downcast_ref::<ResultsArtifactDurabilityError>()
            .is_some()
        {
            error
        } else {
            ResultsArtifactPostPublicationError {
                detail: format!("{error:#}"),
            }
            .into()
        }
    })
}

fn create_streamed_fallback(root: &PreparedResultsRoot, source: &File) -> Result<(File, String)> {
    let (mut named, name) = create_named_temporary(
        &root.directory,
        root.path(),
        OsStr::new(".aiperf_selected_outputs"),
    )?;
    copy_retained_payload(source, &mut named)?;
    Ok((named, name.context("missing fallback artifact name")?))
}

fn copy_retained_payload(source: &File, destination: &mut File) -> Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    let retained_length = source
        .metadata()
        .context("inspect streamed results artifact")?
        .len();
    let mut source = source;
    source
        .seek(SeekFrom::Start(0))
        .context("rewind streamed results artifact")?;
    let mut remaining = retained_length;
    let mut buffer = [0; 64 * 1024];
    while remaining != 0 {
        let count = usize::try_from(remaining.min(buffer.len() as u64))
            .context("streamed results copy length overflow")?;
        source
            .read_exact(&mut buffer[..count])
            .context("read streamed results artifact")?;
        destination
            .write_all(&buffer[..count])
            .context("write fallback results artifact")?;
        remaining = remaining
            .checked_sub(count as u64)
            .context("streamed results copy range underflow")?;
    }
    ensure!(
        source.metadata()?.len() == retained_length,
        "streamed results artifact length changed"
    );
    Ok(())
}

#[cfg(unix)]
fn pin_directory(path: &Path) -> Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    #[cfg(target_os = "linux")]
    let flags = libc::O_PATH | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
    #[cfg(not(target_os = "linux"))]
    let flags = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
    let mut directory = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(flags)
        .open("/")
        .context("open filesystem root for results artifact directory")?;
    for component in std::path::absolute(path)?.components() {
        let name = match component {
            std::path::Component::RootDir | std::path::Component::CurDir => continue,
            std::path::Component::Normal(name) => name,
            std::path::Component::ParentDir => std::ffi::OsStr::new(".."),
            _ => bail!("unsupported results artifact directory component"),
        };
        let name =
            CString::new(name.as_bytes()).context("results artifact component contains NUL")?;
        // SAFETY: directory is live and name is one NUL-terminated component.
        let fd = unsafe { libc::openat(directory.as_raw_fd(), name.as_ptr(), flags) };
        if fd < 0 {
            return Err(std::io::Error::last_os_error())
                .context("pin results artifact directory without following links");
        }
        // SAFETY: successful openat returned a uniquely owned descriptor.
        directory = unsafe { File::from_raw_fd(fd) };
    }
    #[cfg(target_os = "linux")]
    {
        // O_PATH needs only search permission on intermediate ancestors. The
        // actual output root needs a readable descriptor for directory fsync.
        // SAFETY: the retained directory is live and the literal names itself.
        let fd = unsafe {
            libc::openat(
                directory.as_raw_fd(),
                c".".as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(std::io::Error::last_os_error())
                .context("open results artifact root for sync");
        }
        // SAFETY: successful openat returned a uniquely owned descriptor.
        directory = unsafe { File::from_raw_fd(fd) };
    }
    Ok(directory)
}

#[cfg(windows)]
fn pin_directory(path: &Path) -> Result<File> {
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
    ensure!(
        crate::fsio::path::first_symlink_component(path).is_none(),
        "results artifact root contains a reparse point"
    );
    let directory = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(0x0200_0000 | 0x0020_0000) // BACKUP_SEMANTICS | OPEN_REPARSE_POINT
        .open(path)
        .context("retain results artifact root handle")?;
    let metadata = directory.metadata()?;
    ensure!(
        metadata.is_dir() && metadata.file_attributes() & 0x400 == 0,
        "results artifact root is not a plain directory"
    );
    Ok(directory)
}

#[cfg(not(any(unix, windows)))]
fn pin_directory(_path: &Path) -> Result<File> {
    bail!("results artifact identity verification is unsupported on this platform")
}

fn create_temporary(directory: &File, path: &Path, leaf: &OsStr) -> Result<(File, Option<String>)> {
    create_temporary_with_access(directory, path, leaf, false)
}

#[cfg(target_os = "linux")]
fn create_temporary_with_access(
    directory: &File,
    path: &Path,
    leaf: &OsStr,
    readable: bool,
) -> Result<(File, Option<String>)> {
    // Prefer an unnamed inode. Filesystems without tmpfile support use the
    // explicitly qualified named-source identity detector, not blanket refusal.
    let fd = marker_syscall(0, || unsafe {
        libc::openat(
            directory.as_raw_fd(),
            c".".as_ptr(),
            (if readable {
                libc::O_RDWR
            } else {
                libc::O_WRONLY
            }) | libc::O_TMPFILE
                | libc::O_CLOEXEC,
            0o600,
        )
    });
    let fd = match fd {
        Ok(fd) => fd,
        Err(error)
            if matches!(
                error.raw_os_error(),
                Some(libc::EOPNOTSUPP | libc::EISDIR | libc::EINVAL | libc::ENOSYS)
            ) =>
        {
            tracing::warn!(error = %error, "results publication uses named-source identity detection, not substitution prevention");
            return create_named_temporary_with_access(directory, path, leaf, readable);
        }
        Err(error) => {
            return Err(error).context("create unnamed results artifact inode with O_TMPFILE");
        }
    };
    // SAFETY: successful openat returned one uniquely owned descriptor.
    Ok((unsafe { File::from_raw_fd(fd) }, None))
}

#[cfg(not(target_os = "linux"))]
fn create_temporary_with_access(
    directory: &File,
    path: &Path,
    leaf: &OsStr,
    readable: bool,
) -> Result<(File, Option<String>)> {
    create_named_temporary_with_access(directory, path, leaf, readable)
}

fn create_named_temporary(
    directory: &File,
    path: &Path,
    leaf: &OsStr,
) -> Result<(File, Option<String>)> {
    create_named_temporary_with_access(directory, path, leaf, false)
}

fn create_named_temporary_with_access(
    directory: &File,
    path: &Path,
    leaf: &OsStr,
    readable: bool,
) -> Result<(File, Option<String>)> {
    let stem = if leaf == OsStr::new(READY_MARKER_NAME) {
        READY_MARKER_NAME
    } else if leaf == OsStr::new(".aiperf_selected_outputs") {
        "aiperf_selected_outputs"
    } else {
        "aiperf_artifact"
    };
    // The exclusive create below is the collision check: a name another
    // writer (or a crashed one) holds returns EEXIST and advances the ordinal.
    let (name, file) = crate::fsio::staging_name::create_staged(stem, |name| {
        #[cfg(unix)]
        {
            let encoded = CString::new(name)
                .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidInput, error))?;
            // SAFETY: directory and encoded name remain live; create is exclusive.
            let fd = unsafe {
                libc::openat(
                    directory.as_raw_fd(),
                    encoded.as_ptr(),
                    (if readable {
                        libc::O_RDWR
                    } else {
                        libc::O_WRONLY
                    }) | libc::O_CREAT
                        | libc::O_EXCL
                        | libc::O_NOFOLLOW
                        | libc::O_CLOEXEC,
                    0o600,
                )
            };
            if fd < 0 {
                return Err(std::io::Error::last_os_error());
            }
            // SAFETY: successful openat returned one uniquely owned descriptor.
            Ok(unsafe { File::from_raw_fd(fd) })
        }
        #[cfg(not(unix))]
        {
            let mut options = std::fs::OpenOptions::new();
            options.read(readable).write(true).create_new(true);
            #[cfg(windows)]
            {
                use std::os::windows::fs::OpenOptionsExt;
                options.custom_flags(0x0020_0000);
            }
            options.open(path.join(name))
        }
    })
    .context("create results artifact temporary inode")?;
    let _ = (directory, path);
    Ok((file, Some(name)))
}

#[cfg(all(test, target_os = "linux"))]
thread_local! {
    static INJECT_ERRNOS: std::cell::Cell<[i32; 3]> = const { std::cell::Cell::new([0; 3]) };
}

#[cfg(target_os = "linux")]
fn marker_syscall(stage: usize, call: impl FnOnce() -> i32) -> std::io::Result<i32> {
    #[cfg(test)]
    {
        let errno = INJECT_ERRNOS.with(|errors| errors.get()[stage]);
        if errno != 0 {
            return Err(std::io::Error::from_raw_os_error(errno));
        }
    }
    let _ = stage;
    let result = call();
    if result < 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(result)
    }
}

fn publish_no_replace(
    directory: &File,
    file: &File,
    path: &Path,
    temporary: Option<&str>,
    payload: impl FnOnce() -> Result<(File, String)>,
    leaf: &OsStr,
) -> Result<Option<File>> {
    if let Some(name) = temporary {
        publish_named(directory, path, name, leaf)?;
        return Ok(None);
    }
    #[cfg(target_os = "linux")]
    {
        let destination = CString::new(leaf.as_bytes()).context("artifact leaf contains NUL")?;
        // SAFETY: the retained inode and pinned directory are live. Neither
        // descriptor link resolves an attacker-writable temporary source name.
        match marker_syscall(1, || unsafe {
            libc::linkat(
                file.as_raw_fd(),
                c"".as_ptr(),
                directory.as_raw_fd(),
                destination.as_ptr(),
                libc::AT_EMPTY_PATH,
            )
        }) {
            Ok(_) => return Ok(None),
            Err(error) if matches!(error.raw_os_error(), Some(libc::ENOENT | libc::EPERM)) => {}
            Err(error) => return Err(error).context("results artifact no-replace publication"),
        }
        let proc_source = CString::new(format!("/proc/self/fd/{}", file.as_raw_fd()))?;
        // O_TMPFILE deliberately omits O_EXCL, allowing this documented
        // unprivileged link of the same retained inode on pre-6.10 kernels.
        match marker_syscall(2, || unsafe {
            libc::linkat(
                libc::AT_FDCWD,
                proc_source.as_ptr(),
                directory.as_raw_fd(),
                destination.as_ptr(),
                libc::AT_SYMLINK_FOLLOW,
            )
        }) {
            Ok(_) => return Ok(None),
            Err(error)
                if matches!(
                    error.raw_os_error(),
                    Some(
                        libc::ENOENT
                            | libc::ENOTDIR
                            | libc::EACCES
                            | libc::EPERM
                            | libc::EOPNOTSUPP
                            | libc::ENOSYS
                    )
                ) =>
            {
                tracing::warn!(error = %error, "results publication uses named-source identity detection, not substitution prevention");
            }
            Err(error) => {
                return Err(error).context("results artifact procfd no-replace publication");
            }
        }
        let (named, name) = payload()?;
        named.sync_all().context("sync fallback results artifact")?;
        publish_named(directory, path, &name, leaf)?;
        Ok(Some(named))
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, payload);
        bail!("missing temporary artifact name")
    }
}

fn publish_named(directory: &File, path: &Path, temporary: &str, leaf: &OsStr) -> Result<()> {
    #[cfg(unix)]
    let result = {
        let name = CString::new(temporary)?;
        let destination = CString::new(leaf.as_bytes()).context("artifact leaf contains NUL")?;
        // SAFETY: live pinned directory and single-component names. No replacement;
        // a same-privilege source substitution is detected by the inode check.
        let result = unsafe {
            libc::linkat(
                directory.as_raw_fd(),
                name.as_ptr(),
                directory.as_raw_fd(),
                destination.as_ptr(),
                0,
            )
        };
        if result < 0 {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(())
        }
    };
    #[cfg(not(unix))]
    let result = std::fs::hard_link(path.join(temporary), path.join(leaf));
    let _ = (directory, path);
    result.context("results artifact no-replace publication")
}

fn verify_destination(directory: &File, source: &File, path: &Path, leaf: &OsStr) -> Result<()> {
    #[cfg(unix)]
    let destination = {
        let destination = CString::new(leaf.as_bytes()).context("artifact leaf contains NUL")?;
        // SAFETY: the directory descriptor remains live; the validated name is a
        // NUL-terminated leaf. O_NONBLOCK avoids blocking on a hostile FIFO.
        let fd = unsafe {
            libc::openat(
                directory.as_raw_fd(),
                destination.as_ptr(),
                libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK,
            )
        };
        if fd < 0 {
            return Err(std::io::Error::last_os_error())
                .context("open published results artifact inode");
        }
        // SAFETY: successful openat returned one uniquely owned descriptor.
        unsafe { File::from_raw_fd(fd) }
    };
    #[cfg(not(unix))]
    let destination = {
        let mut options = std::fs::OpenOptions::new();
        options.read(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            options.custom_flags(0x0020_0000);
        }
        options
            .open(path.join(leaf))
            .context("open published results artifact inode")?
    };
    let _ = (directory, path);
    ensure!(
        destination.metadata()?.is_file() && same_identity(source, &destination)?,
        "published results artifact inode differs from synced source"
    );
    Ok(())
}

#[cfg(unix)]
pub(crate) fn same_identity(left: &File, right: &File) -> Result<bool> {
    use std::os::unix::fs::MetadataExt;
    let left = left.metadata()?;
    let right = right.metadata()?;
    Ok(left.dev() == right.dev() && left.ino() == right.ino())
}

#[cfg(windows)]
pub(crate) fn same_identity(left: &File, right: &File) -> Result<bool> {
    use std::ffi::c_void;
    use std::os::windows::io::{AsRawHandle, RawHandle};
    #[repr(C)]
    #[derive(Default, PartialEq)]
    struct FileIdInfo {
        volume_serial_number: u64,
        file_id: [u8; 16],
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetFileInformationByHandleEx(
            file: RawHandle,
            class: i32,
            info: *mut c_void,
            size: u32,
        ) -> i32;
    }
    fn identity(file: &File) -> std::io::Result<FileIdInfo> {
        let mut info = FileIdInfo::default();
        // SAFETY: FileIdInfo (class 18) has the exact Windows ABI layout; file
        // and the writable fixed-size output buffer remain live for the call.
        let result = unsafe {
            GetFileInformationByHandleEx(
                file.as_raw_handle(),
                18,
                std::ptr::from_mut(&mut info).cast(),
                std::mem::size_of::<FileIdInfo>() as u32,
            )
        };
        if result == 0 {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(info)
        }
    }
    Ok(identity(left)? == identity(right)?)
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn same_identity(_left: &File, _right: &File) -> Result<bool> {
    bail!("results artifact identity verification is unsupported on this platform")
}

fn sync_directory(directory: &File) -> std::io::Result<()> {
    #[cfg(test)]
    if FAIL_SYNC_DIRECTORY.load(std::sync::atomic::Ordering::SeqCst) {
        return Err(std::io::Error::other("injected directory sync failure"));
    }
    #[cfg(unix)]
    {
        directory.sync_all()
    }
    #[cfg(not(unix))]
    {
        // Windows stdlib does not provide a supported directory flush here.
        // File sync and identity are checked; directory durability is not claimed.
        let _ = directory;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
