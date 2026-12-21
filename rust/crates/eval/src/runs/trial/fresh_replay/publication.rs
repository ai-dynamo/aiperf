// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One held-custody codec and data-only non-extracting stream validation.

#[cfg(unix)]
use std::sync::Arc;
use std::{
    fs::File,
    io::{self, Read, Write},
};

use crate::execution::task::harbor::BoundHarborTask;
use crate::model::core::verification::VerificationAuthority;
use crate::model::wire::agent_stage::AgentStageTask;
use crate::model::wire::artifact_capture::ArtifactCaptureFileIdentity;
use crate::model::wire::fresh_replay::{FreshReplayDescriptor, FreshReplaySeal, StepInputSeal};
use crate::model::wire::step::identity::StepKey;
use sha2::{Digest, Sha256};

#[cfg(unix)]
use super::{BaselineSnapshot, patch_identity, source_observation};
use super::{FreshReplayInput, SnapshotMetadata, invalid};
#[cfg(unix)]
use crate::runs::trial::ArtifactReader;
use crate::runs::trial::{FrozenPatch, TrialRecord, TrialServices};
use aiperf_workloads::agent::api::cancel::CancelLatch;

/// Independent original observations, never expected values borrowed from a descriptor.
pub struct FreshReplayExpectation<'a> {
    /// Actual original full trial/plan/program-step key.
    pub step: &'a StepKey,
    /// Original seven-field member observation, not an eligibility execution ID.
    pub source: &'a AgentStageTask,
    /// Original admitted image at capture.
    pub image_id: &'a str,
    /// Original resolved Git scope.
    pub effective_workdir: &'a str,
    /// Independently authenticated original HEAD annotation, not current HEAD.
    pub base_commit: &'a str,
    /// Independently authenticated original Bi.
    pub base_tree: &'a str,
    /// Actual original Di byte identity, including length.
    pub patch: &'a ArtifactCaptureFileIdentity,
}

/// Actual rebound source plus original observations for DATA-only held readmission.
pub struct FreshReplayAdmission<'a> {
    /// Original input identity, not the new verification generation's namespace.
    pub step: &'a StepKey,
    /// Actual rebound original source/selection, never reconstructed runtime custody.
    pub task: &'a BoundHarborTask,
    /// Original capture image observation.
    pub image_id: &'a str,
    /// Original resolved capture workdir.
    pub effective_workdir: &'a str,
    /// Original independently authenticated HEAD annotation.
    pub base_commit: &'a str,
    /// Original Di and its exact Bi.
    pub patch: &'a FrozenPatch,
}

/// Parsed DATA only. Whole-stream acceptance still requires the original seal/reference join.
#[derive(Clone, Debug)]
pub struct FreshReplayObservation {
    descriptor: FreshReplayDescriptor,
    identity: ArtifactCaptureFileIdentity,
}

impl FreshReplayObservation {
    /// Actual observed descriptor bytes; compare with the outer stream's identity too.
    pub fn identity(&self) -> &ArtifactCaptureFileIdentity {
        &self.identity
    }

    /// Untrusted parsed data until validated against independent original facts.
    pub fn descriptor(&self) -> &FreshReplayDescriptor {
        &self.descriptor
    }
}

/// Descriptor-only memory admission, derived from original scope shape rather
/// than a universal workload or snapshot quota. This is not runtime authority.
#[derive(Clone, Copy, Debug)]
pub struct FreshReplayDescriptorLimit {
    maximum_bytes: u64,
}

struct EncodedIdentity {
    length: u64,
    hash: Sha256,
}

impl Write for EncodedIdentity {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        crate::runs::trial::artifact::io::checkpoint().map_err(io::Error::other)?;
        let count = bytes.len().min(64 * 1024);
        self.length = self.length.checked_add(count as u64).ok_or_else(invalid)?;
        self.hash.update(&bytes[..count]);
        Ok(count)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn encoded_identity<T: serde::Serialize + ?Sized>(
    value: &T,
) -> io::Result<ArtifactCaptureFileIdentity> {
    let mut encoded = EncodedIdentity {
        length: 0,
        hash: Sha256::new(),
    };
    serde_json::to_writer(&mut encoded, value).map_err(|_| invalid())?;
    Ok(ArtifactCaptureFileIdentity {
        length: encoded.length,
        sha256: encoded.hash.finalize().into(),
    })
}

/// Count canonical encoded original key/source/scope without cloning or buffering.
/// Build/deferred scope lengths may come from an earlier provisional observation;
/// its VALUES still require the independent immutable-reference join before acceptance.
/// The fixed allowance covers schema/field names, enum spellings, two 64-hex IDs
/// and two maximum-u64/32-byte identities, never a bound on variable task strings.
pub fn fresh_replay_descriptor_bound(
    step: &StepKey,
    source: &AgentStageTask,
    image_id: &str,
    effective_workdir: &str,
) -> io::Result<FreshReplayDescriptorLimit> {
    let mut maximum_bytes = 4096_u64;
    for length in [
        encoded_identity(step)?.length,
        encoded_identity(source)?.length,
        encoded_identity(image_id)?.length,
        encoded_identity(effective_workdir)?.length,
    ] {
        maximum_bytes = maximum_bytes.checked_add(length).ok_or_else(invalid)?;
    }
    Ok(FreshReplayDescriptorLimit { maximum_bytes })
}

struct IdentityReader<R> {
    reader: R,
    length: u64,
    read: u64,
    hash: Sha256,
}

impl<R: Read> Read for IdentityReader<R> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        crate::runs::trial::artifact::io::checkpoint().map_err(io::Error::other)?;
        let count = self.reader.read(bytes)?;
        self.read = self.read.checked_add(count as u64).ok_or_else(invalid)?;
        if self.read > self.length {
            return Err(invalid());
        }
        self.hash.update(&bytes[..count]);
        Ok(count)
    }
}

/// Parse/hash an exact framed descriptor leaf, not a path or accepted replay capability.
pub fn observe_fresh_replay_descriptor(
    reader: impl Read,
    length: u64,
    limit: FreshReplayDescriptorLimit,
) -> io::Result<FreshReplayObservation> {
    if length > limit.maximum_bytes {
        return Err(invalid());
    }
    let mut reader = IdentityReader {
        reader,
        length,
        read: 0,
        hash: Sha256::new(),
    };
    let descriptor: FreshReplayDescriptor =
        serde_json::from_reader(&mut reader).map_err(|_| invalid())?;
    if reader.read != length {
        return Err(invalid());
    }
    let identity = ArtifactCaptureFileIdentity {
        length,
        sha256: reader.hash.finalize().into(),
    };
    // Private v1 descriptors use the publisher's compact serde encoding. This
    // rejects whitespace/escape inflation without allocating another document.
    if encoded_identity(&descriptor)? != identity {
        return Err(invalid());
    }
    Ok(FreshReplayObservation {
        descriptor,
        identity,
    })
}

/// Join observed descriptor DATA to its actual original seal and independent scope.
pub fn validate_fresh_replay_observation(
    observed: &FreshReplayObservation,
    expected: &FreshReplaySeal,
    scope: FreshReplayExpectation<'_>,
) -> io::Result<()> {
    let descriptor = &observed.descriptor;
    if observed.identity != expected.descriptor
        || &descriptor.step != scope.step
        || &descriptor.source != scope.source
        || descriptor.image_id != scope.image_id
        || descriptor.effective_workdir != scope.effective_workdir
        || descriptor.base_commit != scope.base_commit
        || descriptor.base_tree != scope.base_tree
        || &descriptor.patch != scope.patch
        || [scope.base_commit, scope.base_tree].iter().any(|id| {
            id.len() != descriptor.object_format.object_id_bytes() * 2
                || !crate::runs::trial::is_object_id(id)
        })
    {
        return Err(invalid());
    }
    Ok(())
}

/// Authenticate one logical snapshot leaf using the SAME held/capture parser.
/// This proves bytes/header correspondence, not independent Git execution or grading.
pub fn validate_fresh_replay_snapshot(
    reader: impl Read,
    observed: &FreshReplayObservation,
) -> io::Result<()> {
    let descriptor = &observed.descriptor;
    let metadata = SnapshotMetadata::read(reader, &descriptor.baseline)?;
    if metadata.commit != descriptor.base_commit
        || metadata.tree != descriptor.base_tree
        || metadata.object_format != descriptor.object_format
    {
        return Err(invalid());
    }
    Ok(())
}

/// Publish original PROGRAM inputs under the originating worker's I/O custody.
/// Cancellation interrupts bounded I/O; the same reaper retains cleanup until drain.
/// Only a completed, uncancelled whole seal may be acknowledged by the caller.
pub async fn persist_step_inputs_at(
    svc: &TrialServices<'_>,
    cancellation: Option<&CancelLatch>,
    directory: &File,
    step: &StepKey,
    record: &TrialRecord,
) -> Result<StepInputSeal, String> {
    if cancellation.is_some_and(|latch| latch.source().is_some()) {
        return Err("Fresh input publication cancelled".into());
    }
    let directory = directory
        .try_clone()
        .map_err(|_| "retaining input publication custody")?;
    let step = step.clone();
    let record = record.clone();
    super::supervised_io(svc, cancellation, move || {
        persist_step_inputs_at_inner(&directory, &step, &record)
            .map_err(|_| "publishing original step inputs failed".into())
    })
    .await
}

// One synchronous kernel, private to the owning crate and component controls.
// FrozenPatch requires qualified replay; ordinary implicit singleton is unchanged.
pub(super) fn persist_step_inputs_at_inner(
    directory: &File,
    step: &StepKey,
    record: &TrialRecord,
) -> io::Result<StepInputSeal> {
    let replay = match (record.verification_authority, record.fresh_replay.as_ref()) {
        (Some(VerificationAuthority::FrozenPatch), Some(replay)) => {
            replay.check_record(record)?;
            if replay.ordinal != step.ordinal {
                return Err(invalid());
            }
            replay.snapshot.validate()?;
            Some(replay)
        }
        (Some(VerificationAuthority::FrozenPatch), None) | (_, Some(_)) => return Err(invalid()),
        (_, None) => None,
    };
    #[cfg(not(unix))]
    {
        let _ = (directory, step, record, replay);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "private capture directory custody unavailable",
        ))
    }
    #[cfg(unix)]
    {
        use crate::runs::trial::artifact::tree::unix::Directory;
        use std::ffi::OsStr;
        let original = Directory(directory.try_clone()?);
        let patch = record.patch.as_ref().map(patch_identity).transpose()?;
        if let Some(input) = &record.patch {
            let mut file = original.create_file(OsStr::new("patch.diff"))?;
            file.write_all(&input.bytes)?;
            file.sync_all()?;
        }
        let artifacts = crate::runs::trial::persist_raw_artifacts_at(directory, &record.artifacts)?;
        let fresh_replay = if let Some(replay) = replay {
            let parent = original.child(OsStr::new("verification-input"))?;
            private(&parent)?;
            let child = parent.mkdir(OsStr::new("fresh-replay"), 0o700)?;
            private(&child)?;
            let mut stage = ReplayStage {
                parent,
                child,
                installed: false,
            };
            let mut file = stage.child.create_file(OsStr::new("baseline.snapshot"))?;
            let mut reader = ArtifactReader::from_held(
                &replay.snapshot.payload,
                replay.snapshot.identity.length,
            )?;
            let mut remaining = replay.snapshot.identity.length;
            let mut bytes = [0_u8; 64 * 1024];
            while remaining > 0 {
                crate::runs::trial::artifact::io::checkpoint().map_err(io::Error::other)?;
                let count = remaining.min(bytes.len() as u64) as usize;
                reader.read_exact(&mut bytes[..count])?;
                file.write_all(&bytes[..count])?;
                remaining -= count as u64;
            }
            file.sync_all()?;
            let actual = super::identify(ArtifactReader::from_held(
                &file,
                replay.snapshot.identity.length,
            )?)?;
            if actual != replay.snapshot.identity {
                return Err(invalid());
            }
            let descriptor = FreshReplayDescriptor::new(
                step.clone(),
                replay.source.clone(),
                replay.image_id.clone(),
                replay.effective_workdir.clone(),
                replay.snapshot.object_format,
                replay.snapshot.commit.clone(),
                replay.snapshot.tree.clone(),
                patch.ok_or_else(invalid)?,
                actual,
            );
            let limit = fresh_replay_descriptor_bound(
                step,
                &replay.source,
                &replay.image_id,
                &replay.effective_workdir,
            )?;
            let canonical = encoded_identity(&descriptor)?;
            if canonical.length > limit.maximum_bytes {
                return Err(invalid());
            }
            let mut file = stage.child.create_file(OsStr::new("descriptor.json"))?;
            serde_json::to_writer(&mut file, &descriptor).map_err(|_| invalid())?;
            file.sync_all()?;
            let identity =
                super::identify(ArtifactReader::from_held(&file, file.metadata()?.len())?)?;
            if identity != canonical {
                return Err(invalid());
            }
            stage.child.sync()?;
            stage.parent.sync()?;
            stage.installed = true;
            Some(FreshReplaySeal {
                descriptor: identity,
            })
        } else {
            None
        };
        original.sync()?;
        Ok(StepInputSeal {
            artifacts,
            fresh_replay,
        })
    }
}

/// Read original sealed DATA under the originating worker's supervised I/O custody.
/// Use its original held input FD, not the new verification generation's directory.
/// Cancellation never releases the actual reaper's pending cleanup obligation.
pub async fn reload_fresh_replay_at(
    svc: &TrialServices<'_>,
    cancellation: Option<&CancelLatch>,
    directory: &File,
    expected: &FreshReplaySeal,
    admission: FreshReplayAdmission<'_>,
) -> Result<FreshReplayInput, String> {
    if cancellation.is_some_and(|latch| latch.source().is_some()) {
        return Err("Fresh input readmission cancelled".into());
    }
    let directory = directory
        .try_clone()
        .map_err(|_| "retaining input readmission custody")?;
    let expected = expected.clone();
    let step = admission.step.clone();
    let task = admission.task.clone();
    let image_id = admission.image_id.to_owned();
    let effective_workdir = admission.effective_workdir.to_owned();
    let base_commit = admission.base_commit.to_owned();
    let patch = admission.patch.clone();
    super::supervised_io(svc, cancellation, move || {
        reload_fresh_replay_at_inner(
            &directory,
            &expected,
            FreshReplayAdmission {
                step: &step,
                task: &task,
                image_id: &image_id,
                effective_workdir: &effective_workdir,
                base_commit: &base_commit,
                patch: &patch,
            },
        )
        .map_err(|_| "readmitting original Fresh inputs failed".into())
    })
    .await
}

// Retained binding already runs this same kernel under its combined-input owner.
pub(crate) fn reload_fresh_replay_at_inner(
    directory: &File,
    expected: &FreshReplaySeal,
    admission: FreshReplayAdmission<'_>,
) -> io::Result<FreshReplayInput> {
    #[cfg(not(unix))]
    {
        let _ = (directory, expected, admission);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "private capture directory custody unavailable",
        ))
    }
    #[cfg(unix)]
    {
        use crate::runs::trial::artifact::tree::unix::Directory;
        use std::ffi::OsStr;
        let original = Directory(directory.try_clone()?);
        let input = original.child(OsStr::new("verification-input"))?;
        private(&input)?;
        let replay = input.child(OsStr::new("fresh-replay"))?;
        private(&replay)?;
        let file = replay.regular(OsStr::new("descriptor.json"), false)?;
        if file.metadata()?.len() != expected.descriptor.length {
            return Err(invalid());
        }
        let source = source_observation(admission.task);
        let limit = fresh_replay_descriptor_bound(
            admission.step,
            &source,
            admission.image_id,
            admission.effective_workdir,
        )?;
        let observed = observe_fresh_replay_descriptor(
            ArtifactReader::from_held(&file, expected.descriptor.length)?,
            expected.descriptor.length,
            limit,
        )?;
        if admission.task.original_step().ordinal() != admission.step.ordinal as usize {
            return Err(invalid());
        }
        let patch = patch_identity(admission.patch)?;
        validate_fresh_replay_observation(
            &observed,
            expected,
            FreshReplayExpectation {
                step: admission.step,
                source: &source,
                image_id: admission.image_id,
                effective_workdir: admission.effective_workdir,
                base_commit: admission.base_commit,
                base_tree: &admission.patch.base_tree,
                patch: &patch,
            },
        )?;
        let file = original.regular(OsStr::new("patch.diff"), false)?;
        if super::identify(ArtifactReader::from_held(&file, patch.length)?)? != patch {
            return Err(invalid());
        }
        let payload = Arc::new(replay.regular(OsStr::new("baseline.snapshot"), false)?);
        let snapshot = BaselineSnapshot::from_held(payload, observed.descriptor.baseline.clone())?;
        if snapshot.commit != observed.descriptor.base_commit
            || snapshot.tree != observed.descriptor.base_tree
            || snapshot.object_format != observed.descriptor.object_format
        {
            return Err(invalid());
        }
        Ok(FreshReplayInput {
            snapshot,
            patch,
            source,
            ordinal: admission.step.ordinal,
            image_id: admission.image_id.into(),
            effective_workdir: admission.effective_workdir.into(),
        })
    }
}

#[cfg(unix)]
fn private(directory: &crate::runs::trial::artifact::tree::unix::Directory) -> io::Result<()> {
    use std::os::unix::fs::MetadataExt;
    let metadata = directory.0.metadata()?;
    // SAFETY: geteuid reads the current process identity without borrowed memory.
    if !metadata.is_dir()
        || metadata.mode() & 0o077 != 0
        || metadata.uid() != unsafe { libc::geteuid() }
    {
        return Err(invalid());
    }
    Ok(())
}

#[cfg(unix)]
struct ReplayStage {
    parent: crate::runs::trial::artifact::tree::unix::Directory,
    child: crate::runs::trial::artifact::tree::unix::Directory,
    installed: bool,
}

#[cfg(unix)]
impl Drop for ReplayStage {
    #[allow(
        clippy::unnecessary_cast,
        reason = "libc stat field types vary across Unix targets."
    )]
    fn drop(&mut self) {
        use std::{ffi::OsStr, os::unix::fs::MetadataExt};
        if self.installed {
            return;
        }
        for name in ["descriptor.json", "baseline.snapshot"] {
            let _ = self.child.unlink(OsStr::new(name));
        }
        if let (Ok(Some(actual)), Ok(original)) = (
            self.parent.metadata(OsStr::new("fresh-replay")),
            self.child.0.metadata(),
        ) && actual.st_dev as u64 == original.dev()
            && actual.st_ino as u64 == original.ino()
        {
            let _ = self.parent.remove_directory(OsStr::new("fresh-replay"));
        }
    }
}
