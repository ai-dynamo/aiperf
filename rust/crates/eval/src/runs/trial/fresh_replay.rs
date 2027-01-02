// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Immutable per-window Git baseline data, separate from runtime continuation.

use std::{fs::File, io, io::Read, rc::Rc, sync::Arc};

use crate::execution::{Deadline, task_runtime::TaskRuntime};
use crate::model::wire::artifact_capture::ArtifactCaptureFileIdentity;
use crate::model::wire::fresh_replay::GitObjectFormat;
use crate::model::wire::task::protocol::{
    CommandPurpose, InstallRequest, MemberKind, TransferMember,
};
use crate::model::wire::task::runtime::{CommandState, TaskCommandContext};
use aiperf_workloads::agent::api::cancel::CancelLatch;
use sha2::{Digest, Sha256};

use crate::runs::trial::{ArtifactReader, FrozenPatch, TrialRecord, TrialServices};

mod publication;
pub(crate) use publication::reload_fresh_replay_at_inner;
pub use publication::{
    FreshReplayAdmission, FreshReplayDescriptorLimit, FreshReplayExpectation,
    FreshReplayObservation, fresh_replay_descriptor_bound, observe_fresh_replay_descriptor,
    persist_step_inputs_at, reload_fresh_replay_at, validate_fresh_replay_observation,
    validate_fresh_replay_snapshot,
};

const MAGIC: &str = "aiperf-fresh-baseline/1";
pub(super) const INSTALL_ROOT: &str = "/tmp/aiperf-fresh-replay";
pub(super) const PACK_LEAF: &str = "baseline.pack";
const HEADER_BOUND: u64 = 512;

async fn supervised_io<R, F>(
    svc: &TrialServices<'_>,
    cancellation: Option<&CancelLatch>,
    work: F,
) -> Result<R, String>
where
    R: Send + 'static,
    F: FnOnce() -> Result<R, String> + Send + 'static,
{
    let cancelled = || cancellation.is_some_and(|latch| latch.source().is_some());
    if cancelled() {
        return Err("Fresh input I/O cancelled".into());
    }
    let operation = crate::runs::trial::artifact::io::run(svc.reaper, work);
    let result = if let Some(latch) = cancellation {
        tokio::select! {
            biased;
            _ = latch.token().cancelled() => return Err("Fresh input I/O cancelled".into()),
            result = operation => result,
        }
    } else {
        operation.await
    };
    if cancelled() {
        return Err("Fresh input I/O cancelled".into());
    }
    result
}

/// Immutable qualified replay DATA; cloning it grants no live window authority.
#[derive(Clone)]
pub struct FreshReplayInput {
    snapshot: BaselineSnapshot,
    patch: ArtifactCaptureFileIdentity,
    source: crate::model::wire::agent_stage::AgentStageTask,
    ordinal: u32,
    image_id: String,
    effective_workdir: String,
}

impl std::fmt::Debug for FreshReplayInput {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("FreshReplayInput(<private baseline data>)")
    }
}

impl FreshReplayInput {
    /// Original window HEAD annotation, not imported history or current HEAD.
    pub fn base_commit(&self) -> &str {
        &self.snapshot.commit
    }

    /// Original resolved window scope, not a new verifier-directory capability.
    pub fn effective_workdir(&self) -> &str {
        &self.effective_workdir
    }

    pub(super) fn same_input(&self, other: &Self) -> bool {
        self.source == other.source
            && self.ordinal == other.ordinal
            && self.image_id == other.image_id
            && self.effective_workdir == other.effective_workdir
            && self.patch == other.patch
            && self.snapshot.identity == other.snapshot.identity
            && self.snapshot.commit == other.snapshot.commit
            && self.snapshot.tree == other.snapshot.tree
            && self.snapshot.object_format == other.snapshot.object_format
            && self.snapshot.pack == other.snapshot.pack
    }

    pub(super) fn check_record(&self, record: &TrialRecord) -> io::Result<()> {
        if record.image_id.as_deref() != Some(self.image_id.as_str())
            || record.effective_workdir.as_deref() != Some(self.effective_workdir.as_str())
            || record.base_commit.as_deref() != Some(self.snapshot.commit.as_str())
            || record.base_tree.as_deref() != Some(self.snapshot.tree.as_str())
            || record
                .patch
                .as_ref()
                .is_none_or(|patch| patch.base_tree != self.snapshot.tree)
        {
            return Err(invalid());
        }
        let patch = record.patch.as_ref().ok_or_else(invalid)?;
        if patch_identity(patch)? != self.patch {
            return Err(invalid());
        }
        Ok(())
    }

    pub(super) async fn validate_for(
        &self,
        task: &crate::execution::task::harbor::BoundHarborTask,
        record: &TrialRecord,
        svc: &TrialServices<'_>,
    ) -> io::Result<()> {
        self.check_record(record)?;
        if self.source != source_observation(task)
            || task.original_step().ordinal() != self.ordinal as usize
        {
            return Err(invalid());
        }
        let snapshot = self.snapshot.clone();
        crate::runs::trial::artifact::io::run(svc.reaper, move || {
            snapshot.validate().map_err(|error| error.to_string())
        })
        .await
        .map_err(io::Error::other)
    }

    pub(super) async fn restore(
        &self,
        runtime: &TaskRuntime,
        context: &TaskCommandContext,
        svc: &TrialServices<'_>,
        cancellation: Option<&CancelLatch>,
    ) -> Result<(), String> {
        if context.cwd != self.effective_workdir || runtime.identity().image != self.image_id {
            return Err("qualified replay destination scope differs".into());
        }
        self.snapshot
            .restore(runtime, context, svc, cancellation)
            .await
    }
}

fn source_observation(
    task: &crate::execution::task::harbor::BoundHarborTask,
) -> crate::model::wire::agent_stage::AgentStageTask {
    crate::model::wire::agent_stage::AgentStageTask {
        name: task.manifest.name.clone(),
        ordinal: task.manifest.ordinal,
        source_digest: task.manifest.source_digest.as_str().to_owned(),
        normalized_package_digest: task.manifest.normalized_package_digest.as_str().to_owned(),
        harbor_sha256: task.manifest.harbor_sha256.clone(),
        lock_sha256: task.manifest.lock_sha256.clone(),
        selection_sha256: task.manifest.selection_sha256.clone(),
    }
}

fn patch_identity(patch: &FrozenPatch) -> io::Result<ArtifactCaptureFileIdentity> {
    let digest = Sha256::digest(&patch.bytes);
    if patch.sha256 != format!("{digest:x}") {
        return Err(invalid());
    }
    Ok(ArtifactCaptureFileIdentity {
        length: patch.bytes.len() as u64,
        sha256: digest.into(),
    })
}

/// Data captured before this exact original window's authored setup and Agent.
/// A physical resource identity alone does not distinguish its later windows.
pub(super) struct WindowBaseline {
    original: Rc<TaskRuntime>,
    source: crate::execution::task::harbor::OriginalHarborStep,
    image_id: String,
    effective_workdir: String,
    snapshot: BaselineSnapshot,
}

impl WindowBaseline {
    pub(super) fn snapshot_for(
        &self,
        runtime: &Rc<TaskRuntime>,
        task: &crate::execution::task::harbor::BoundHarborTask,
    ) -> io::Result<&BaselineSnapshot> {
        if !Rc::ptr_eq(&self.original, runtime) || !self.source.is_bound_to(task) {
            return Err(invalid());
        }
        Ok(&self.snapshot)
    }

    pub(super) fn input_for(
        &self,
        runtime: &Rc<TaskRuntime>,
        task: &crate::execution::task::harbor::BoundHarborTask,
        patch: &FrozenPatch,
    ) -> io::Result<FreshReplayInput> {
        let snapshot = self.snapshot_for(runtime, task)?.clone();
        if patch.base_tree != snapshot.tree {
            return Err(invalid());
        }
        Ok(FreshReplayInput {
            snapshot,
            patch: patch_identity(patch)?,
            source: source_observation(task),
            ordinal: u32::try_from(self.source.ordinal()).map_err(|_| invalid())?,
            image_id: self.image_id.clone(),
            effective_workdir: self.effective_workdir.clone(),
        })
    }
}

/// Shared immutable DATA only: cloning it cannot recreate runtime or quiescence.
#[derive(Clone)]
pub(super) struct BaselineSnapshot {
    payload: Arc<File>,
    identity: ArtifactCaptureFileIdentity,
    pack: ArtifactCaptureFileIdentity,
    pack_offset: u64,
    pub(super) commit: String,
    pub(super) tree: String,
    object_format: GitObjectFormat,
    #[cfg(all(test, unix))]
    validation_gate: Option<Arc<tests::ValidationGate>>,
}

impl std::fmt::Debug for BaselineSnapshot {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("BaselineSnapshot(<private Git data>)")
    }
}

fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "private Fresh baseline integrity failed",
    )
}

fn identify(mut reader: ArtifactReader) -> io::Result<ArtifactCaptureFileIdentity> {
    let length = reader.length()?;
    let mut hash = Sha256::new();
    let mut bytes = [0_u8; 64 * 1024];
    loop {
        crate::runs::trial::artifact::io::checkpoint().map_err(io::Error::other)?;
        let count = match reader.read(&mut bytes) {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        if count == 0 {
            break;
        }
        hash.update(&bytes[..count]);
    }
    Ok(ArtifactCaptureFileIdentity {
        length,
        sha256: hash.finalize().into(),
    })
}

struct SnapshotMetadata {
    commit: String,
    tree: String,
    object_format: GitObjectFormat,
    pack_offset: u64,
    pack: ArtifactCaptureFileIdentity,
}

impl SnapshotMetadata {
    // A logical leaf stream, not a tar archive or host path. Exact stream EOF
    // and the original byte identity are required before returning data.
    fn read(mut reader: impl Read, identity: &ArtifactCaptureFileIdentity) -> io::Result<Self> {
        let mut header = Vec::new();
        (&mut reader)
            .take(HEADER_BOUND.min(identity.length))
            .read_to_end(&mut header)?;
        let ends: Vec<usize> = header
            .iter()
            .enumerate()
            .filter_map(|(index, byte)| (*byte == b'\n').then_some(index))
            .take(3)
            .collect();
        let [magic_end, ids_end, format_end] = ends.as_slice() else {
            return Err(invalid());
        };
        if &header[..*magic_end] != MAGIC.as_bytes() {
            return Err(invalid());
        }
        let ids = std::str::from_utf8(&header[magic_end + 1..*ids_end]).map_err(|_| invalid())?;
        let Some((commit, tree)) = ids.split_once(' ') else {
            return Err(invalid());
        };
        let object_format = match &header[ids_end + 1..*format_end] {
            b"sha1" => GitObjectFormat::Sha1,
            b"sha256" => GitObjectFormat::Sha256,
            _ => return Err(invalid()),
        };
        if ![commit, tree].iter().all(|id| {
            id.len() == object_format.object_id_bytes() * 2 && crate::runs::trial::is_object_id(id)
        }) {
            return Err(invalid());
        }
        let pack_offset = (*format_end as u64).checked_add(1).ok_or_else(invalid)?;
        let pack_header = header
            .get(format_end + 1..format_end + 13)
            .ok_or_else(invalid)?;
        if &pack_header[..4] != b"PACK"
            || !matches!(&pack_header[4..8], [0, 0, 0, 2] | [0, 0, 0, 3])
            || pack_header[8..12] == [0, 0, 0, 0]
        {
            return Err(invalid());
        }
        let pack_length = identity
            .length
            .checked_sub(pack_offset)
            .ok_or_else(invalid)?;
        if pack_length < 12 + object_format.object_id_bytes() as u64 {
            return Err(invalid());
        }
        let mut hash = Sha256::new();
        hash.update(&header);
        let mut pack_hash = Sha256::new();
        pack_hash.update(&header[pack_offset as usize..]);
        let mut remaining = identity
            .length
            .checked_sub(header.len() as u64)
            .ok_or_else(invalid)?;
        let mut bytes = [0_u8; 64 * 1024];
        while remaining > 0 {
            crate::runs::trial::artifact::io::checkpoint().map_err(io::Error::other)?;
            let count = remaining.min(bytes.len() as u64) as usize;
            reader.read_exact(&mut bytes[..count])?;
            hash.update(&bytes[..count]);
            pack_hash.update(&bytes[..count]);
            remaining -= count as u64;
        }
        loop {
            match reader.read(&mut bytes[..1]) {
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Ok(0) => break,
                Ok(_) => return Err(invalid()),
                Err(error) => return Err(error),
            }
        }
        let actual: [u8; 32] = hash.finalize().into();
        if actual != identity.sha256 {
            return Err(invalid());
        }
        Ok(Self {
            commit: commit.to_owned(),
            tree: tree.to_owned(),
            object_format,
            pack_offset,
            pack: ArtifactCaptureFileIdentity {
                length: pack_length,
                sha256: pack_hash.finalize().into(),
            },
        })
    }
}

impl BaselineSnapshot {
    fn from_held(payload: Arc<File>, identity: ArtifactCaptureFileIdentity) -> io::Result<Self> {
        let metadata = SnapshotMetadata::read(
            ArtifactReader::from_held(&payload, identity.length)?,
            &identity,
        )?;
        Ok(Self {
            payload,
            identity,
            pack: metadata.pack,
            pack_offset: metadata.pack_offset,
            commit: metadata.commit,
            tree: metadata.tree,
            object_format: metadata.object_format,
            #[cfg(all(test, unix))]
            validation_gate: None,
        })
    }

    fn pack_reader(&self) -> io::Result<ArtifactReader> {
        ArtifactReader::from_held(&self.payload, self.identity.length)?
            .range(self.pack_offset, self.pack.length)
    }

    fn validate(&self) -> io::Result<()> {
        #[cfg(all(test, unix))]
        if let Some(gate) = &self.validation_gate {
            gate.pause();
        }
        if identify(ArtifactReader::from_held(
            &self.payload,
            self.identity.length,
        )?)? != self.identity
        {
            return Err(invalid());
        }
        Ok(())
    }

    /// Restore data into an already admitted independent verifier, never an Agent.
    pub(super) async fn restore(
        &self,
        runtime: &TaskRuntime,
        context: &TaskCommandContext,
        svc: &TrialServices<'_>,
        cancellation: Option<&CancelLatch>,
    ) -> Result<(), String> {
        let cancelled = || cancellation.is_some_and(|latch| latch.source().is_some());
        if cancelled() {
            return Err("Fresh baseline restoration cancelled".into());
        }
        let snapshot = self.clone();
        supervised_io(svc, cancellation, move || {
            snapshot.validate().map_err(|error| error.to_string())
        })
        .await
        .map_err(|_| "validating private Fresh baseline".to_owned())?;
        let deadline = Deadline::from_timeout(
            svc.clock.clone(),
            crate::runs::trial::HARNESS_COMMAND_TIMEOUT,
        );
        let request = InstallRequest {
            root: INSTALL_ROOT.into(),
            uid: context.uid,
            gid: context.gid,
            replace_directories: Vec::new(),
            members: vec![TransferMember {
                path: PACK_LEAF.into(),
                kind: MemberKind::File,
                mode: 0o600,
                length: self.pack.length,
                sha256: self.pack.sha256,
            }],
        };
        let reader = self
            .pack_reader()
            .map_err(|_| "reading private Fresh baseline")?;
        // Installation registers synchronously. Recheck after the supervised
        // validation await and reader preparation, before admitting new effects.
        if cancelled() {
            return Err("Fresh baseline restoration cancelled".into());
        }
        let mut install = runtime.install(request, Box::new(reader), &deadline);
        let receipt = if let Some(latch) = cancellation {
            tokio::select! {
                biased;
                result = &mut install => result,
                _ = latch.token().cancelled() => return Err("Fresh baseline restoration cancelled".into()),
            }
        } else { install.await }.map_err(|error| error.to_string())?;
        if receipt.identity() != &runtime.identity() {
            return Err("Fresh baseline install identity differs".into());
        }
        if cancelled() {
            return Err("Fresh baseline restoration cancelled".into());
        }
        let command = crate::runs::trial::commands::command(
            context,
            CommandPurpose::Harness,
            vec![
                "/bin/sh".into(),
                "-c".into(),
                Self::restore_script(&self.tree, self.object_format),
                "aiperf-fresh-baseline".into(),
                format!("{INSTALL_ROOT}/{PACK_LEAF}"),
            ],
        );
        let output = crate::runs::trial::transfers::capture_harness_command(
            runtime,
            command,
            &deadline,
            cancellation,
        )
        .await
        .map_err(|error| error.to_string())?;
        if output.settlement().identity() != &runtime.identity()
            || !matches!(
                output.settlement().state(),
                CommandState::Exited { exit_code: 0 }
            )
        {
            return Err("reconstructing private Fresh baseline failed".into());
        }
        Ok(())
    }

    pub(super) fn restore_script(tree: &str, object_format: GitObjectFormat) -> String {
        // Stage the ACTUAL fresh tree before read-tree so files absent from Bi
        // are removed as well. The unchanged apply kernel subsequently checks Bi.
        format!(
            "set -e; test \"$({git} rev-parse --show-object-format)\" = {format}; \
             {git} index-pack --stdin --strict < \"$1\" >/dev/null; \
             {git} cat-file -e {tree}^{{tree}}; {git} add -A; \
             {git} read-tree --reset -u {tree}; {git} clean -fdq; \
             actual=$({git} add -A && {git} write-tree); test \"$actual\" = {tree}",
            git = crate::runs::trial::GIT,
            format = object_format.as_str(),
            tree = tree,
        )
    }
}

pub(super) fn capture_script() -> String {
    // The original baseline command makes Bi once. Pack traversal uses that
    // exact immutable tree and its original object store, not another git add.
    format!(
        "printf '{MAGIC}\\n'; {}; format=$({git} rev-parse --show-object-format); \
         printf '%s\\n' \"$format\"; printf '%s\\n' \"$tree\" | \
         {git} pack-objects --stdout --revs",
        crate::runs::trial::baseline_script(),
        git = crate::runs::trial::GIT,
    )
}

pub(super) async fn capture(
    task: &crate::execution::task::harbor::BoundHarborTask,
    runtime: Rc<TaskRuntime>,
    context: &TaskCommandContext,
    svc: &TrialServices<'_>,
    cancellation: Option<&CancelLatch>,
) -> Result<WindowBaseline, String> {
    let deadline = Deadline::from_timeout(
        svc.clock.clone(),
        crate::runs::trial::HARNESS_COMMAND_TIMEOUT,
    );
    let command = crate::runs::trial::commands::command(
        context,
        CommandPurpose::Harness,
        vec!["/bin/sh".into(), "-c".into(), capture_script()],
    );
    let capture = crate::runs::trial::transfers::capture_harness_command(
        &runtime,
        command,
        &deadline,
        cancellation,
    )
    .await
    .map_err(|error| error.to_string())?;
    if capture.settlement().identity() != &runtime.identity()
        || !matches!(
            capture.settlement().state(),
            CommandState::Exited { exit_code: 0 }
        )
        || !capture.is_complete()
        || capture.includes_stderr()
    {
        return Err("capturing private Fresh baseline failed".into());
    }
    let identity = ArtifactCaptureFileIdentity {
        length: capture.length(),
        sha256: capture.sha256(),
    };
    let snapshot = supervised_io(svc, cancellation, move || {
        BaselineSnapshot::from_held(Arc::new(capture.into_file()), identity)
            .map_err(|error| error.to_string())
    })
    .await
    .map_err(|_| "validating private Fresh baseline capture".to_owned())?;
    let image_id = runtime.identity().image;
    Ok(WindowBaseline {
        original: runtime,
        source: task.original_step(),
        image_id,
        effective_workdir: context.cwd.clone(),
        snapshot,
    })
}

#[cfg(all(test, unix))]
#[expect(
    clippy::unwrap_used,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
#[path = "fresh_replay/tests.rs"]
mod tests;
