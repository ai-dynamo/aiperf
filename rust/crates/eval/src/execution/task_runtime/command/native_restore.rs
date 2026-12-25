// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Original private capture custody and actual later-window native restoration.

use std::{cell::Cell, fs::File, rc::Rc, sync::Arc};

use crate::model::wire::task::protocol::{self as task_protocol, FrameKind};
use crate::model::wire::task::runtime::TaskRuntimeError;
use sha2::{Digest, Sha256};

use super::{
    Phase, RuntimeState, TaskRuntime,
    transfer::{PrivateRootArchive, RootAttachment},
};
use crate::execution::task_runtime::{
    HelperTransport, TaskCaptureError,
    transport::{read_frame, send_frame},
};

// This is retained original custody, not a serialized seal/ticket. The private
// descriptor prevents replacing the public data file with a reconstructed inode.
// A hash binds mutable descriptive fields; it does not manufacture provenance.
pub(super) struct NativeArchiveOrigin {
    window: Rc<RuntimeState>,
    attachment: super::transfer::RootAttachment,
    retired: Rc<Cell<bool>>,
    payload: Arc<File>,
    source_paths: Vec<String>,
    metadata_seal: [u8; 32],
    redactions: aiperf_core::model::exchange::redact::SecretValues,
}

impl PrivateRootArchive {
    fn native_metadata_seal(&self, source_paths: &[String]) -> Result<[u8; 32], TaskRuntimeError> {
        let mut digest = Sha256::new();
        digest.update(b"aiperf:original-private-native-capture-v1\0");
        for paths in [source_paths, &self.missing_paths, &self.omitted_paths] {
            digest.update((paths.len() as u64).to_be_bytes());
            for path in paths {
                digest.update((path.len() as u64).to_be_bytes());
                digest.update(path.as_bytes());
            }
        }
        digest.update((self.members.len() as u64).to_be_bytes());
        for member in &self.members {
            let bytes = task_protocol::encode_private_archive_members(std::slice::from_ref(member))
                .map_err(|_| TaskRuntimeError::Protocol)?;
            digest.update((bytes.len() as u64).to_be_bytes());
            digest.update(bytes);
        }
        digest.update(
            self.payload
                .metadata()
                .map_err(|_| TaskRuntimeError::Transport)?
                .len()
                .to_be_bytes(),
        );
        Ok(digest.finalize().into())
    }

    pub(super) fn bind_native_origin(
        &mut self,
        window: Rc<RuntimeState>,
        attachment: super::transfer::RootAttachment,
        retired: Rc<Cell<bool>>,
        source_paths: Vec<String>,
    ) -> Result<(), TaskCaptureError> {
        if self.native_origin.is_some() || window.phase.get() != Phase::AgentClosed {
            return Err(TaskRuntimeError::Phase.into());
        }
        let redactions = window
            .agent_capture_redactions
            .borrow()
            .clone()
            .ok_or(TaskRuntimeError::Admission)?;
        let metadata_seal = self.native_metadata_seal(&source_paths)?;
        let payload = self.payload.clone();
        self.native_origin = Some(NativeArchiveOrigin {
            window,
            attachment,
            retired,
            payload,
            source_paths,
            metadata_seal,
            redactions,
        });
        Ok(())
    }

    pub(super) fn original_native_data(
        &self,
        destination: &TaskRuntime,
        destination_root: &Rc<Cell<bool>>,
    ) -> Result<Self, TaskRuntimeError> {
        let original = self
            .native_origin
            .as_ref()
            .ok_or(TaskRuntimeError::Admission)?;
        if !original.retired.get()
            || Rc::ptr_eq(&original.retired, destination_root)
            || !original.window.is_retired.get()
            || !Rc::ptr_eq(&original.window.lineage, &destination.state.lineage)
            || !Rc::ptr_eq(&original.window.resource, &destination.state.resource)
            || original.window.window_sequence >= destination.state.window_sequence
            || original.attachment.identity != destination.identity()
        {
            return Err(TaskRuntimeError::Identity);
        }
        if original.metadata_seal != self.native_metadata_seal(&original.source_paths)?
            || !Arc::ptr_eq(&original.payload, &self.payload)
        {
            return Err(TaskRuntimeError::Protocol);
        }
        // Carry original Agent privacy provenance before any destination CLI or
        // public projection. Never reopen a retired scope, rewrite RAW bytes or
        // extend environment/client credential delivery authority.
        destination.retain_diagnostic_provenance(&original.redactions)?;
        Ok(Self::untrusted_shared_data(
            self.members.clone(),
            original.payload.clone(),
            self.missing_paths.clone(),
            self.omitted_paths.clone(),
        ))
    }
}

async fn abort_restore(
    resource: &Rc<super::TaskResourceState>,
    attachment: &RootAttachment,
    transport: &mut HelperTransport,
    settled: &Cell<bool>,
) -> Result<(), TaskRuntimeError> {
    // Only a known frame boundary reaches this path. Complete this original
    // transfer's bounded cancellation, never launch a new Agent command/budget.
    send_frame(&mut transport.input, FrameKind::Stop, &[]).await?;
    let completion = read_frame(&mut transport.output)
        .await?
        .ok_or(TaskRuntimeError::Uncertain)?;
    if completion.kind != FrameKind::Failed || !completion.payload.is_empty() {
        return Err(TaskRuntimeError::Protocol);
    }
    // The original helper acknowledged the complete abort boundary even when
    // new admission has closed or the task owner subsequently adopts an identity.
    settled.set(true);
    super::transfer::check_identity(resource).await?;
    attachment.verify(resource)?;
    Err(TaskRuntimeError::Deadline)
}

pub(super) async fn restore_operation(
    resource: &Rc<super::TaskResourceState>,
    attachment: &RootAttachment,
    source: &PrivateRootArchive,
    transport: &mut HelperTransport,
    settled: &Cell<bool>,
    deadline: &crate::execution::Deadline,
) -> Result<(), TaskRuntimeError> {
    // No restore control has been attempted; an admission/identity error does
    // not make the original idle root stream's framing unknown.
    settled.set(true);
    super::transfer::check_identity(resource).await?;
    attachment.verify(resource)?;
    deadline
        .remaining()
        .map_err(|_| TaskRuntimeError::Deadline)?;
    let expected_length = source.members.iter().try_fold(0u64, |sum, metadata| {
        sum.checked_add(metadata.member.length)
            .ok_or(TaskRuntimeError::Protocol)
    })?;
    let mut payload_offset = 0u64;
    source.read_checked_payload_at(expected_length, payload_offset, &mut [])?;
    settled.set(false);
    send_frame(&mut transport.input, FrameKind::RestorePrivateRoot, &[]).await?;
    let mut buffer = vec![0; task_protocol::MAX_FRAME_BYTES];
    for metadata in &source.members {
        if deadline.remaining().is_err() {
            return abort_restore(resource, attachment, transport, settled).await;
        }
        let payload = task_protocol::encode_private_archive_members(std::slice::from_ref(metadata))
            .map_err(|_| TaskRuntimeError::Protocol)?;
        send_frame(
            &mut transport.input,
            FrameKind::PrivateArchiveManifest,
            &payload,
        )
        .await?;
        let mut offset = 0;
        let mut digest = Sha256::new();
        while offset < metadata.member.length {
            if deadline.remaining().is_err() {
                return abort_restore(resource, attachment, transport, settled).await;
            }
            let length = (metadata.member.length - offset).min(buffer.len() as u64) as usize;
            let count = source.read_checked_payload_at(
                expected_length,
                payload_offset,
                &mut buffer[..length],
            )?;
            if count == 0 {
                return Err(TaskRuntimeError::Protocol);
            }
            digest.update(&buffer[..count]);
            send_frame(
                &mut transport.input,
                FrameKind::TransferData,
                &buffer[..count],
            )
            .await?;
            offset = offset
                .checked_add(count as u64)
                .ok_or(TaskRuntimeError::Protocol)?;
            payload_offset = payload_offset
                .checked_add(count as u64)
                .ok_or(TaskRuntimeError::Protocol)?;
        }
        if metadata.member.kind != task_protocol::MemberKind::Dir
            && <[u8; 32]>::from(digest.finalize()) != metadata.member.sha256
        {
            return Err(TaskRuntimeError::Protocol);
        }
    }
    if deadline.remaining().is_err() {
        return abort_restore(resource, attachment, transport, settled).await;
    }
    source.read_checked_payload_at(expected_length, payload_offset, &mut [])?;
    send_frame(&mut transport.input, FrameKind::TransferComplete, &[]).await?;
    let completion = read_frame(&mut transport.output)
        .await?
        .ok_or(TaskRuntimeError::Uncertain)?;
    if !completion.payload.is_empty()
        || !matches!(
            completion.kind,
            FrameKind::TransferComplete | FrameKind::Failed
        )
    {
        return Err(TaskRuntimeError::Protocol);
    }
    // Framed completion is independent of current admission/identity proof.
    // Retain that original cleanup fact even when this operation must fail.
    settled.set(true);
    super::transfer::check_identity(resource).await?;
    attachment.verify(resource)?;
    if completion.kind == FrameKind::Failed {
        Err(TaskRuntimeError::Refused)
    } else {
        Ok(())
    }
}
