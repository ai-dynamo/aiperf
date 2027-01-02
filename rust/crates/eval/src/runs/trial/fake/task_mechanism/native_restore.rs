// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Framed native restore effects below the real original-runtime authority gate.
//! This models bytes/metadata, not filesystem privilege, SDK or no-follow syscalls.

use crate::model::wire::task::protocol::{
    self as task_protocol, FrameKind, MemberKind, PrivateArchiveMember,
};
use sha2::{Digest, Sha256};

use super::*;

#[cfg(all(test, unix))]
mod tests;

pub(super) async fn restore(
    state: &FakeContainerState,
    target: &OwnedTaskIdentity,
    root: &str,
    input: &mut (impl tokio::io::AsyncRead + Unpin),
) -> Result<bool, TaskRuntimeError> {
    let mut staged = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    let mut refused = false;
    loop {
        let frame = read(input).await?;
        match frame.kind {
            FrameKind::Stop => return Ok(false),
            FrameKind::TransferComplete => break,
            FrameKind::PrivateArchiveManifest => {}
            _ => return Err(TaskRuntimeError::Protocol),
        }
        let metadata = protocol(task_protocol::decode_private_archive_members(
            &frame.payload,
        ))?;
        if metadata.is_empty() {
            return Err(TaskRuntimeError::Protocol);
        }
        for member in metadata {
            refused |= member.member.path == "." || !seen.insert(member.member.path.clone());
            let mut remaining = member.member.length;
            let mut bytes = Vec::new();
            while remaining != 0 {
                let frame = read(input).await?;
                if frame.kind == FrameKind::Stop {
                    return Ok(false);
                }
                if frame.kind != FrameKind::TransferData
                    || frame.payload.is_empty()
                    || frame.payload.len() as u64 > remaining
                {
                    return Err(TaskRuntimeError::Protocol);
                }
                remaining -= frame.payload.len() as u64;
                bytes.extend(frame.payload);
            }
            if member.member.kind != MemberKind::Dir {
                refused |= <[u8; 32]>::from(Sha256::digest(&bytes)) != member.member.sha256;
            }
            refused |= member.member.kind == MemberKind::Symlink && bytes.contains(&0);
            staged.push((member, bytes));
        }
    }
    let inventory: Vec<_> = staged
        .iter()
        .map(|(metadata, _)| metadata.member.clone())
        .collect();
    refused |= task_protocol::validate_members(&inventory).is_err();
    if refused {
        return Ok(false);
    }
    let mut inner = state.lock();
    let container = inner
        .containers
        .get_mut(&target.resource)
        .ok_or(TaskRuntimeError::Identity)?;
    if !container.artifact_directories.contains(root) {
        return Err(TaskRuntimeError::Identity);
    }
    // Check the complete staged operation before any modeled publication. Existing
    // empty directory skeletons are reusable; files/links are never overwritten.
    for (metadata, _) in &staged {
        let destination = format!("{root}/{}", metadata.member.path);
        let has_leaf = container.files.contains_key(&destination)
            || container.binary_files.contains_key(&destination)
            || container.artifact_links.contains_key(&destination);
        if has_leaf
            || (metadata.member.kind != MemberKind::Dir
                && container.artifact_directories.contains(&destination))
        {
            return Ok(false);
        }
        if metadata.member.kind == MemberKind::Dir {
            let prefix = format!("{destination}/");
            if container
                .files
                .keys()
                .chain(container.binary_files.keys())
                .chain(container.artifact_links.keys())
                .any(|path| path.starts_with(&prefix))
            {
                return Ok(false);
            }
        }
        for (offset, _) in metadata.member.path.match_indices('/') {
            let ancestor = format!("{root}/{}", &metadata.member.path[..offset]);
            if container.files.contains_key(&ancestor)
                || container.binary_files.contains_key(&ancestor)
                || container.artifact_links.contains_key(&ancestor)
            {
                return Ok(false);
            }
        }
    }
    for (metadata, bytes) in staged {
        let destination = format!("{root}/{}", metadata.member.path);
        for (offset, _) in metadata.member.path.match_indices('/') {
            container
                .artifact_directories
                .insert(format!("{root}/{}", &metadata.member.path[..offset]));
        }
        match metadata.member.kind {
            MemberKind::Dir => {
                container.artifact_directories.insert(destination.clone());
            }
            MemberKind::File => {
                container.binary_files.insert(destination.clone(), bytes);
            }
            MemberKind::Symlink => {
                container.artifact_links.insert(destination.clone(), bytes);
            }
        }
        container.native_metadata.insert(destination, metadata);
    }
    let task = container.task.clone();
    inner.log.push(format!("private-root-restored:{task}"));
    Ok(true)
}

pub(super) fn metadata(
    state: &FakeContainerState,
    target: &OwnedTaskIdentity,
    root: &str,
    members: Vec<task_protocol::TransferMember>,
    uid: u32,
    gid: u32,
) -> Result<Vec<PrivateArchiveMember>, TaskRuntimeError> {
    let inner = state.lock();
    let container = inner
        .containers
        .get(&target.resource)
        .ok_or(TaskRuntimeError::Identity)?;
    Ok(members
        .into_iter()
        .map(|member| {
            let path = if member.path == "." {
                root.to_owned()
            } else {
                format!("{root}/{}", member.path)
            };
            match container.native_metadata.get(&path) {
                Some(original) => PrivateArchiveMember {
                    member,
                    ..original.clone()
                },
                None => PrivateArchiveMember {
                    member,
                    modified_seconds: 123,
                    modified_nanoseconds: 456,
                    uid,
                    gid,
                },
            }
        })
        .collect())
}
