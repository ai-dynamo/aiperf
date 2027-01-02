// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Captured source archives lowered into framed no-follow installs, never task tar.

use std::{
    collections::BTreeSet,
    io::Cursor,
    ops::Range,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
};

use crate::model::wire::task::protocol::{InstallRequest, MemberKind, TransferMember};
use crate::model::wire::task::runtime::{TaskCommandContext, TaskRuntimeError};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncRead, ReadBuf};

use super::super::LocalBoxFuture;
use super::TaskRuntime;
use crate::execution::Deadline;

struct Member {
    wire: TransferMember,
    payload: Range<usize>,
}

impl TaskRuntime {
    /// Install every admitted source entry using framed inventory/digest authority.
    /// Source limits belong to acquisition; request batching must not narrow them.
    pub fn install_source_archive<'a>(
        &'a self,
        archive: Arc<[u8]>,
        destination: &'a str,
        owner: &'a TaskCommandContext,
        deadline: &'a Deadline,
    ) -> LocalBoxFuture<'a, Result<(), TaskRuntimeError>> {
        Box::pin(async move {
            let (root, name) = destination
                .rsplit_once('/')
                .ok_or(TaskRuntimeError::Admission)?;
            if name.is_empty() {
                return Err(TaskRuntimeError::Admission);
            }
            let root = if root.is_empty() { "/" } else { root };
            let members = decode(&archive, name)?;
            install_members(self, archive, root, owner, deadline, members).await
        })
    }

    /// Install a captured directory's contents into the effective container cwd,
    /// including `/`, without inventing an extra directory or installing `.`.
    /// The ordinary framed install keeps its no-follow and authority protections.
    pub fn install_source_archive_contents<'a>(
        &'a self,
        archive: Arc<[u8]>,
        destination: &'a str,
        owner: &'a TaskCommandContext,
        deadline: &'a Deadline,
    ) -> LocalBoxFuture<'a, Result<(), TaskRuntimeError>> {
        Box::pin(async move {
            deadline
                .remaining()
                .map_err(|_| TaskRuntimeError::Deadline)?;
            InstallRequest {
                replace_directories: Vec::new(),
                root: destination.into(),
                uid: owner.uid,
                gid: owner.gid,
                members: Vec::new(),
            }
            .encode()
            .map_err(|_| TaskRuntimeError::Admission)?;
            let members = decode_contents(&archive)?;
            install_members(self, archive, destination, owner, deadline, members).await
        })
    }
}

async fn install_members(
    task: &TaskRuntime,
    archive: Arc<[u8]>,
    root: &str,
    owner: &TaskCommandContext,
    deadline: &Deadline,
    members: Vec<Member>,
) -> Result<(), TaskRuntimeError> {
    let mut batch = Vec::new();
    for member in members {
        deadline
            .remaining()
            .map_err(|_| TaskRuntimeError::Deadline)?;
        let mut request = InstallRequest {
            replace_directories: Vec::new(),
            root: root.into(),
            uid: owner.uid,
            gid: owner.gid,
            members: batch
                .iter()
                .map(|member: &Member| member.wire.clone())
                .collect(),
        };
        request.members.push(member.wire.clone());
        if request.encode().is_err() && !batch.is_empty() {
            install_batch(
                task,
                &archive,
                root,
                owner,
                std::mem::take(&mut batch),
                deadline,
            )
            .await?;
        }
        // A single inadmissible member is a real wire capability error,
        // never silently skipped or truncated.
        InstallRequest {
            replace_directories: Vec::new(),
            root: root.into(),
            uid: owner.uid,
            gid: owner.gid,
            members: vec![member.wire.clone()],
        }
        .encode()
        .map_err(|_| TaskRuntimeError::Admission)?;
        batch.push(member);
    }
    if !batch.is_empty() {
        install_batch(task, &archive, root, owner, batch, deadline).await?;
    }
    Ok(())
}

async fn install_batch(
    task: &TaskRuntime,
    archive: &Arc<[u8]>,
    root: &str,
    owner: &TaskCommandContext,
    members: Vec<Member>,
    deadline: &Deadline,
) -> Result<(), TaskRuntimeError> {
    let request = InstallRequest {
        replace_directories: Vec::new(),
        root: root.into(),
        uid: owner.uid,
        gid: owner.gid,
        members: members.iter().map(|member| member.wire.clone()).collect(),
    };
    let payload = ArchivePayload {
        archive: archive.clone(),
        ranges: members
            .into_iter()
            .filter(|member| member.wire.kind == MemberKind::File)
            .map(|member| member.payload)
            .collect(),
        current: 0,
        offset: 0,
    };
    let receipt = task.install(request, Box::new(payload), deadline).await?;
    if receipt.identity() != &task.identity() {
        return Err(TaskRuntimeError::Identity);
    }
    Ok(())
}

fn decode(bytes: &[u8], destination: &str) -> Result<Vec<Member>, TaskRuntimeError> {
    decode_into(bytes, Some(destination))
}

fn decode_contents(bytes: &[u8]) -> Result<Vec<Member>, TaskRuntimeError> {
    decode_into(bytes, None)
}

fn decode_into(bytes: &[u8], destination: Option<&str>) -> Result<Vec<Member>, TaskRuntimeError> {
    let mut archive = tar::Archive::new(Cursor::new(bytes));
    let mut names = BTreeSet::new();
    let mut files = Vec::new();
    let mut directories = Vec::new();
    for entry in archive.entries().map_err(|_| TaskRuntimeError::Protocol)? {
        let entry = entry.map_err(|_| TaskRuntimeError::Protocol)?;
        let path = entry.path().map_err(|_| TaskRuntimeError::Protocol)?;
        let relative = path
            .to_str()
            .ok_or(TaskRuntimeError::Protocol)?
            .trim_end_matches('/');
        if destination.is_none() && relative == "." {
            if !entry.header().entry_type().is_dir() || !names.insert(String::new()) {
                return Err(TaskRuntimeError::Protocol);
            }
            continue;
        }
        let path = match destination {
            Some(destination) if relative == "." => destination.to_owned(),
            Some(destination) => format!("{destination}/{relative}"),
            None => relative.to_owned(),
        };
        if !names.insert(path.clone()) {
            return Err(TaskRuntimeError::Protocol);
        }
        let kind = if entry.header().entry_type().is_dir() {
            MemberKind::Dir
        } else if entry.header().entry_type().is_file() {
            MemberKind::File
        } else {
            return Err(TaskRuntimeError::Unsupported);
        };
        let start =
            usize::try_from(entry.raw_file_position()).map_err(|_| TaskRuntimeError::Protocol)?;
        let length = entry.size();
        let end = start
            .checked_add(usize::try_from(length).map_err(|_| TaskRuntimeError::Protocol)?)
            .ok_or(TaskRuntimeError::Protocol)?;
        let payload = bytes.get(start..end).ok_or(TaskRuntimeError::Protocol)?;
        let member = Member {
            wire: TransferMember {
                path,
                kind,
                mode: entry
                    .header()
                    .mode()
                    .map_err(|_| TaskRuntimeError::Protocol)?,
                length: if kind == MemberKind::File { length } else { 0 },
                sha256: if kind == MemberKind::File {
                    Sha256::digest(payload).into()
                } else {
                    [0; 32]
                },
            },
            payload: start..end,
        };
        InstallRequest {
            replace_directories: Vec::new(),
            root: "/".into(),
            uid: 0,
            gid: 0,
            members: vec![member.wire.clone()],
        }
        .encode()
        .map_err(|_| TaskRuntimeError::Protocol)?;
        if kind == MemberKind::Dir {
            directories.push(member);
        } else {
            files.push(member);
        }
    }
    // Install files first; final directory modes must not prevent later batches
    // from creating descendants. The helper creates parents descriptor-relatively.
    directories.sort_by_key(|member| std::cmp::Reverse(member.wire.path.len()));
    files.extend(directories);
    Ok(files)
}

struct ArchivePayload {
    archive: Arc<[u8]>,
    ranges: Vec<Range<usize>>,
    current: usize,
    offset: usize,
}

impl AsyncRead for ArchivePayload {
    fn poll_read(
        mut self: Pin<&mut Self>,
        _: &mut Context<'_>,
        buffer: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        while buffer.remaining() > 0 && self.current < self.ranges.len() {
            let range = &self.ranges[self.current];
            let start = range.start + self.offset;
            let end = range.end;
            let count = (end - start).min(buffer.remaining());
            buffer.put_slice(&self.archive[start..start + count]);
            self.offset += count;
            if start + count == end {
                self.current += 1;
                self.offset = 0;
            }
        }
        Poll::Ready(Ok(()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn archive() -> Vec<u8> {
        let mut builder = tar::Builder::new(Vec::new());
        for (name, kind, mode, bytes) in [
            (".", tar::EntryType::Directory, 0o755, &b""[..]),
            ("empty", tar::EntryType::Directory, 0o700, &b""[..]),
            ("tool", tar::EntryType::Regular, 0o755, &b"#!/bin/sh\n"[..]),
            ("data", tar::EntryType::Regular, 0o640, &b"\0binary\xff"[..]),
        ] {
            let mut header = tar::Header::new_gnu();
            header.set_entry_type(kind);
            header.set_mode(mode);
            header.set_size(bytes.len() as u64);
            header.set_cksum();
            builder.append_data(&mut header, name, bytes).unwrap();
        }
        builder.into_inner().unwrap()
    }

    #[tokio::test]
    async fn captured_archive_preserves_all_bytes_modes_and_empty_directories() {
        let archive: Arc<[u8]> = Arc::from(archive());
        let members = decode(&archive, "environment").unwrap();
        assert_eq!(members.len(), 4);
        assert_eq!(members[0].wire.path, "environment/tool");
        assert_eq!(members[0].wire.mode, 0o755);
        assert_eq!(members[1].wire.mode, 0o640);
        assert_eq!(members[2].wire.path, "environment/empty");
        assert_eq!(members[2].wire.mode, 0o700);
        assert_eq!(members[3].wire.path, "environment");
        let ranges = members
            .iter()
            .filter(|member| member.wire.kind == MemberKind::File)
            .map(|member| member.payload.clone())
            .collect();
        let mut payload = ArchivePayload {
            archive,
            ranges,
            current: 0,
            offset: 0,
        };
        let mut output = Vec::new();
        tokio::io::AsyncReadExt::read_to_end(&mut payload, &mut output)
            .await
            .unwrap();
        assert_eq!(output, b"#!/bin/sh\n\0binary\xff");
    }

    #[tokio::test]
    async fn contents_inventory_preserves_binary_modes_without_installing_the_archive_root() {
        let archive: Arc<[u8]> = Arc::from(archive());
        let members = decode_contents(&archive).unwrap();
        assert_eq!(members.len(), 3);
        assert_eq!(members[0].wire.path, "tool");
        assert_eq!(members[0].wire.mode, 0o755);
        assert_eq!(members[1].wire.path, "data");
        assert_eq!(members[1].wire.mode, 0o640);
        assert_eq!(members[2].wire.path, "empty");
        assert_eq!(members[2].wire.mode, 0o700);
        for root in ["/", "/actual/image-workdir"] {
            InstallRequest {
                replace_directories: Vec::new(),
                root: root.into(),
                uid: 0,
                gid: 0,
                members: members.iter().map(|member| member.wire.clone()).collect(),
            }
            .encode()
            .unwrap();
        }
        let ranges = members
            .iter()
            .filter(|member| member.wire.kind == MemberKind::File)
            .map(|member| member.payload.clone())
            .collect();
        let mut payload = ArchivePayload {
            archive,
            ranges,
            current: 0,
            offset: 0,
        };
        let mut bytes = Vec::new();
        tokio::io::AsyncReadExt::read_to_end(&mut payload, &mut bytes)
            .await
            .unwrap();
        assert_eq!(bytes, b"#!/bin/sh\n\0binary\xff");
    }

    #[test]
    fn contents_root_entry_must_be_a_unique_directory() {
        for kinds in [
            vec![tar::EntryType::Regular],
            vec![tar::EntryType::Directory, tar::EntryType::Directory],
        ] {
            let mut builder = tar::Builder::new(Vec::new());
            for kind in kinds {
                let mut header = tar::Header::new_gnu();
                header.set_entry_type(kind);
                header.set_mode(0o755);
                header.set_size(0);
                header.set_cksum();
                builder.append_data(&mut header, ".", &b""[..]).unwrap();
            }
            assert!(matches!(
                decode_contents(&builder.into_inner().unwrap()),
                Err(TaskRuntimeError::Protocol)
            ));
        }
    }

    #[test]
    fn source_archive_cannot_install_through_an_escaping_destination() {
        assert!(matches!(
            decode(&archive(), "../escape"),
            Err(TaskRuntimeError::Protocol)
        ));
    }
}
