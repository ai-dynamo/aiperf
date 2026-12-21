// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Private artifact custody and byte-preserving views over the admitted disk index.

use crate::model::wire::task::protocol::MemberKind;
use crate::runs::trial::archive_normalize::{ArchiveInventory, ByteSpan};
use std::{
    io::{self, Read, Seek, SeekFrom},
    path::PathBuf,
};

#[cfg(any(unix, test))]
pub(crate) mod mtime;

/// Selected Harbor copy route, from a directory probe or its suffix fallback.
/// This value does not claim that the probe succeeded or the copy completed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactKind {
    /// The selected non-directory download route.
    File,
    /// The selected directory download route.
    Directory,
}
impl ArtifactKind {
    pub(crate) const fn from_directory(is_directory: bool) -> Self {
        if is_directory {
            Self::Directory
        } else {
            Self::File
        }
    }
    /// Whether collection selected the directory route, not a probe success claim.
    pub const fn is_directory(self) -> bool {
        matches!(self, Self::Directory)
    }
}

/// Python 3.13 PurePosixPath.suffix treats a final dot as no suffix.
/// POSIX separators and leading/trailing dots are task semantics, not host paths.
pub(crate) fn suffix_kind(source: &str) -> ArtifactKind {
    let name = source
        .rsplit('/')
        .find(|part| !part.is_empty() && *part != ".")
        .unwrap_or("");
    let has_suffix = name
        .rfind('.')
        .is_some_and(|dot| dot != 0 && dot + 1 < name.len());
    ArtifactKind::from_directory(!has_suffix)
}

/// Validated private payloads and a disk-backed byte-exact name/link index.
/// This is trial evidence, not an upload, public report, or extraction authority.
pub struct ArtifactPayload {
    pub(crate) archive: ArchiveInventory,
    pub(crate) is_directory: bool,
}
impl std::fmt::Debug for ArtifactPayload {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ArtifactPayload")
            .field("members", &self.archive.members.len())
            .finish_non_exhaustive()
    }
}

/// Original timestamp representation, retained before route-specific conversion.
/// PAX text stays in the held raw metadata index, never an ambient host path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "format", rename_all = "snake_case", deny_unknown_fields)]
pub enum ArtifactMtime {
    /// The exact twelve tar-header bytes, including signed GNU base-256 values.
    Header {
        /// Original octal or base-256 field; no host timestamp substitution.
        bytes: [u8; 12],
    },
    /// Exact effective PAX mtime text, including its original spelling.
    Pax {
        /// Byte offset within this capture's held metadata index.
        offset: u64,
        /// Length of the original timestamp field, without a corpus ceiling.
        length: u64,
    },
}
impl ArtifactMtime {
    pub(crate) fn span(self) -> Option<ByteSpan> {
        match self {
            Self::Header { .. } => None,
            Self::Pax { offset, length } => Some(ByteSpan { offset, length }),
        }
    }
}

/// One private member's admitted payload range; paths are read separately as bytes.
#[derive(Clone, Copy, Debug)]
pub struct ArtifactMember {
    /// File, directory or raw symlink target payload.
    pub kind: MemberKind,
    /// Authored permission bits, never permissions on a followed host link.
    pub mode: u32,
    /// Original timestamp field. None means the capture did not retain it.
    pub mtime: Option<ArtifactMtime>,
    /// Byte offset in the private payload spool.
    pub offset: u64,
    /// Logical byte length, including sparse holes or raw link target bytes.
    pub length: u64,
    /// SHA-256 of that logical payload.
    pub sha256: [u8; 32],
}
impl ArtifactPayload {
    /// Number of admitted members, without a transfer-frame inventory cap.
    pub fn len(&self) -> usize {
        self.archive.members.len()
    }
    /// Whether no members survived task-side selection/exclusions.
    pub fn is_empty(&self) -> bool {
        self.archive.members.is_empty()
    }
    /// Selected-source kind, independent of whether exclusions removed its root entry.
    pub fn is_directory(&self) -> bool {
        self.is_directory
    }
    /// Independent positional reader retaining the already-open private custody.
    pub fn reader(&self) -> io::Result<crate::runs::trial::ArtifactReader> {
        self.archive.payloads.reader()
    }
    /// Bounded Read/Seek/AsyncRead view of one captured member's logical bytes.
    pub fn member_reader(&self, ordinal: usize) -> io::Result<crate::runs::trial::ArtifactReader> {
        let member = self
            .archive
            .members
            .get(ordinal)
            .ok_or_else(|| io::Error::other("artifact member unavailable"))?;
        self.reader()?.range(member.payload_offset, member.length)
    }
    /// Exact expected spool length, checked independently when persisting members.
    pub fn length(&self) -> io::Result<u64> {
        self.archive.members.iter().try_fold(0u64, |end, member| {
            let next = member
                .payload_offset
                .checked_add(member.length)
                .ok_or_else(|| io::Error::other("artifact offset overflow"))?;
            Ok(end.max(next))
        })
    }
    /// Payload metadata for one ordinal in original archive order.
    pub fn member(&self, ordinal: usize) -> Option<ArtifactMember> {
        self.archive
            .members
            .get(ordinal)
            .map(|member| ArtifactMember {
                kind: member.kind,
                mode: member.mode,
                mtime: member.mtime,
                offset: member.payload_offset,
                length: member.length,
                sha256: member.sha256,
            })
    }
    /// Original effective PAX timestamp bytes over verified positional custody.
    /// Header fields are already present inline in ArtifactMember::mtime.
    pub fn mtime_reader(
        &self,
        ordinal: usize,
    ) -> io::Result<Option<crate::runs::trial::ArtifactReader>> {
        let member = self
            .archive
            .members
            .get(ordinal)
            .ok_or_else(|| io::Error::other("artifact member unavailable"))?;
        member
            .mtime
            .and_then(ArtifactMtime::span)
            .map(|span| self.archive.names.reader()?.range(span.offset, span.length))
            .transpose()
    }

    /// Source-relative path with exact non-UTF-8 bytes preserved on Unix.
    pub fn path(&self, ordinal: usize) -> io::Result<PathBuf> {
        let member = self
            .archive
            .members
            .get(ordinal)
            .ok_or_else(|| io::Error::other("artifact member unavailable"))?;
        bytes_path(self.bytes(member.path)?)
    }
    /// Independent raw tar capture identity, not a claim about task utility origin.
    pub fn capture_identity(&self) -> ([u8; 32], u64) {
        (self.archive.raw_sha256, self.archive.raw_length)
    }
    /// Original unmodified archive name, for a lossless private inventory.
    pub fn raw_path(&self, ordinal: usize) -> io::Result<Vec<u8>> {
        let member = self
            .archive
            .members
            .get(ordinal)
            .ok_or_else(|| io::Error::other("artifact member unavailable"))?;
        self.bytes(member.raw_path)
    }
    /// Raw link target, never resolved in the controller filesystem.
    pub fn link_target(&self, ordinal: usize) -> io::Result<Option<Vec<u8>>> {
        let member = self
            .archive
            .members
            .get(ordinal)
            .ok_or_else(|| io::Error::other("artifact member unavailable"))?;
        member.link_target.map(|span| self.bytes(span)).transpose()
    }
    /// Original preceding-member hardlink reference, preserved as inert metadata.
    pub fn hardlink_target(&self, ordinal: usize) -> io::Result<Option<Vec<u8>>> {
        let member = self
            .archive
            .members
            .get(ordinal)
            .ok_or_else(|| io::Error::other("artifact member unavailable"))?;
        member
            .hardlink_target
            .map(|span| self.bytes(span))
            .transpose()
    }
    fn bytes(&self, span: ByteSpan) -> io::Result<Vec<u8>> {
        let length = usize::try_from(span.length)
            .map_err(|_| io::Error::other("artifact name allocation unavailable"))?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(length)
            .map_err(|_| io::Error::other("artifact name allocation unavailable"))?;
        bytes.resize(length, 0);
        let mut file = self.archive.names.reader()?;
        file.seek(SeekFrom::Start(span.offset))?;
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    }
}

fn bytes_path(bytes: Vec<u8>) -> io::Result<PathBuf> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStringExt;
        Ok(std::ffi::OsString::from_vec(bytes).into())
    }
    #[cfg(not(unix))]
    {
        String::from_utf8(bytes)
            .map(PathBuf::from)
            .map_err(|_| io::Error::other("artifact path cannot be represented on this host"))
    }
}

#[cfg(any(test, feature = "test-util"))]
#[expect(
    clippy::unwrap_used,
    reason = "test-util fixture: a temp-file failure aborts the calling test"
)]
impl ArtifactPayload {
    /// Construct writer-only fixtures; this does not establish task-side tar proof.
    pub fn fixture(
        spool: std::rc::Rc<tempfile::NamedTempFile>,
        members: Vec<crate::model::wire::task::protocol::TransferMember>,
    ) -> Self {
        use crate::runs::trial::archive_normalize::ArchiveMember;
        use std::io::Write;
        let mut names = tempfile::NamedTempFile::new().unwrap();
        let mut offset = 0;
        let mut indexed = Vec::new();
        let is_directory = members
            .first()
            .is_some_and(|m| m.path.is_empty() && m.kind == MemberKind::Dir);
        for member in members {
            let span = ByteSpan {
                offset: names.as_file_mut().stream_position().unwrap(),
                length: member.path.len() as u64,
            };
            names.write_all(member.path.as_bytes()).unwrap();
            let link_target = if member.kind == MemberKind::Symlink {
                let span = ByteSpan {
                    offset: names.as_file_mut().stream_position().unwrap(),
                    length: member.length,
                };
                let mut source = spool.reopen().unwrap();
                source.seek(SeekFrom::Start(offset)).unwrap();
                assert_eq!(
                    io::copy(&mut source.take(member.length), names.as_file_mut()).unwrap(),
                    member.length
                );
                Some(span)
            } else {
                None
            };
            indexed.push(ArchiveMember {
                raw_path: span,
                path: span,
                kind: member.kind,
                mode: member.mode,
                // Writer-only fixtures explicitly author a zero header time;
                // captures without mtime remain None on reload.
                mtime: Some(ArtifactMtime::Header {
                    bytes: *b"00000000000\0",
                }),
                payload_offset: offset,
                length: member.length,
                sha256: member.sha256,
                link_target,
                hardlink_target: None,
            });
            offset += member.length;
        }
        let mut payloads = tempfile::NamedTempFile::new().unwrap();
        io::copy(&mut spool.reopen().unwrap(), payloads.as_file_mut()).unwrap();
        Self {
            archive: ArchiveInventory {
                payloads: crate::runs::trial::artifact::spool::ArtifactSpool::Temporary(payloads),
                names: crate::runs::trial::artifact::spool::ArtifactSpool::Temporary(names),
                members: indexed,
                raw_sha256: [0; 32],
                raw_length: 0,
            },
            is_directory,
        }
    }
}
