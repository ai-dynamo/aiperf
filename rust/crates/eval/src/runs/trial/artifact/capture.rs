// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Write-once private raw artifact custody for the actual verifier/regrade handoff.
//! The outer original trial record owns provenance and the EXPECTED seal.

#[cfg(unix)]
use crate::model::wire::artifact_capture::ArtifactCaptureFileIdentity;
use crate::model::wire::artifact_capture::ArtifactCaptureSeal;
use crate::model::wire::plan::ArtifactSpec;
#[cfg(unix)]
use crate::model::wire::plan::ComposeServiceName;
#[cfg(unix)]
use crate::model::wire::task::protocol::MemberKind;
#[cfg(unix)]
use crate::runs::trial::ArtifactPayload;
use crate::runs::trial::CollectedArtifact;
#[cfg(unix)]
use crate::runs::trial::archive_normalize::{ArchiveMember, ByteSpan};
#[cfg(unix)]
use crate::runs::trial::{ArtifactOutcome, archive_normalize::ArchiveInventory};
#[cfg(unix)]
use serde::{Deserialize, Serialize};
#[cfg(unix)]
use sha2::{Digest, Sha256};
#[cfg(unix)]
use std::io::{Read, Seek, SeekFrom, Write};
use std::{io, path::Path};

/// Matches authenticated original captures to ordered declarations without granting grading authority.
/// Returns whether service/kind provenance remains unrecorded.
pub fn validate_captured_declarations(
    captured: &[CollectedArtifact],
    expected: &[ArtifactSpec],
) -> io::Result<bool> {
    let mut unknown_provenance = false;
    if captured.len() != expected.len() {
        return Err(invalid());
    }
    for (actual, expected) in captured.iter().zip(expected) {
        let presence = actual.declaration.service_presence();
        if presence.is_some() && presence != expected.service_presence() {
            return Err(invalid());
        }
        let expected = expected
            .clone()
            .with_service_presence(presence)
            .map_err(|_| invalid())?;
        if actual.declaration != expected {
            return Err(invalid());
        }
        unknown_provenance |= presence.is_none() || actual.collection_kind.is_none();
    }
    Ok(unknown_provenance)
}

#[cfg(unix)]
const FORMAT: u32 = 1;
#[cfg(unix)]
const DESCRIPTOR: &str = "descriptor.json";
#[cfg(unix)]
const PAYLOADS: &str = "payloads.bin";
#[cfg(unix)]
const NAMES: &str = "names.bin";
#[cfg(unix)]
const CHUNK: usize = 64 * 1024;
fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "private artifact capture integrity failed",
    )
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg(unix)]
struct Descriptor {
    version: u32,
    artifacts: Vec<StoredArtifact>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg(unix)]
struct StoredArtifact {
    declaration: Declaration,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    collection_kind: Option<crate::runs::trial::artifact::payload::ArtifactKind>,
    outcome: Outcome,
    capture: Option<Capture>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg(unix)]
struct Declaration {
    source: String,
    destination: Option<String>,
    exclude: Vec<String>,
    service: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    service_presence: Option<bool>,
    exact_file: bool,
}
#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg(unix)]
enum Outcome {
    Collected,
    Missing,
    Unavailable,
    Refused,
    Unsupported,
    Collision,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg(unix)]
struct Capture {
    is_directory: bool,
    raw_sha256: [u8; 32],
    raw_length: u64,
    payloads: Range,
    names: Range,
    members: Vec<Member>,
}
#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg(unix)]
struct Range {
    offset: u64,
    length: u64,
}
#[cfg(unix)]
impl Range {
    fn valid(self, bound: u64) -> io::Result<()> {
        if self
            .offset
            .checked_add(self.length)
            .is_none_or(|end| end > bound)
        {
            return Err(invalid());
        }
        Ok(())
    }
}
#[cfg(unix)]
impl From<ByteSpan> for Range {
    fn from(value: ByteSpan) -> Self {
        Self {
            offset: value.offset,
            length: value.length,
        }
    }
}
#[cfg(unix)]
impl From<Range> for ByteSpan {
    fn from(value: Range) -> Self {
        Self {
            offset: value.offset,
            length: value.length,
        }
    }
}
#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg(unix)]
enum Kind {
    File,
    Directory,
    Symlink,
}
#[cfg(unix)]
impl From<MemberKind> for Kind {
    fn from(value: MemberKind) -> Self {
        match value {
            MemberKind::File => Self::File,
            MemberKind::Dir => Self::Directory,
            MemberKind::Symlink => Self::Symlink,
        }
    }
}
#[cfg(unix)]
impl From<Kind> for MemberKind {
    fn from(value: Kind) -> Self {
        match value {
            Kind::File => Self::File,
            Kind::Directory => Self::Dir,
            Kind::Symlink => Self::Symlink,
        }
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg(unix)]
struct Member {
    raw_path: Range,
    path: Range,
    kind: Kind,
    mode: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mtime: Option<crate::runs::trial::artifact::payload::ArtifactMtime>,
    offset: u64,
    length: u64,
    sha256: [u8; 32],
    link_target: Option<Range>,
    hardlink_target: Option<Range>,
}
#[cfg(unix)]
impl Member {
    fn stored(value: &ArchiveMember) -> Self {
        Self {
            raw_path: value.raw_path.into(),
            path: value.path.into(),
            kind: value.kind.into(),
            mode: value.mode,
            mtime: value.mtime,
            offset: value.payload_offset,
            length: value.length,
            sha256: value.sha256,
            link_target: value.link_target.map(Into::into),
            hardlink_target: value.hardlink_target.map(Into::into),
        }
    }
    fn admitted(self, names: u64, payloads: u64) -> io::Result<ArchiveMember> {
        self.raw_path.valid(names)?;
        self.path.valid(names)?;
        if let Some(span) = self
            .mtime
            .and_then(crate::runs::trial::artifact::payload::ArtifactMtime::span)
        {
            Range::from(span).valid(names)?;
        }
        Range {
            offset: self.offset,
            length: self.length,
        }
        .valid(payloads)?;
        if let Some(span) = self.link_target {
            span.valid(names)?;
        }
        if let Some(span) = self.hardlink_target {
            span.valid(names)?;
        }
        let kind: MemberKind = self.kind.into();
        if self.mode & !0o7777 != 0
            || (kind == MemberKind::Dir
                && (self.length != 0
                    || self.sha256 != [0; 32]
                    || self.link_target.is_some()
                    || self.hardlink_target.is_some()))
            || (kind == MemberKind::Symlink && self.link_target.is_none())
            || (kind == MemberKind::File && self.link_target.is_some())
        {
            return Err(invalid());
        }
        Ok(ArchiveMember {
            raw_path: self.raw_path.into(),
            path: self.path.into(),
            kind,
            mode: self.mode,
            mtime: self.mtime,
            payload_offset: self.offset,
            length: self.length,
            sha256: self.sha256,
            link_target: self.link_target.map(Into::into),
            hardlink_target: self.hardlink_target.map(Into::into),
        })
    }
}
#[cfg(unix)]
impl Declaration {
    fn stored(value: &ArtifactSpec) -> Self {
        Self {
            source: value.source().into(),
            destination: value.destination().map(str::to_owned),
            exclude: value.exclude().to_vec(),
            service: value.service().into(),
            service_presence: value.service_presence(),
            exact_file: value.is_exact_file(),
        }
    }
    fn admitted(self) -> io::Result<ArtifactSpec> {
        if self.source.contains('\0')
            || self
                .destination
                .as_ref()
                .is_some_and(|path| path.contains('\0'))
            || self.exclude.iter().any(|value| value.contains('\0'))
        {
            return Err(invalid());
        }
        let service = ComposeServiceName::parse(&self.service).map_err(|_| invalid())?;
        let declaration = if self.exact_file {
            if self.destination.is_some() || !self.exclude.is_empty() {
                return Err(invalid());
            }
            ArtifactSpec::exact_file_for_service(self.source, service)
        } else {
            ArtifactSpec::collected_for_service(
                self.source,
                self.destination,
                self.exclude,
                service,
            )
        };
        declaration
            .with_service_presence(self.service_presence)
            .map_err(|_| invalid())
    }
}

/// Durably install fixed private leaves below verification-input/artifacts once.
/// The caller must durably publish the returned seal in its original typed input
/// record BEFORE frozen-environment release or verifier handoff; the codec does
/// not do that for it. Non-verifying terminal trials may already be closed.
pub fn persist_raw_artifacts(
    trial_dir: &Path,
    artifacts: &[CollectedArtifact],
) -> io::Result<ArtifactCaptureSeal> {
    #[cfg(not(unix))]
    {
        let _ = (trial_dir, artifacts);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "private capture directory custody unavailable",
        ))
    }
    #[cfg(unix)]
    {
        persist(&Directory::open(trial_dir)?, artifacts)
    }
}

/// Reload ONLY against the expected seal obtained from the original outer record.
/// Missing/corrupt files are errors, never discovery of a replacement or empty set.
/// All returned readers retain verified open descriptors, not reopened host paths.
pub fn reload_raw_artifacts(
    trial_dir: &Path,
    expected: &ArtifactCaptureSeal,
) -> io::Result<Vec<CollectedArtifact>> {
    #[cfg(not(unix))]
    {
        let _ = (trial_dir, expected);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "private capture directory custody unavailable",
        ))
    }
    #[cfg(unix)]
    {
        if expected.version != FORMAT {
            return Err(invalid());
        }
        reload(&Directory::open(trial_dir)?, expected)
    }
}

#[cfg(unix)]
use crate::runs::trial::artifact::tree::unix::Directory;
#[cfg(unix)]
fn private(directory: &Directory) -> io::Result<()> {
    use std::os::unix::fs::MetadataExt;
    let metadata = directory.0.metadata()?;
    // SAFETY: geteuid has no arguments or borrowed memory.
    if !metadata.is_dir()
        || metadata.mode() & 0o077 != 0
        || metadata.uid() != unsafe { libc::geteuid() }
    {
        return Err(invalid());
    }
    Ok(())
}
#[cfg(unix)]
fn verification_input(trial: &Directory, create: bool) -> io::Result<Directory> {
    use std::ffi::OsStr;
    let leaf = OsStr::new("verification-input");
    let directory = if create && trial.metadata(leaf)?.is_none() {
        trial.mkdir(leaf, 0o700)?
    } else {
        trial.child(leaf)?
    };
    private(&directory)?;
    Ok(directory)
}
#[cfg(unix)]
struct Stage {
    parent: Directory,
    directory: Directory,
    name: std::ffi::OsString,
    installed: bool,
}
#[cfg(unix)]
impl Drop for Stage {
    #[allow(
        clippy::unnecessary_cast,
        reason = "libc stat field types vary across Unix targets."
    )]
    fn drop(&mut self) {
        use std::os::unix::fs::MetadataExt;
        if self.installed {
            return;
        }
        for leaf in [DESCRIPTOR, PAYLOADS, NAMES] {
            let _ = self.directory.unlink(std::ffi::OsStr::new(leaf));
        }
        if let (Ok(Some(stat)), Ok(metadata)) = (
            self.parent.metadata(&self.name),
            self.directory.0.metadata(),
        ) && stat.st_dev as u64 == metadata.dev()
            && stat.st_ino as u64 == metadata.ino()
        {
            let _ = self.parent.remove_directory(&self.name);
        }
    }
}
#[cfg(unix)]
struct SpoolWriter {
    file: std::fs::File,
    hash: Sha256,
    length: u64,
}
#[cfg(unix)]
impl SpoolWriter {
    fn append(&mut self, mut reader: crate::runs::trial::ArtifactReader) -> io::Result<Range> {
        let length = reader.length()?;
        let offset = self.length;
        let mut remaining = length;
        let mut bytes = [0; CHUNK];
        while remaining > 0 {
            let count = remaining.min(bytes.len() as u64) as usize;
            reader.read_exact(&mut bytes[..count])?;
            if bytes[..count].iter().all(|byte| *byte == 0) {
                self.file.seek(SeekFrom::Current(count as i64))?;
            } else {
                self.file.write_all(&bytes[..count])?;
            }
            self.hash.update(&bytes[..count]);
            self.length = self.length.checked_add(count as u64).ok_or_else(invalid)?;
            remaining -= count as u64;
        }
        self.file.set_len(self.length)?;
        Ok(Range { offset, length })
    }
    fn finish(self) -> io::Result<ArtifactCaptureFileIdentity> {
        self.file.sync_all()?;
        Ok(ArtifactCaptureFileIdentity {
            length: self.length,
            sha256: self.hash.finalize().into(),
        })
    }
}
#[cfg(unix)]
struct HashWriter<'a> {
    file: &'a mut std::fs::File,
    hash: Sha256,
    length: u64,
}
#[cfg(unix)]
impl Write for HashWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let count = self.file.write(bytes)?;
        self.length = self.length.checked_add(count as u64).ok_or_else(invalid)?;
        self.hash.update(&bytes[..count]);
        Ok(count)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}
#[cfg(unix)]
fn persist(trial: &Directory, artifacts: &[CollectedArtifact]) -> io::Result<ArtifactCaptureSeal> {
    use std::ffi::{OsStr, OsString};
    let parent = verification_input(trial, true)?;
    if parent.metadata(OsStr::new("artifacts"))?.is_some() {
        return Err(io::Error::from(io::ErrorKind::AlreadyExists));
    }
    let (name, directory) = aiperf_core::fsio::staging_name::create_staged("artifacts", |name| {
        parent.mkdir(OsStr::new(name), 0o700)
    })?;
    let mut stage = Stage {
        directory,
        parent: parent.clone()?,
        name: OsString::from(name),
        installed: false,
    };
    let mut payloads = SpoolWriter {
        file: stage.directory.create_file(OsStr::new(PAYLOADS))?,
        hash: Sha256::new(),
        length: 0,
    };
    let mut names = SpoolWriter {
        file: stage.directory.create_file(OsStr::new(NAMES))?,
        hash: Sha256::new(),
        length: 0,
    };
    let mut stored = Vec::new();
    stored
        .try_reserve_exact(artifacts.len())
        .map_err(io::Error::other)?;
    let mut member_count = 0u64;
    for artifact in artifacts {
        if let (Some(kind), ArtifactOutcome::Collected { payload }) =
            (artifact.collection_kind, &artifact.outcome)
            && kind.is_directory() != payload.is_directory()
        {
            return Err(invalid());
        }
        let (outcome, capture) = match &artifact.outcome {
            ArtifactOutcome::Collected { payload } => {
                validate_payload(payload)?;
                let mut members = Vec::new();
                members
                    .try_reserve_exact(payload.len())
                    .map_err(io::Error::other)?;
                members.extend(payload.archive.members.iter().map(Member::stored));
                member_count = member_count
                    .checked_add(u64::try_from(members.len()).map_err(|_| invalid())?)
                    .ok_or_else(invalid)?;
                let capture = Capture {
                    is_directory: payload.is_directory(),
                    raw_sha256: payload.archive.raw_sha256,
                    raw_length: payload.archive.raw_length,
                    payloads: payloads.append(payload.reader()?)?,
                    names: names.append(payload.archive.names.reader()?)?,
                    members,
                };
                (Outcome::Collected, Some(capture))
            }
            ArtifactOutcome::Missing => (Outcome::Missing, None),
            ArtifactOutcome::Unsupported => (Outcome::Unsupported, None),
            ArtifactOutcome::Unavailable => (Outcome::Unavailable, None),
            ArtifactOutcome::Refused => (Outcome::Refused, None),
            ArtifactOutcome::Collision => (Outcome::Collision, None),
        };
        stored.push(StoredArtifact {
            declaration: Declaration::stored(&artifact.declaration),
            collection_kind: artifact.collection_kind,
            outcome,
            capture,
        });
    }
    let payloads = payloads.finish()?;
    let names = names.finish()?;
    let descriptor = Descriptor {
        version: FORMAT,
        artifacts: stored,
    };
    let mut file = stage.directory.create_file(OsStr::new(DESCRIPTOR))?;
    let mut writer = HashWriter {
        file: &mut file,
        hash: Sha256::new(),
        length: 0,
    };
    serde_json::to_writer(&mut writer, &descriptor).map_err(io::Error::other)?;
    writer.flush()?;
    let identity = ArtifactCaptureFileIdentity {
        length: writer.length,
        sha256: writer.hash.finalize().into(),
    };
    file.sync_all()?;
    stage.directory.sync()?;
    parent.install_directory(&stage.name, OsStr::new("artifacts"))?;
    // Disarm cleanup only after full atomic installation. The original stage
    // directory descriptor now refers to the installed completed capture.
    stage.installed = true;
    parent.sync()?;
    trial.sync()?;
    Ok(ArtifactCaptureSeal {
        version: FORMAT,
        artifacts: u64::try_from(artifacts.len()).map_err(|_| invalid())?,
        members: member_count,
        descriptor: identity,
        payloads,
        names,
    })
}
#[cfg(unix)]
fn validate_payload(payload: &ArtifactPayload) -> io::Result<()> {
    let payload_length = payload.reader()?.length()?;
    let names_length = payload.archive.names.reader()?.length()?;
    if payload_length != payload.length()? {
        return Err(invalid());
    }
    if !payload.is_directory()
        && (payload.len() != 1 || payload.archive.members[0].kind == MemberKind::Dir)
    {
        return Err(invalid());
    }
    let mut validated = std::collections::BTreeSet::new();
    for member in &payload.archive.members {
        Member::stored(member).admitted(names_length, payload_length)?;
        validate_path(payload, member.path)?;
        if payload.is_directory() && member.kind != MemberKind::Dir && member.path.length == 0 {
            return Err(invalid());
        }
        if member.kind != MemberKind::Dir
            && validated.insert((member.payload_offset, member.length, member.sha256))
        {
            let mut reader = payload.reader()?;
            reader.seek(SeekFrom::Start(member.payload_offset))?;
            let identity = digest(&mut reader.take(member.length))?;
            if identity.length != member.length || identity.sha256 != member.sha256 {
                return Err(invalid());
            }
        }
        if let Some(span) = member.hardlink_target {
            validate_target(payload, span)?;
        }
        if let Some(span) = member.link_target {
            validate_target(payload, span)?;
            let mut reader = payload.archive.names.reader()?;
            reader.seek(SeekFrom::Start(span.offset))?;
            let identity = digest(&mut reader.take(span.length))?;
            if identity.length != member.length || identity.sha256 != member.sha256 {
                return Err(invalid());
            }
        }
    }
    Ok(())
}
#[cfg(unix)]
fn validate_target(payload: &ArtifactPayload, span: ByteSpan) -> io::Result<()> {
    if span.length == 0 {
        return Err(invalid());
    }
    let mut reader = payload.archive.names.reader()?;
    reader.seek(SeekFrom::Start(span.offset))?;
    let mut reader = reader.take(span.length);
    let mut bytes = [0; CHUNK];
    loop {
        let count = reader.read(&mut bytes)?;
        if count == 0 {
            break;
        }
        if bytes[..count].contains(&0) {
            return Err(invalid());
        }
    }
    if reader.limit() != 0 {
        return Err(invalid());
    }
    Ok(())
}
#[cfg(unix)]
fn validate_path(payload: &ArtifactPayload, span: ByteSpan) -> io::Result<()> {
    let mut reader = payload.archive.names.reader()?;
    reader.seek(SeekFrom::Start(span.offset))?;
    let mut reader = reader.take(span.length);
    let mut bytes = [0; CHUNK];
    let mut first = [0; 2];
    let mut component = 0u64;
    let mut seen = false;
    loop {
        let count = reader.read(&mut bytes)?;
        if count == 0 {
            break;
        }
        for &byte in &bytes[..count] {
            if byte == 0 {
                return Err(invalid());
            }
            seen = true;
            if byte == b'/' {
                if component == 0
                    || (component == 1 && first[0] == b'.')
                    || (component == 2 && first == *b"..")
                {
                    return Err(invalid());
                }
                component = 0;
                first = [0; 2];
            } else {
                if component < 2 {
                    first[component as usize] = byte;
                }
                component = component.checked_add(1).ok_or_else(invalid)?;
            }
        }
    }
    if reader.limit() != 0
        || (seen
            && (component == 0
                || (component == 1 && first[0] == b'.')
                || (component == 2 && first == *b"..")))
    {
        return Err(invalid());
    }
    Ok(())
}
#[cfg(unix)]
fn digest(reader: &mut impl Read) -> io::Result<ArtifactCaptureFileIdentity> {
    let mut hash = Sha256::new();
    let mut length = 0u64;
    let mut bytes = [0; CHUNK];
    loop {
        let count = reader.read(&mut bytes)?;
        if count == 0 {
            break;
        }
        hash.update(&bytes[..count]);
        length = length.checked_add(count as u64).ok_or_else(invalid)?;
    }
    Ok(ArtifactCaptureFileIdentity {
        length,
        sha256: hash.finalize().into(),
    })
}
#[cfg(unix)]
fn verified(
    directory: &Directory,
    leaf: &str,
    expected: &ArtifactCaptureFileIdentity,
) -> io::Result<std::fs::File> {
    use std::ffi::OsStr;
    use std::os::unix::fs::MetadataExt;
    let file = directory.regular(OsStr::new(leaf), false)?;
    let metadata = file.metadata()?;
    // SAFETY: geteuid is a read-only process identity query.
    if metadata.len() != expected.length
        || metadata.mode() & 0o077 != 0
        || metadata.uid() != unsafe { libc::geteuid() }
    {
        return Err(invalid());
    }
    let mut reader = crate::runs::trial::artifact::spool::ArtifactSpool::Retained {
        file: std::sync::Arc::new(file.try_clone()?),
        offset: 0,
        length: expected.length,
    }
    .reader()?;
    if digest(&mut reader)? != *expected {
        return Err(invalid());
    }
    Ok(file)
}
#[cfg(unix)]
fn reload(trial: &Directory, expected: &ArtifactCaptureSeal) -> io::Result<Vec<CollectedArtifact>> {
    use crate::runs::trial::artifact::spool::ArtifactSpool;
    use std::{ffi::OsStr, sync::Arc};
    if expected.version != FORMAT {
        return Err(invalid());
    }
    let parent = verification_input(trial, false)?;
    let directory = parent.child(OsStr::new("artifacts"))?;
    private(&directory)?;
    let descriptor = verified(&directory, DESCRIPTOR, &expected.descriptor)?;
    let payloads = Arc::new(verified(&directory, PAYLOADS, &expected.payloads)?);
    let names = Arc::new(verified(&directory, NAMES, &expected.names)?);
    let reader = ArtifactSpool::Retained {
        file: Arc::new(descriptor),
        offset: 0,
        length: expected.descriptor.length,
    }
    .reader()?;
    let descriptor: Descriptor = serde_json::from_reader(reader).map_err(|_| invalid())?;
    if descriptor.version != FORMAT
        || u64::try_from(descriptor.artifacts.len()).map_err(|_| invalid())? != expected.artifacts
    {
        return Err(invalid());
    }
    let mut result = Vec::new();
    result
        .try_reserve_exact(descriptor.artifacts.len())
        .map_err(io::Error::other)?;
    let mut member_count = 0u64;
    for artifact in descriptor.artifacts {
        let declaration = artifact.declaration.admitted()?;
        let outcome = match (artifact.outcome, artifact.capture) {
            (Outcome::Collected, Some(capture)) => {
                capture.payloads.valid(expected.payloads.length)?;
                capture.names.valid(expected.names.length)?;
                let mut members = Vec::new();
                members
                    .try_reserve_exact(capture.members.len())
                    .map_err(io::Error::other)?;
                member_count = member_count
                    .checked_add(u64::try_from(capture.members.len()).map_err(|_| invalid())?)
                    .ok_or_else(invalid)?;
                for member in capture.members {
                    members.push(member.admitted(capture.names.length, capture.payloads.length)?);
                }
                let payload = ArtifactPayload {
                    is_directory: capture.is_directory,
                    archive: ArchiveInventory {
                        payloads: ArtifactSpool::Retained {
                            file: payloads.clone(),
                            offset: capture.payloads.offset,
                            length: capture.payloads.length,
                        },
                        names: ArtifactSpool::Retained {
                            file: names.clone(),
                            offset: capture.names.offset,
                            length: capture.names.length,
                        },
                        members,
                        raw_sha256: capture.raw_sha256,
                        raw_length: capture.raw_length,
                    },
                };
                validate_payload(&payload)?;
                ArtifactOutcome::Collected {
                    payload: std::sync::Arc::new(payload),
                }
            }
            (Outcome::Missing, None) => ArtifactOutcome::Missing,
            (Outcome::Unsupported, None) => ArtifactOutcome::Unsupported,
            (Outcome::Unavailable, None) => ArtifactOutcome::Unavailable,
            (Outcome::Refused, None) => ArtifactOutcome::Refused,
            (Outcome::Collision, None) => ArtifactOutcome::Collision,
            _ => return Err(invalid()),
        };
        if let (Some(kind), ArtifactOutcome::Collected { payload }) =
            (artifact.collection_kind, &outcome)
            && kind.is_directory() != payload.is_directory()
        {
            return Err(invalid());
        }
        result.push(CollectedArtifact {
            declaration,
            collection_kind: artifact.collection_kind,
            outcome,
        });
    }
    if member_count != expected.members {
        return Err(invalid());
    }
    Ok(result)
}

/// Uses original held trial-directory custody without reopening a pathname.
pub fn persist_raw_artifacts_at(
    trial_dir: &std::fs::File,
    artifacts: &[CollectedArtifact],
) -> io::Result<ArtifactCaptureSeal> {
    #[cfg(not(unix))]
    {
        let _ = (trial_dir, artifacts);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "private capture directory custody unavailable",
        ))
    }
    #[cfg(unix)]
    {
        persist(&Directory(trial_dir.try_clone()?), artifacts)
    }
}

/// Uses original held trial-directory custody without reopening a pathname.
pub fn reload_raw_artifacts_at(
    trial_dir: &std::fs::File,
    expected: &ArtifactCaptureSeal,
) -> io::Result<Vec<CollectedArtifact>> {
    #[cfg(not(unix))]
    {
        let _ = (trial_dir, expected);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "private capture directory custody unavailable",
        ))
    }
    #[cfg(unix)]
    {
        reload(&Directory(trial_dir.try_clone()?), expected)
    }
}

#[cfg(all(test, unix))]
#[expect(
    clippy::unwrap_used,
    clippy::panic,
    clippy::unreachable,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod tests;
