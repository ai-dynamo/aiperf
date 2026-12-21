// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Private staging and held-destination publication of projected native artifacts.
//! Original raw continuation remains with the invoking provider, never this sink.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{self, Read, Write};
#[cfg(unix)]
use std::path::Path;

use crate::execution::task_runtime::{CommandOutputSpool, LocalBoxFuture, PrivateRootArchive};
use crate::model::wire::task::protocol::{MemberKind, PrivateArchiveMember, validate_members};
use aiperf_core::model::exchange::redact::SecretValues;
use aiperf_results::report::io::redact_stream::{
    ProjectionFormat, ProjectionObservation, project_member,
};
use serde::Serialize;
use sha2::{Digest as _, Sha256};

use super::invocation::archive::{
    ProviderArchiveError, ProviderArchiveObservations, ProviderArchiveSelection,
    ProviderArchiveSink,
};
use super::public_output::{self, PublicOutputKind, StructuralProjectionLoss};

const ARCHIVE: &str = "provider-native.tar";
const MANIFEST: &str = "provider-native.json";

#[cfg(all(test, unix))]
#[expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod tests;

/// Public artifact sink borrowing the original destination descriptor. Construction
/// performs no I/O, so staging failure cannot bypass original-root retirement.
pub struct ProviderArtifactArchive<'a> {
    destination: Option<&'a File>,
    secrets: SecretValues,
    refusal: Option<ProviderArchiveError>,
    #[cfg(any(test, feature = "test-util"))]
    fail_publication: bool,
    stage: Stage,
}

#[derive(Default)]
struct Stage {
    file: Option<File>,
    bytes: u64,
    members: Vec<Member>,
    outputs: Vec<Output>,
}

struct Member {
    path: String,
    kind: MemberKind,
    mode: u32,
    uid: u32,
    gid: u32,
    modified_seconds: i64,
    modified_nanoseconds: u32,
    offset: u64,
    projection: Option<ProjectionObservation>,
}

struct Output {
    kind: PublicOutputKind,
    name: &'static str,
    offset: u64,
    projection: ProjectionObservation,
    structural_loss: StructuralProjectionLoss,
}

#[derive(Serialize)]
struct MemberObservation<'a> {
    path: &'a str,
    kind: &'static str,
    mode: u32,
    uid: u32,
    gid: u32,
    modified_seconds: i64,
    modified_nanoseconds: u32,
    projection: Option<&'a ProjectionObservation>,
}

impl ProviderArtifactArchive<'_> {
    /// Uses actual scoped private values and original output custody. Raw source
    /// paths, original payload hashes and original link bytes are never published.
    #[must_use]
    pub fn new(destination: &File, secrets: SecretValues) -> ProviderArtifactArchive<'_> {
        ProviderArtifactArchive {
            destination: Some(destination),
            secrets,
            refusal: None,
            #[cfg(any(test, feature = "test-util"))]
            fail_publication: false,
            stage: Stage::default(),
        }
    }

    /// Inject public-only finish loss after actual source preservation. This does
    /// not bypass the producer's original RAW collection or root retirement.
    #[cfg(any(test, feature = "test-util"))]
    pub fn fail_publication_for_test(&mut self) {
        self.fail_publication = true;
    }

    /// Preserve an actual initialization refusal without bypassing the original
    /// producer's retirement. Refused sinks never inspect or project raw bytes.
    #[must_use]
    pub fn from_readiness<'a>(
        readiness: Result<(&'a File, SecretValues), ProviderArchiveError>,
    ) -> ProviderArtifactArchive<'a> {
        match readiness {
            Ok((destination, secrets)) => Self::new(destination, secrets),
            Err(error) => ProviderArtifactArchive {
                destination: None,
                secrets: SecretValues::default(),
                refusal: Some(error),
                #[cfg(any(test, feature = "test-util"))]
                fail_publication: false,
                stage: Stage::default(),
            },
        }
    }
}

fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "native artifact custody or framing failed",
    )
}

#[derive(Debug)]
struct PublicArtifactIo;
impl std::fmt::Display for PublicArtifactIo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("projected public artifact I/O failed")
    }
}
impl std::error::Error for PublicArtifactIo {}

// Use only after source/privacy qualification, for operations on projected public
// bytes. Never wrap original reads, identity checks or core projection cleanup.
fn public_io(error: io::Error) -> io::Error {
    if aiperf_core::fsio::artifact_file::is_resource_unavailable(&error) {
        error
    } else {
        io::Error::new(error.kind(), PublicArtifactIo)
    }
}

fn is_public_access_loss(error: &io::Error) -> bool {
    error.get_ref().is_none()
        && matches!(
            error.kind(),
            io::ErrorKind::PermissionDenied
                | io::ErrorKind::ReadOnlyFilesystem
                | io::ErrorKind::FileTooLarge
                | io::ErrorKind::WriteZero
                | io::ErrorKind::Unsupported
                | io::ErrorKind::WouldBlock
                | io::ErrorKind::TimedOut
                | io::ErrorKind::Interrupted
        )
}

#[cfg(unix)]
fn public_publication(error: anyhow::Error) -> anyhow::Error {
    match error.downcast::<io::Error>() {
        Ok(error) if is_public_access_loss(&error) => public_io(error).into(),
        Ok(error) => error.into(),
        Err(error) => error,
    }
}

#[cfg(unix)]
fn public_write(error: anyhow::Error) -> anyhow::Error {
    match error.downcast::<io::Error>() {
        Ok(error) => public_io(error).into(),
        Err(error) => error,
    }
}

fn disposition(error: &io::Error) -> ProviderArchiveError {
    // Mandatory core cleanup is never wrapped in PublicArtifactIo, even if its
    // retained primary source was resource unavailability.
    if aiperf_core::fsio::artifact_file::is_resource_unavailable(error) {
        ProviderArchiveError::Unavailable
    } else if error
        .get_ref()
        .is_some_and(|cause| cause.is::<PublicArtifactIo>())
    {
        ProviderArchiveError::PublicArtifact
    } else {
        ProviderArchiveError::Persistence
    }
}

fn classify(error: io::Error) -> ProviderArchiveError {
    disposition(&error)
}

/// Classify only a qualified public-artifact operation, never original RAW reads
/// or runtime/root failures. Known public access loss is optional; observed
/// identity/path/collision and nested cleanup uncertainty remain hard.
#[must_use]
pub fn classify_publication(error: &anyhow::Error) -> ProviderArchiveError {
    // The first typed I/O cause owns disposition. Do not find a prior resource
    // cause behind a later mandatory cleanup/identity boundary.
    match error
        .chain()
        .find_map(|cause| cause.downcast_ref::<io::Error>())
    {
        Some(error) if is_public_access_loss(error) => ProviderArchiveError::PublicArtifact,
        Some(error) => disposition(error),
        None => ProviderArchiveError::Persistence,
    }
}

fn anonymous_file() -> io::Result<File> {
    let file = tempfile::tempfile().map_err(|error| {
        // tempfile can attach a path context. Retain a real underlying errno,
        // not that path or an error-text interpretation, for this creation only.
        let mut cause: &(dyn std::error::Error + 'static) = &error;
        loop {
            if let Some(code) = cause
                .downcast_ref::<io::Error>()
                .and_then(io::Error::raw_os_error)
            {
                break io::Error::from_raw_os_error(code);
            }
            match cause.source() {
                Some(source) => cause = source,
                None => break io::Error::new(error.kind(), "private artifact staging unavailable"),
            }
        }
    })?;
    // tempfile's O_TMPFILE path applies the process umask to a 0o666 base instead of
    // the fallback's explicit 0o600; enforce private permissions on the held
    // descriptor before custody validation.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    }
    require_private(&file)?;
    Ok(file)
}

fn require_private(file: &File) -> io::Result<()> {
    let metadata = file.metadata()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};
        if metadata.is_file() && metadata.nlink() == 0 && metadata.permissions().mode() & 0o077 == 0
        {
            return Ok(());
        }
        #[cfg(test)]
        eprintln!(
            "provider_archive step=staging_private is_file={} nlink={} mode={:o}",
            metadata.is_file(),
            metadata.nlink(),
            metadata.permissions().mode() & 0o777
        );
    }
    #[cfg(not(unix))]
    let _ = metadata;
    Err(invalid())
}

fn read_at(file: &File, bytes: &mut [u8], offset: u64) -> io::Result<usize> {
    #[cfg(unix)]
    {
        std::os::unix::fs::FileExt::read_at(file, bytes, offset)
    }
    #[cfg(windows)]
    {
        std::os::windows::fs::FileExt::seek_read(file, bytes, offset)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, bytes, offset);
        Err(invalid())
    }
}

fn write_at(file: &File, bytes: &[u8], offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        std::os::unix::fs::FileExt::write_all_at(file, bytes, offset)
    }
    #[cfg(windows)]
    {
        let mut position = 0;
        while position < bytes.len() {
            let written = std::os::windows::fs::FileExt::seek_write(
                file,
                &bytes[position..],
                offset + position as u64,
            )?;
            if written == 0 {
                return Err(io::ErrorKind::WriteZero.into());
            }
            position += written;
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, bytes, offset);
        Err(invalid())
    }
}

struct Slice<'a> {
    file: &'a File,
    position: u64,
    end: u64,
}
impl Read for Slice<'_> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        let size = usize::try_from(self.end - self.position)
            .unwrap_or(usize::MAX)
            .min(bytes.len());
        if size == 0 {
            return Ok(0);
        }
        let read = read_at(self.file, &mut bytes[..size], self.position)?;
        if read == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        self.position += read as u64;
        Ok(read)
    }
}

fn hash_slice(file: &File, offset: u64, length: u64) -> io::Result<[u8; 32]> {
    let mut input = Slice {
        file,
        position: offset,
        end: offset.checked_add(length).ok_or_else(invalid)?,
    };
    let mut digest = Sha256::new();
    let mut bytes = [0; 64 * 1024];
    loop {
        let size = input.read(&mut bytes)?;
        if size == 0 {
            break;
        }
        digest.update(&bytes[..size]);
    }
    Ok(digest.finalize().into())
}

fn relative(path: &str) -> io::Result<()> {
    if path.is_empty()
        || path.starts_with('/')
        || path.as_bytes().contains(&0)
        || path
            .split('/')
            .any(|part| part.is_empty() || part == "." || part == "..")
    {
        return Err(invalid());
    }
    Ok(())
}

fn destination(selection: &ProviderArchiveSelection, source: &str) -> io::Result<String> {
    relative(selection.source)?;
    relative(selection.destination)?;
    if source == selection.source {
        return Ok(selection.destination.to_owned());
    }
    let suffix = source
        .strip_prefix(selection.source)
        .and_then(|rest| rest.strip_prefix('/'))
        .ok_or_else(invalid)?;
    relative(suffix)?;
    Ok(format!("{}/{suffix}", selection.destination))
}

fn safe_paths(
    selection: &ProviderArchiveSelection,
    members: &[PrivateArchiveMember],
    secrets: &SecretValues,
) -> io::Result<Vec<String>> {
    let original = members
        .iter()
        .map(|item| destination(selection, &item.member.path))
        .collect::<io::Result<Vec<_>>>()?;
    // Include implicit directories so collision suffixes consistently rename an
    // entire subtree, rather than stranding children under a different parent.
    let mut reserved = BTreeSet::new();
    for path in &original {
        let suffix = path
            .strip_prefix(selection.destination)
            .ok_or_else(invalid)?;
        let mut prefix = selection.destination.to_owned();
        for component in suffix
            .strip_prefix('/')
            .unwrap_or(suffix)
            .split('/')
            .filter(|part| !part.is_empty())
        {
            prefix.push('/');
            prefix.push_str(component);
            reserved.insert(prefix.clone());
        }
    }
    let mut assigned = BTreeSet::from([selection.destination.to_owned()]);
    let mut mapping = BTreeMap::from([(
        selection.destination.to_owned(),
        selection.destination.to_owned(),
    )]);
    let mut projected = BTreeMap::from([(
        selection.destination.to_owned(),
        selection.destination.to_owned(),
    )]);
    for path in &reserved {
        // Full values can span path separators. Mask the complete dynamic suffix
        // before applying collision mappings, never each component in isolation.
        let suffix = path
            .strip_prefix(selection.destination)
            .ok_or_else(invalid)?;
        let suffix = secrets.redact_text(suffix);
        let baseline = format!(
            "{}/{}",
            selection.destination,
            suffix.trim_start_matches('/')
        );
        let mut safe = baseline.clone();
        let mut ancestor = path.rsplit_once('/').map(|(parent, _)| parent);
        while let Some(parent) = ancestor {
            if let Some(prefix) = projected.get(parent)
                && let Some(rest) = baseline
                    .strip_prefix(prefix.as_str())
                    .and_then(|rest| rest.strip_prefix('/'))
            {
                let mapped = mapping.get(parent).ok_or_else(invalid)?;
                safe = format!("{mapped}/{rest}");
                break;
            }
            ancestor = parent.rsplit_once('/').map(|(parent, _)| parent);
        }
        projected.insert(path.clone(), baseline);
        let base = safe.clone();
        let mut ordinal = 0_u64;
        while (safe != *path && reserved.contains(&safe)) || assigned.contains(&safe) {
            ordinal = ordinal.checked_add(1).ok_or_else(invalid)?;
            safe = format!("{base}#{ordinal}");
        }
        relative(&safe)?;
        assigned.insert(safe.clone());
        mapping.insert(path.clone(), safe);
    }
    original
        .into_iter()
        .map(|path| mapping.remove(&path).ok_or_else(invalid))
        .collect()
}

impl Stage {
    fn append(&mut self, projected: &File, length: u64) -> io::Result<u64> {
        let offset = self.bytes;
        let end = offset.checked_add(length).ok_or_else(invalid)?;
        if self.file.is_none() {
            self.file = Some(anonymous_file()?);
        }
        let file = self.file.as_ref().ok_or_else(invalid)?;
        let mut input = Slice {
            file: projected,
            position: 0,
            end: length,
        };
        let mut position = offset;
        let mut buffer = [0; 64 * 1024];
        loop {
            let size = input.read(&mut buffer)?;
            if size == 0 {
                break;
            }
            write_at(file, &buffer[..size], position).map_err(public_io)?;
            position += size as u64;
        }
        if position != end {
            return Err(invalid());
        }
        file.set_len(end).map_err(public_io)?;
        file.sync_all().map_err(public_io)?;
        self.bytes = end;
        Ok(offset)
    }

    fn preserve(
        &mut self,
        selection: &ProviderArchiveSelection,
        input: &File,
        members: &[PrivateArchiveMember],
        secrets: &SecretValues,
    ) -> io::Result<()> {
        require_private(input)?;
        let normal: Vec<_> = members.iter().map(|item| item.member.clone()).collect();
        validate_members(&normal).map_err(|_| invalid())?;
        let length = members.iter().try_fold(0_u64, |sum, item| {
            sum.checked_add(item.member.length).ok_or_else(invalid)
        })?;
        if input.metadata()?.len() != length {
            return Err(invalid());
        }
        let paths = safe_paths(selection, members, secrets)?;
        let mut offset = 0_u64;
        for (item, path) in members.iter().zip(paths) {
            if item.modified_nanoseconds >= 1_000_000_000 {
                return Err(invalid());
            }
            let next = offset.checked_add(item.member.length).ok_or_else(invalid)?;
            let (stored, projection) = if item.member.kind == MemberKind::Dir {
                (self.bytes, None)
            } else {
                let mut projected = anonymous_file()?;
                let format = if item.member.kind == MemberKind::Symlink {
                    ProjectionFormat::Bytes
                } else {
                    ProjectionFormat::Detect
                };
                let observation = project_member(
                    input,
                    offset,
                    item.member.length,
                    &mut projected,
                    secrets,
                    format,
                    &mut anonymous_file,
                )?;
                if observation.original_sha256 != item.member.sha256
                    || observation.original_bytes != item.member.length
                {
                    return Err(invalid());
                }
                let stored = self.append(&projected, observation.persisted_bytes)?;
                (stored, Some(observation))
            };
            self.members.push(Member {
                path,
                kind: item.member.kind,
                mode: item.member.mode,
                uid: item.uid,
                gid: item.gid,
                modified_seconds: item.modified_seconds,
                modified_nanoseconds: item.modified_nanoseconds,
                offset: stored,
                projection,
            });
            offset = next;
        }
        Ok(())
    }

    fn output(
        &mut self,
        kind: PublicOutputKind,
        name: &'static str,
        input: &File,
        length: u64,
        original_sha256: [u8; 32],
        secrets: &SecretValues,
    ) -> io::Result<()> {
        macro_rules! output_step {
            ($step:literal, $result:expr) => {
                $result.map_err(|error| {
                    #[cfg(test)]
                    eprintln!(
                        concat!(
                            "provider_archive phase=preserve_output step=",
                            $step,
                            " kind={:?} os={:?}"
                        ),
                        error.kind(),
                        error.raw_os_error()
                    );
                    error
                })?
            };
        }
        output_step!("name_relative", relative(name));
        if name.contains('/')
            || matches!(name, ARCHIVE | MANIFEST)
            || self.outputs.iter().any(|item| item.name == name)
        {
            #[cfg(test)]
            eprintln!("provider_archive phase=preserve_output step=name_reserved_or_duplicate");
            return Err(invalid());
        }
        output_step!("source_private", require_private(input));
        output_step!(
            "source_length",
            input.metadata().and_then(|metadata| {
                if metadata.len() == length {
                    Ok(())
                } else {
                    Err(invalid())
                }
            })
        );
        let mut projected = output_step!("projected_file", anonymous_file());
        let projected_output = output_step!(
            "projection",
            public_output::project(
                kind,
                input,
                0,
                length,
                &mut projected,
                secrets,
                &mut anonymous_file
            )
        );
        let projection = projected_output.observation;
        if projection.original_sha256 != original_sha256 {
            #[cfg(test)]
            eprintln!("provider_archive phase=preserve_output step=original_digest");
            return Err(invalid());
        }
        let offset = output_step!(
            "append",
            self.append(&projected, projection.persisted_bytes)
        );
        self.outputs.push(Output {
            kind,
            name,
            offset,
            projection,
            structural_loss: projected_output.structural_loss,
        });
        Ok(())
    }

    fn tar(&self) -> io::Result<File> {
        let mut archive = tar::Builder::new(anonymous_file()?);
        for member in &self.members {
            let mut header = tar::Header::new_gnu();
            header.set_mode(member.mode);
            header.set_uid(u64::from(member.uid));
            header.set_gid(u64::from(member.gid));
            header.set_mtime(u64::try_from(member.modified_seconds).unwrap_or(0));
            let mtime = pax_mtime(member.modified_seconds, member.modified_nanoseconds)?;
            let mut extensions = vec![
                ("path", member.path.as_bytes()),
                ("mtime", mtime.as_bytes()),
            ];
            let mut target = Vec::new();
            let size = member
                .projection
                .as_ref()
                .map_or(0, |projection| projection.persisted_bytes);
            if let Some(projection) = &member.projection {
                let source = self.file.as_ref().ok_or_else(invalid)?;
                if hash_slice(source, member.offset, size)? != projection.persisted_sha256 {
                    return Err(invalid());
                }
            }
            match member.kind {
                MemberKind::File => {
                    header.set_entry_type(tar::EntryType::Regular);
                    header.set_size(size);
                }
                MemberKind::Dir => {
                    header.set_entry_type(tar::EntryType::Directory);
                    header.set_size(0);
                }
                MemberKind::Symlink => {
                    let source = self.file.as_ref().ok_or_else(invalid)?;
                    let mut reader = Slice {
                        file: source,
                        position: member.offset,
                        end: member.offset.checked_add(size).ok_or_else(invalid)?,
                    };
                    reader.read_to_end(&mut target)?;
                    extensions.push(("linkpath", &target));
                    header.set_entry_type(tar::EntryType::Symlink);
                    header.set_size(0);
                }
            }
            archive
                .append_pax_extensions(extensions)
                .map_err(public_io)?;
            if member.kind == MemberKind::File {
                let source = self.file.as_ref().ok_or_else(invalid)?;
                let reader = Slice {
                    file: source,
                    position: member.offset,
                    end: member.offset.checked_add(size).ok_or_else(invalid)?,
                };
                archive
                    .append_data(&mut header, "member", reader)
                    .map_err(public_io)?;
            } else {
                archive
                    .append_data(&mut header, "member", io::empty())
                    .map_err(public_io)?;
            }
        }
        let file = archive.into_inner().map_err(public_io)?;
        file.sync_all().map_err(public_io)?;
        Ok(file)
    }
}

fn pax_mtime(seconds: i64, nanoseconds: u32) -> io::Result<String> {
    if nanoseconds >= 1_000_000_000 {
        return Err(invalid());
    }
    let total = i128::from(seconds) * 1_000_000_000 + i128::from(nanoseconds);
    let sign = if total < 0 { "-" } else { "" };
    let magnitude = total.unsigned_abs();
    let whole = magnitude / 1_000_000_000;
    let fractional = magnitude % 1_000_000_000;
    if fractional == 0 {
        return Ok(format!("{sign}{whole}"));
    }
    let fraction = format!("{fractional:09}");
    Ok(format!("{sign}{whole}.{}", fraction.trim_end_matches('0')))
}

#[cfg(unix)]
fn publish(
    directory: &File,
    name: &str,
    source: &File,
    offset: u64,
    length: u64,
    expected: [u8; 32],
) -> anyhow::Result<(String, File)> {
    use std::os::unix::fs::MetadataExt as _;
    anyhow::ensure!(
        hash_slice(source, offset, length).map_err(public_io)? == expected,
        "native artifact source changed"
    );
    let write = aiperf_core::fsio::artifact_file::create_new_file_at(directory, name)
        .map_err(public_publication)?;
    let read = aiperf_core::fsio::artifact_file::open_regular_file_at(directory, name)
        .map_err(public_publication)?;
    let original = write.metadata().map_err(public_io)?;
    let actual = read.metadata().map_err(public_io)?;
    anyhow::ensure!(
        (original.dev(), original.ino()) == (actual.dev(), actual.ino()),
        "native artifact publication identity changed"
    );
    let mut writer = io::BufWriter::new(write);
    let end = offset.checked_add(length).ok_or_else(invalid)?;
    let copied = io::copy(
        &mut Slice {
            file: source,
            position: offset,
            end,
        },
        &mut writer,
    )
    .map_err(public_io)?;
    anyhow::ensure!(
        copied == length,
        "native artifact publication length changed"
    );
    aiperf_core::fsio::artifact_file::finish_writer(writer, Path::new(name))
        .map_err(public_write)?;
    anyhow::ensure!(
        read.metadata().map_err(public_io)?.len() == length,
        "native artifact readback length changed"
    );
    let actual = hash_slice(&read, 0, length).map_err(public_io)?;
    anyhow::ensure!(
        actual == expected,
        "native artifact readback digest changed"
    );
    Ok((
        actual.iter().map(|byte| format!("{byte:02x}")).collect(),
        read,
    ))
}

#[cfg(not(unix))]
fn publish(
    _: &File,
    _: &str,
    _: &File,
    _: u64,
    _: u64,
    _: [u8; 32],
) -> anyhow::Result<(String, File)> {
    Err(invalid().into())
}

impl ProviderArchiveSink for ProviderArtifactArchive<'_> {
    fn preserve<'a>(
        &'a mut self,
        selection: &'a ProviderArchiveSelection,
        snapshot: &'a PrivateRootArchive,
    ) -> LocalBoxFuture<'a, Result<(), ProviderArchiveError>> {
        Box::pin(async move {
            if let Some(error) = self.refusal {
                #[cfg(test)]
                eprintln!(
                    "provider_archive phase=readiness_refusal persistence={}",
                    error == ProviderArchiveError::Persistence
                );
                return Err(error);
            }
            let input = snapshot.payload.try_clone().map_err(classify)?;
            let members = snapshot.members.clone();
            let selection = *selection;
            let secrets = self.secrets.clone();
            let mut stage = std::mem::take(&mut self.stage);
            let (stage, result) = tokio::task::spawn_blocking(move || {
                let result = stage.preserve(&selection, &input, &members, &secrets);
                (stage, result)
            })
            .await
            .map_err(|_| ProviderArchiveError::Persistence)?;
            self.stage = stage;
            #[cfg(test)]
            if let Err(error) = &result {
                eprintln!(
                    "provider_archive phase=preserve_selection kind={:?} os={:?}",
                    error.kind(),
                    error.raw_os_error()
                );
            }
            result.map_err(classify)
        })
    }

    fn preserve_output<'a>(
        &'a mut self,
        kind: PublicOutputKind,
        name: &'static str,
        output: &'a CommandOutputSpool,
    ) -> LocalBoxFuture<'a, Result<(), ProviderArchiveError>> {
        Box::pin(async move {
            if let Some(error) = self.refusal {
                #[cfg(test)]
                eprintln!(
                    "provider_archive phase=readiness_refusal persistence={}",
                    error == ProviderArchiveError::Persistence
                );
                return Err(error);
            }
            if !output.is_complete() {
                return Err(ProviderArchiveError::Source(
                    crate::model::wire::task::runtime::TaskRuntimeError::Protocol,
                ));
            }
            let input = output.file().try_clone().map_err(classify)?;
            let length = output.length();
            let original_sha256 = output.sha256();
            let secrets = self.secrets.clone();
            let mut stage = std::mem::take(&mut self.stage);
            let (stage, result) = tokio::task::spawn_blocking(move || {
                let result = stage.output(kind, name, &input, length, original_sha256, &secrets);
                (stage, result)
            })
            .await
            .map_err(|_| ProviderArchiveError::Persistence)?;
            self.stage = stage;
            #[cfg(test)]
            if let Err(error) = &result {
                eprintln!(
                    "provider_archive phase=preserve_output kind={:?} os={:?}",
                    error.kind(),
                    error.raw_os_error()
                );
            }
            result.map_err(classify)
        })
    }

    fn finish<'a>(
        &'a mut self,
        observations: &'a ProviderArchiveObservations,
    ) -> LocalBoxFuture<'a, Result<(), ProviderArchiveError>> {
        Box::pin(async move {
            if let Some(error) = self.refusal {
                #[cfg(test)]
                eprintln!(
                    "provider_archive phase=readiness_refusal persistence={}",
                    error == ProviderArchiveError::Persistence
                );
                return Err(error);
            }
            #[cfg(any(test, feature = "test-util"))]
            if self.fail_publication {
                return Err(
                    if self.stage.members.is_empty() && self.stage.outputs.is_empty() {
                        ProviderArchiveError::Persistence
                    } else {
                        ProviderArchiveError::PublicArtifact
                    },
                );
            }
            let directory = self
                .destination
                .ok_or(ProviderArchiveError::Persistence)?
                .try_clone()
                .map_err(classify)?;
            let stage = std::mem::take(&mut self.stage);
            let selections: Vec<_> = observations.selections.iter().map(|source| serde_json::json!({
                "source": source.selection.source, "destination": source.selection.destination,
                "members": source.members, "bytes": source.bytes, "raw_links": source.raw_links,
                "missing_paths": source.missing_paths.iter().map(|path| self.secrets.redact_text(path)).collect::<Vec<_>>(),
                "omitted_paths": source.omitted_paths.iter().map(|path| self.secrets.redact_text(path)).collect::<Vec<_>>(),
            })).collect();
            let output_observation = observations.output.as_ref().map(|output| serde_json::json!({
                "name": output.name, "bytes": output.bytes, "includes_stderr": output.includes_stderr, "complete": true,
            }));
            let incomplete_output = observations.incomplete_output.as_ref().map(|output| serde_json::json!({
                "name": output.name, "received_bytes": output.bytes, "includes_stderr": output.includes_stderr,
                "complete": false, "stdout_incomplete": output.loss.stdout, "stderr_incomplete": output.loss.stderr,
            }));
            let unavailable = observations.unavailable_sources.clone();
            let public_losses = observations.public_artifact_failures.clone();
            tokio::task::spawn_blocking(move || -> Result<(), ProviderArchiveError> {
                let mut files = Vec::new();
                let mut unavailable_publications = Vec::new();
                let mut failed_publications = Vec::new();
                let mut unavailable_result_observations = Vec::new();
                let mut failed_result_observations = Vec::new();
                if !stage.members.is_empty() {
                    match stage.tar().map_err(anyhow::Error::from).and_then(|tar| {
                        let length = tar.metadata().map_err(public_io)?.len();
                        let expected = hash_slice(&tar, 0, length).map_err(public_io)?;
                        publish(&directory, ARCHIVE, &tar, 0, length, expected).map(|(sha256, _)| (length, sha256))
                    }) {
                        Ok((bytes, sha256)) => files.push(serde_json::json!({"file": ARCHIVE, "bytes": bytes, "sha256": sha256})),
                        Err(error) if classify_publication(&error) == ProviderArchiveError::Unavailable => unavailable_publications.push(ARCHIVE),
                        Err(error) if classify_publication(&error) == ProviderArchiveError::PublicArtifact => failed_publications.push(ARCHIVE),
                        Err(error) => {
                            let _ = &error;
                            #[cfg(test)]
                            eprintln!(
                                "provider_archive phase=finish_archive io={:?}",
                                error.chain().find_map(|cause| cause.downcast_ref::<io::Error>()).map(|cause| (cause.kind(), cause.raw_os_error()))
                            );
                            return Err(ProviderArchiveError::Persistence);
                        }
                    }
                }
                for output in &stage.outputs {
                    let source = stage.file.as_ref().ok_or(ProviderArchiveError::Persistence)?;
                    match publish(&directory, output.name, source, output.offset, output.projection.persisted_bytes, output.projection.persisted_sha256) {
                        Ok((sha256, public)) => {
                            // Read the actual newly published, identity/hash-checked
                            // full tee through its held descriptor, never RAW or a
                            // private-source prediction of the public result.
                            let result = match public_output::read_result(output.kind, &public, 0, output.projection.persisted_bytes, &mut anonymous_file) {
                                Ok(result) => result,
                                Err(error) => {
                                    // Input is already qualified public data; loss of
                                    // this informational reader is not RAW loss.
                                    if classify(public_io(error)) == ProviderArchiveError::Unavailable {
                                        unavailable_result_observations.push(output.name);
                                    } else {
                                        failed_result_observations.push(output.name);
                                    }
                                    None
                                }
                            };
                            let policy = match output.kind {
                                PublicOutputKind::Generic => "generic",
                                PublicOutputKind::ClaudeStreamJson => "claude_stream_json",
                            };
                            files.push(serde_json::json!({
                                "file": output.name, "sha256": sha256,
                                "projection": output.projection, "projection_policy": policy,
                                "structural_loss": output.structural_loss, "result_observation": result,
                            }));
                        },
                        Err(error) if classify_publication(&error) == ProviderArchiveError::Unavailable => unavailable_publications.push(output.name),
                        Err(error) if classify_publication(&error) == ProviderArchiveError::PublicArtifact => failed_publications.push(output.name),
                        Err(error) => {
                            let _ = &error;
                            #[cfg(test)]
                            eprintln!(
                                "provider_archive phase=finish_output io={:?}",
                                error.chain().find_map(|cause| cause.downcast_ref::<io::Error>()).map(|cause| (cause.kind(), cause.raw_os_error()))
                            );
                            return Err(ProviderArchiveError::Persistence);
                        }
                    }
                }
                let members: Vec<_> = stage.members.iter().map(|member| MemberObservation {
                    path: &member.path,
                    kind: match member.kind { MemberKind::File => "file", MemberKind::Dir => "directory", MemberKind::Symlink => "symlink_data" },
                    mode: member.mode, uid: member.uid, gid: member.gid,
                    modified_seconds: member.modified_seconds, modified_nanoseconds: member.modified_nanoseconds,
                    projection: member.projection.as_ref(),
                }).collect();
                let manifest = serde_json::to_vec(&serde_json::json!({
                    "schema": "aiperf.eval.provider-native-public-archive/1",
                    "files": files, "members": members, "sources": selections, "original_output": output_observation, "incomplete_output": incomplete_output,
                    "unavailable_sources": unavailable, "unavailable_publications": unavailable_publications,
                    "public_artifact_failures": public_losses, "failed_publications": failed_publications,
                    "unavailable_result_observations": unavailable_result_observations,
                    "failed_result_observations": failed_result_observations,
                    "continuation_authority": false, "original_raw_hashes": "private_only",
                })).map_err(|_| ProviderArchiveError::PublicArtifact)?;
                let mut file = anonymous_file().map_err(classify)?;
                file.write_all(&manifest).map_err(public_io).map_err(classify)?;
                file.sync_all().map_err(public_io).map_err(classify)?;
                directory.sync_all().map_err(public_io).map_err(classify)?;
                publish(&directory, MANIFEST, &file, 0, manifest.len() as u64, Sha256::digest(&manifest).into()).map_err(|error| classify_publication(&error))?;
                directory.sync_all().map_err(public_io).map_err(classify)?;
                if !unavailable_publications.is_empty() || !unavailable_result_observations.is_empty() { Err(ProviderArchiveError::Unavailable) }
                else if !failed_publications.is_empty() || !failed_result_observations.is_empty() { Err(ProviderArchiveError::PublicArtifact) }
                else { Ok(()) }
            }).await.map_err(|_| ProviderArchiveError::Persistence)?
        })
    }
}
