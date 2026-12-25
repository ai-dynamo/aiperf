// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Private, streaming tar admission without extraction or extension-sized buffers.
//! The raw archive digest binds bytes, never the origin claimed by a task utility.

use crate::model::wire::task::protocol::MemberKind;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
};
use tempfile::NamedTempFile;

mod pax;
mod sparse;
use pax::{Fields, First, Marked};
use sparse::Maps;

const BLOCK: u64 = 512;
const CHUNK: usize = 64 * 1024;

/// Exact bytes in the private name/link index, independent of UTF-8 decoding.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct ByteSpan {
    pub offset: u64,
    pub length: u64,
}

/// One logical member. No field authorizes host path traversal or link following.
#[derive(Clone, Debug)]
pub(crate) struct ArchiveMember {
    pub raw_path: ByteSpan,
    pub path: ByteSpan,
    pub kind: MemberKind,
    pub mode: u32,
    pub mtime: Option<crate::runs::trial::artifact::payload::ArtifactMtime>,
    pub payload_offset: u64,
    pub length: u64,
    pub sha256: [u8; 32],
    pub link_target: Option<ByteSpan>,
    pub hardlink_target: Option<ByteSpan>,
}

/// Private output; callers must preserve no-follow materialization independently.
pub(crate) struct ArchiveInventory {
    pub payloads: crate::runs::trial::artifact::spool::ArtifactSpool,
    pub names: crate::runs::trial::artifact::spool::ArtifactSpool,
    pub members: Vec<ArchiveMember>,
    pub raw_sha256: [u8; 32],
    pub raw_length: u64,
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
fn retained(_: std::collections::TryReserveError) -> io::Error {
    invalid("archive retention unavailable")
}
fn rounded(length: u64) -> io::Result<u64> {
    length
        .checked_add(BLOCK - 1)
        .map(|n| n / BLOCK * BLOCK)
        .ok_or_else(|| invalid("archive offset overflow"))
}

struct Input<'a> {
    reader: BufReader<File>,
    hash: Sha256,
    length: u64,
    checkpoint: &'a mut dyn FnMut() -> io::Result<()>,
}
impl Input<'_> {
    fn check(&mut self) -> io::Result<()> {
        match (self.checkpoint)() {
            // read_exact retries Interrupted; caller cancellation must terminate it.
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {
                Err(io::Error::other("archive normalization cancelled"))
            }
            result => result,
        }
    }
    fn skip(&mut self, mut length: u64) -> io::Result<()> {
        let mut buffer = [0; CHUNK];
        while length > 0 {
            let count = length.min(CHUNK as u64) as usize;
            self.read_exact(&mut buffer[..count])?;
            length -= count as u64;
        }
        Ok(())
    }
    fn padding(&mut self, length: u64) -> io::Result<()> {
        self.skip(rounded(length)? - length)
    }
}
impl Read for Input<'_> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        self.check()?;
        let count = self.reader.read(bytes)?;
        self.length = self
            .length
            .checked_add(count as u64)
            .ok_or_else(|| invalid("archive length overflow"))?;
        self.hash.update(&bytes[..count]);
        Ok(count)
    }
}

struct Index {
    file: NamedTempFile,
    end: u64,
}
impl Index {
    fn new() -> io::Result<Self> {
        Ok(Self {
            file: NamedTempFile::new()?,
            end: 0,
        })
    }
    fn append(&mut self, source: &mut impl Read, length: u64) -> io::Result<ByteSpan> {
        let span = ByteSpan {
            offset: self.end,
            length,
        };
        let end = self
            .end
            .checked_add(length)
            .ok_or_else(|| invalid("archive index overflow"))?;
        self.file.as_file_mut().seek(SeekFrom::Start(self.end))?;
        let copied = io::copy(&mut source.take(length), self.file.as_file_mut())?;
        if copied != length {
            return Err(invalid("truncated archive metadata"));
        }
        self.end = end;
        Ok(span)
    }
    fn bytes(&mut self, bytes: &[u8]) -> io::Result<ByteSpan> {
        self.append(&mut io::Cursor::new(bytes), bytes.len() as u64)
    }
    fn reader(&self, span: ByteSpan) -> io::Result<io::Take<File>> {
        let mut file = self.file.reopen()?;
        file.seek(SeekFrom::Start(span.offset))?;
        Ok(file.take(span.length))
    }
    fn gnu_name(&mut self, input: &mut Input<'_>, length: u64) -> io::Result<ByteSpan> {
        let mut span = self.append(input, rounded(length)?)?;
        // tarfile reads the rounded block, then nts ends at its first NUL.
        // Retain/hash physical padding too: nonzero padding can continue a name.
        // Scan the held range without a complete-name or extension-sized Vec.
        let mut source = self.reader(span)?;
        let mut offset = 0u64;
        let mut buffer = [0; CHUNK];
        while offset < span.length {
            input.check()?;
            let count = (span.length - offset).min(buffer.len() as u64) as usize;
            source.read_exact(&mut buffer[..count])?;
            if let Some(position) = buffer[..count].iter().position(|byte| *byte == 0) {
                span.length = offset + position as u64;
                break;
            }
            offset += count as u64;
        }
        Ok(span)
    }
    fn canonical(&mut self, span: ByteSpan, input: &mut Input<'_>) -> io::Result<ByteSpan> {
        let mut source = BufReader::new(self.reader(span)?);
        // Readers are positional over held FDs; this writer alone owns the
        // kernel cursor while producing the canonical span. Bound syscall
        // batches without retaining a complete name or extension in memory.
        let mut output = BufWriter::with_capacity(CHUNK, self.file.as_file().try_clone()?);
        output.seek(SeekFrom::Start(self.end))?;
        let start = self.end;
        let mut component_start = self.end;
        let mut component_length = 0u64;
        let mut first = [0u8; 2];
        let mut absolute = true;
        let mut buffer = [0; CHUNK];
        loop {
            input.check()?;
            let count = source.read(&mut buffer)?;
            if count == 0 {
                break;
            }
            for &byte in &buffer[..count] {
                if byte == 0 {
                    return Err(invalid("NUL in archive path"));
                }
                if absolute && byte == b'/' {
                    return Err(invalid("absolute archive path"));
                }
                absolute = false;
                if byte == b'/' {
                    self.finish_component(
                        &mut output,
                        start,
                        &mut component_start,
                        &mut component_length,
                        first,
                    )?;
                    first = [0; 2];
                } else {
                    if component_length < 2 {
                        first[component_length as usize] = byte;
                    }
                    output.write_all(&[byte])?;
                    component_length = component_length
                        .checked_add(1)
                        .ok_or_else(|| invalid("archive path overflow"))?;
                    self.end = self
                        .end
                        .checked_add(1)
                        .ok_or_else(|| invalid("archive index overflow"))?;
                }
            }
        }
        self.finish_component(
            &mut output,
            start,
            &mut component_start,
            &mut component_length,
            first,
        )?;
        output.flush()?;
        if self.end > start {
            self.end -= 1; // Remove the separator appended after the last real component.
        }
        output.get_ref().set_len(self.end)?;
        Ok(ByteSpan {
            offset: start,
            length: self.end - start,
        })
    }
    fn finish_component(
        &mut self,
        output: &mut BufWriter<File>,
        start: u64,
        component_start: &mut u64,
        length: &mut u64,
        first: [u8; 2],
    ) -> io::Result<()> {
        if *length == 2 && first == *b".." {
            return Err(invalid("parent traversal in archive path"));
        }
        if *length == 0 || (*length == 1 && first[0] == b'.') {
            self.end = *component_start;
            output.seek(SeekFrom::Start(self.end))?;
            output.get_ref().set_len(self.end)?;
        } else {
            output.write_all(b"/")?;
            self.end = self
                .end
                .checked_add(1)
                .ok_or_else(|| invalid("archive index overflow"))?;
        }
        debug_assert!(self.end >= start);
        *component_start = self.end;
        *length = 0;
        Ok(())
    }
    fn equal(&self, left: ByteSpan, right: ByteSpan, input: &mut Input<'_>) -> io::Result<bool> {
        if left.length != right.length {
            return Ok(false);
        }
        let mut left = self.reader(left)?;
        let mut right = self.reader(right)?;
        let mut a = [0; CHUNK];
        let mut b = [0; CHUNK];
        loop {
            input.check()?;
            let count = left.read(&mut a)?;
            if count == 0 {
                return Ok(true);
            }
            right.read_exact(&mut b[..count])?;
            if a[..count] != b[..count] {
                return Ok(false);
            }
        }
    }
}

fn header(input: &mut Input<'_>) -> io::Result<Option<tar::Header>> {
    let mut header = tar::Header::new_old();
    let bytes = header.as_mut_bytes();
    if input.read(&mut bytes[..1])? == 0 {
        return Ok(None);
    }
    input.read_exact(&mut bytes[1..])?;
    if bytes.iter().all(|byte| *byte == 0) {
        let mut tail = [0; CHUNK];
        loop {
            let count = input.read(&mut tail)?;
            if count == 0 {
                break;
            }
            if tail[..count].iter().any(|byte| *byte != 0) {
                return Err(invalid("nonzero archive data after end marker"));
            }
        }
        return Ok(None);
    }
    let expected = header
        .cksum()
        .map_err(|_| invalid("invalid archive checksum field"))? as u64;
    let mut unsigned = 0u64;
    let mut signed = 0i64;
    for (index, byte) in header.as_bytes().iter().enumerate() {
        let byte = if (148..156).contains(&index) {
            b' '
        } else {
            *byte
        };
        unsigned += u64::from(byte);
        signed += i64::from(byte as i8);
    }
    if expected != unsigned && i64::try_from(expected).ok() != Some(signed) {
        return Err(invalid("archive checksum mismatch"));
    }
    Ok(Some(header))
}

/// Admit a completed raw capture. Cancellation/budget checks are caller-owned;
/// they run during input, metadata, zero-hole hashing and payload copying.
pub(crate) fn normalize(
    raw: &File,
    expected_sha256: [u8; 32],
    expected_length: u64,
    checkpoint: &mut dyn FnMut() -> io::Result<()>,
) -> io::Result<ArchiveInventory> {
    // The caller moves this settled raw capture into normalization; its
    // anonymous descriptor, not a reopenable path, is the source of bytes.
    let mut reader = raw.try_clone()?;
    reader.seek(SeekFrom::Start(0))?;
    let mut input = Input {
        reader: BufReader::new(reader),
        hash: Sha256::new(),
        length: 0,
        checkpoint,
    };
    let mut index = Index::new()?;
    let mut maps = Maps::new()?;
    let mut payloads = NamedTempFile::new()?;
    let mut members: Vec<ArchiveMember> = Vec::new();
    let mut global = Fields::default();
    let mut pending = Fields::default();
    let mut has_pending = false;
    let mut ordinal = 0u64;
    let mut payload_end = 0u64;
    while let Some(header) = header(&mut input)? {
        ordinal = ordinal
            .checked_add(1)
            .ok_or_else(|| invalid("archive header count overflow"))?;
        let kind = header.entry_type();
        let stored = header
            .entry_size()
            .map_err(|_| invalid("invalid archive stored size"))?;
        if kind.is_gnu_longname() || kind.is_gnu_longlink() {
            let value = index.gnu_name(&mut input, stored)?;
            if kind.is_gnu_longname() {
                pending.path.earliest(Marked {
                    order: ordinal,
                    value,
                });
            } else {
                pending.link.earliest(Marked {
                    order: ordinal,
                    value,
                });
            }
            has_pending = true;
            continue;
        }
        if kind.is_pax_local_extensions() || kind.is_pax_global_extensions() {
            if kind.is_pax_global_extensions() {
                pax::scan(
                    &mut input,
                    stored,
                    &mut index,
                    &mut maps,
                    &mut global,
                    ordinal,
                )?;
            } else {
                let mut local = global.retag(ordinal);
                pax::scan(
                    &mut input, stored, &mut index, &mut maps, &mut local, ordinal,
                )?;
                pending.merge_first(local);
            }
            has_pending = true;
            continue;
        }
        // The accumulated global dict is one application layer, even when its
        // keys were first inserted or updated in different global extensions.
        let fields = pending.with_fallback(&global.retag(ordinal));
        pending = Fields::default();
        has_pending = false;
        let physical = fields.size.map_or(stored, |value| value.value);
        if kind.is_fifo() || kind.is_character_special() || kind.is_block_special() {
            // transfer_tar_filter skips these before path filtering or extraction.
            input.skip(physical)?;
            input.padding(physical)?;
            continue;
        }
        let raw_path = match fields.effective_path() {
            Some(value) => value.value,
            None => index.bytes(&header.path_bytes())?,
        };
        let path = index.canonical(raw_path, &mut input)?;
        let mode = header
            .mode()
            .map_err(|_| invalid("invalid archive permission field"))?
            & 0o7777;
        let data_member = !kind.is_dir() && !kind.is_symlink() && !kind.is_hard_link();
        let (logical, map) = if data_member {
            sparse::prepare(
                &header, physical, &fields, &mut input, &mut index, &mut maps,
            )?
        } else {
            (physical, None)
        };
        let mtime = if let Some(field) = fields.mtime {
            crate::runs::trial::artifact::payload::ArtifactMtime::Pax {
                offset: field.value.offset,
                length: field.value.length,
            }
        } else {
            let mut bytes = [0; 12];
            bytes.copy_from_slice(&header.as_bytes()[136..148]);
            crate::runs::trial::artifact::payload::ArtifactMtime::Header { bytes }
        };
        let mut member = ArchiveMember {
            raw_path,
            path,
            kind: MemberKind::File,
            mode,
            mtime: Some(mtime),
            payload_offset: payload_end,
            length: 0,
            sha256: [0; 32],
            link_target: None,
            hardlink_target: None,
        };
        if data_member {
            if path.length == 0 {
                return Err(invalid("regular archive member has no path"));
            }
            member.length = logical;
            member.sha256 = sparse::emit(
                &mut input,
                payloads.as_file_mut(),
                payload_end,
                logical,
                physical,
                map,
                &maps,
            )?;
        } else if kind.is_dir() {
            member.kind = MemberKind::Dir;
            input.skip(physical)?;
        } else if kind.is_symlink() || kind.is_hard_link() {
            let target = match fields.link {
                Some(value) => value.value,
                None => index.bytes(
                    &header
                        .link_name_bytes()
                        .ok_or_else(|| invalid("archive link has no target"))?,
                )?,
            };
            input.skip(physical)?;
            if path.length == 0 {
                return Err(invalid("archive link has no path"));
            }
            if kind.is_symlink() {
                validate_target(&index, target, &mut input)?;
                member.kind = MemberKind::Symlink;
                member.link_target = Some(target);
                member.length = target.length;
                member.sha256 = copy_index_payload(
                    &index,
                    target,
                    payloads.as_file_mut(),
                    payload_end,
                    &mut input,
                )?;
            } else {
                let canonical_target = index.canonical(target, &mut input)?;
                let mut found = None;
                for prior in members.iter().rev() {
                    if index.equal(prior.path, canonical_target, &mut input)? {
                        found = Some(prior);
                        break;
                    }
                }
                let prior = found
                    .ok_or_else(|| invalid("archive hardlink does not name a preceding member"))?;
                if prior.kind == MemberKind::Dir {
                    return Err(invalid("archive hardlink targets a directory"));
                }
                // The immutable private spool already owns these logical bytes.
                // Retain their range, not one full payload copy per hardlink.
                member.kind = prior.kind;
                member.payload_offset = prior.payload_offset;
                member.length = prior.length;
                member.link_target = prior.link_target;
                member.hardlink_target = Some(target);
                member.sha256 = prior.sha256;
            }
        } else {
            return Err(invalid("inconsistent archive member type"));
        }
        input.padding(physical)?;
        if member.hardlink_target.is_none() {
            payload_end = payload_end
                .checked_add(member.length)
                .ok_or_else(|| invalid("archive payload offset overflow"))?;
        }
        members.try_reserve(1).map_err(retained)?;
        members.push(member);
    }
    if has_pending {
        return Err(invalid("dangling archive extension"));
    }
    let raw_length = input.length;
    let raw_sha256: [u8; 32] = input.hash.finalize().into();
    if raw_length != expected_length || raw_sha256 != expected_sha256 {
        return Err(invalid("raw archive capture identity changed"));
    }
    payloads.as_file().sync_all()?;
    index.file.as_file().sync_all()?;
    Ok(ArchiveInventory {
        payloads: crate::runs::trial::artifact::spool::ArtifactSpool::Temporary(payloads),
        names: crate::runs::trial::artifact::spool::ArtifactSpool::Temporary(index.file),
        members,
        raw_sha256,
        raw_length,
    })
}

fn validate_target(index: &Index, target: ByteSpan, input: &mut Input<'_>) -> io::Result<()> {
    if target.length == 0 {
        return Err(invalid("empty archive symlink target"));
    }
    let mut reader = index.reader(target)?;
    let mut buffer = [0; CHUNK];
    loop {
        input.check()?;
        let count = reader.read(&mut buffer)?;
        if count == 0 {
            return Ok(());
        }
        if buffer[..count].contains(&0) {
            return Err(invalid("NUL in archive link target"));
        }
    }
}
fn copy_index_payload(
    index: &Index,
    span: ByteSpan,
    output: &mut File,
    offset: u64,
    input: &mut Input<'_>,
) -> io::Result<[u8; 32]> {
    sparse::copy(&mut index.reader(span)?, output, offset, span.length, input)
}

#[cfg(test)]
mod gnu_name_tests;
#[cfg(test)]
mod tests;
