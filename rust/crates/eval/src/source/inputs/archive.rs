// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic archives and bounded inventory-enforcing private extraction.

use std::{
    collections::{BTreeMap, BTreeSet},
    io::{self, BufReader, Read, Write},
    path::Path,
};

use crate::model::wire::executable_dataset::ExecutableDatasetLock;
use crate::model::wire::image::is_sha256_hex;
use crate::model::wire::import::HarborDatasetSourceLimits;
use crate::model::wire::input::EvalInput;
use flate2::{Compression, GzBuilder, bufread::GzDecoder};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::source::inputs::{
    AcquiredInputs, CONFIG_PATH, IMAGES_PATH, InputError, InputFile, InputFormat, InputManifest,
    LOCK_PATH, MANIFEST_PATH,
    inventory::{self, InputEntry},
    sha256, validate_sources,
};

/// Exact immutable payload receipt, suitable for an OCI artifact config descriptor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ArchiveReceipt {
    /// Bare SHA-256 of the compressed archive blob.
    pub compressed_sha256: String,
    /// Compressed bytes, including gzip framing.
    pub compressed_bytes: u64,
    /// Expanded tar bytes, including headers and padding.
    pub expanded_bytes: u64,
    /// Decoded members, including the input manifest; tar extension framing is byte-bounded.
    pub entries: u32,
    /// Bare SHA-256 of the first member's exact manifest bytes.
    pub input_manifest_sha256: String,
}

struct HashWriter<W> {
    inner: W,
    hash: Sha256,
    bytes: u64,
}
impl<W> HashWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            hash: Sha256::new(),
            bytes: 0,
        }
    }
}
impl<W: Write> Write for HashWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let written = self.inner.write(bytes)?;
        self.bytes = self
            .bytes
            .checked_add(written as u64)
            .ok_or_else(|| io::Error::other("input length overflow"))?;
        self.hash.update(&bytes[..written]);
        Ok(written)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

struct LimitedRead<R> {
    inner: R,
    hash: Sha256,
    bytes: u64,
    limit: u64,
}
impl<R> LimitedRead<R> {
    fn new(inner: R, limit: u64) -> Self {
        Self {
            inner,
            hash: Sha256::new(),
            bytes: 0,
            limit,
        }
    }
}
impl<R: Read> Read for LimitedRead<R> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        if bytes.is_empty() {
            return Ok(0);
        }
        let remaining = self.limit.saturating_sub(self.bytes);
        if remaining == 0 {
            let mut probe = [0_u8; 1];
            return if self.inner.read(&mut probe)? == 0 {
                Ok(0)
            } else {
                Err(io::Error::other("eval input byte bound exceeded"))
            };
        }
        let permitted = bytes.len().min(remaining.min(usize::MAX as u64) as usize);
        let read = self.inner.read(&mut bytes[..permitted])?;
        self.hash.update(&bytes[..read]);
        self.bytes += read as u64;
        Ok(read)
    }
}

/// Writes deterministic gzip/tar bytes. The caller owns output publication and durability.
pub fn write_archive(
    inputs: &AcquiredInputs,
    output: impl Write,
) -> Result<ArchiveReceipt, InputError> {
    let compressed = HashWriter::new(output);
    let gzip = GzBuilder::new()
        .mtime(0)
        .operating_system(255)
        .write(compressed, Compression::default());
    let mut archive = tar::Builder::new(HashWriter::new(gzip));
    append(
        &mut archive,
        MANIFEST_PATH,
        false,
        inputs.manifest_bytes.len() as u64,
        0o644,
        inputs.manifest_bytes.as_slice(),
    )?;
    for entry in inputs.manifest.entries() {
        match entry {
            InputEntry::Directory { path } => {
                append(&mut archive, path, true, 0, 0o755, io::empty())?
            }
            InputEntry::File {
                path,
                executable,
                bytes,
                sha256: expected,
            } => {
                let file = inventory::open_file(&inputs.root.path().join(path))?;
                if file.metadata()?.len() != *bytes {
                    return Err(InputError::Invalid("source length changed before archive"));
                }
                let mut observed = LimitedRead::new(file, *bytes);
                append(
                    &mut archive,
                    path,
                    false,
                    *bytes,
                    if *executable { 0o755 } else { 0o644 },
                    &mut observed,
                )?;
                if observed.bytes != *bytes
                    || format!("{:x}", observed.hash.finalize()) != *expected
                {
                    return Err(InputError::Invalid("source content changed before archive"));
                }
            }
        }
    }
    archive.finish()?;
    let expanded = archive.into_inner()?;
    let expanded_bytes = expanded.bytes;
    let mut compressed = expanded.inner.finish()?;
    compressed.flush()?;
    Ok(ArchiveReceipt {
        compressed_sha256: format!("{:x}", compressed.hash.finalize()),
        compressed_bytes: compressed.bytes,
        expanded_bytes,
        entries: u32::try_from(inputs.manifest.entries().len())
            .ok()
            .and_then(|count| count.checked_add(1))
            .ok_or(InputError::Invalid("entry count overflow"))?,
        input_manifest_sha256: inputs.manifest_sha256(),
    })
}

fn append<W: Write>(
    archive: &mut tar::Builder<W>,
    path: &str,
    directory: bool,
    bytes: u64,
    mode: u32,
    input: impl Read,
) -> Result<(), InputError> {
    let mut header = tar::Header::new_gnu();
    header.set_entry_type(if directory {
        tar::EntryType::Directory
    } else {
        tar::EntryType::Regular
    });
    header.set_uid(0);
    header.set_gid(0);
    header.set_mtime(0);
    header.set_mode(mode);
    header.set_size(bytes);
    header.set_cksum();
    archive.append_data(&mut header, path, input)?;
    Ok(())
}

/// Verifies a digest-bound payload into a new private staging lease, never caller paths.
/// Complete source reacquisition succeeds before the returned bundle can be consumed.
pub fn read_archive(
    format: InputFormat,
    input: impl Read,
    reference: &EvalInput,
    receipt: &ArchiveReceipt,
) -> Result<AcquiredInputs, InputError> {
    reference
        .validate()
        .map_err(|_| InputError::Invalid("input reference"))?;
    if receipt.compressed_bytes == 0
        || receipt.compressed_bytes > reference.max_compressed_bytes
        || receipt.expanded_bytes == 0
        || receipt.expanded_bytes > reference.max_expanded_bytes
        || receipt.entries == 0
        || receipt.entries > reference.max_entries
        || !is_sha256_hex(&receipt.compressed_sha256)
        || receipt.input_manifest_sha256 != reference.input_manifest_sha256
    {
        return Err(InputError::Invalid("archive receipt bounds or identity"));
    }
    let compressed = LimitedRead::new(input, receipt.compressed_bytes);
    let gzip = GzDecoder::new(BufReader::new(compressed));
    let mut archive = tar::Archive::new(LimitedRead::new(gzip, receipt.expanded_bytes));
    let root = tempfile::tempdir()?;
    let (manifest, manifest_bytes) = {
        let mut entries = archive.entries()?;
        let mut first = entries
            .next()
            .ok_or(InputError::Invalid("missing input manifest"))??;
        if first.path_bytes().as_ref() != MANIFEST_PATH.as_bytes()
            || !first.header().entry_type().is_file()
            || first.header().mode()? != 0o644
            || first.size() > receipt.expanded_bytes
        {
            return Err(InputError::Invalid("first archive member"));
        }
        let mut manifest_bytes = Vec::new();
        first.read_to_end(&mut manifest_bytes)?;
        if sha256(&manifest_bytes) != reference.input_manifest_sha256 {
            return Err(InputError::Invalid("input manifest digest"));
        }
        let manifest: InputManifest = serde_json::from_slice(&manifest_bytes)
            .map_err(|_| InputError::Invalid("manifest JSON"))?;
        validate_manifest(format, &manifest, receipt)?;
        inventory::write_new(&root.path().join(MANIFEST_PATH), &manifest_bytes, false)?;
        drop(first);
        for expected in manifest.entries() {
            let mut entry = entries
                .next()
                .ok_or(InputError::Invalid("missing inventory member"))??;
            if entry.path_bytes().as_ref() != expected.path().as_bytes() {
                return Err(InputError::Invalid("inventory order or path"));
            }
            match expected {
                InputEntry::Directory { path } => {
                    if !entry.header().entry_type().is_dir()
                        || entry.size() != 0
                        || entry.header().mode()? != 0o755
                    {
                        return Err(InputError::Invalid("directory type or mode"));
                    }
                    std::fs::create_dir(root.path().join(path))?;
                }
                InputEntry::File {
                    path,
                    executable,
                    bytes,
                    sha256: expected_digest,
                } => {
                    if !entry.header().entry_type().is_file()
                        || entry.size() != *bytes
                        || entry.header().mode()? != if *executable { 0o755 } else { 0o644 }
                    {
                        return Err(InputError::Invalid("file type, size or mode"));
                    }
                    let mut output = inventory::create_file(&root.path().join(path))?;
                    let mut hash = Sha256::new();
                    let mut length = 0_u64;
                    let mut buffer = [0_u8; 16 * 1024];
                    loop {
                        let read = entry.read(&mut buffer)?;
                        if read == 0 {
                            break;
                        }
                        length += read as u64;
                        if length > *bytes {
                            return Err(InputError::Invalid("file exceeded inventory length"));
                        }
                        output.write_all(&buffer[..read])?;
                        hash.update(&buffer[..read]);
                    }
                    if length != *bytes || format!("{:x}", hash.finalize()) != *expected_digest {
                        return Err(InputError::Invalid("file digest or length"));
                    }
                    inventory::finish_file(&output, *executable)?;
                }
            }
        }
        if entries.next().is_some() {
            return Err(InputError::Invalid("extra archive member"));
        }
        (manifest, manifest_bytes)
    };
    // Consume and validate gzip trailers; only zero tar padding may follow its terminator.
    let mut expanded = archive.into_inner();
    let mut buffer = [0_u8; 8192];
    loop {
        let read = expanded.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        if buffer[..read].iter().any(|byte| *byte != 0) {
            return Err(InputError::Invalid("trailing tar data"));
        }
    }
    if expanded.bytes != receipt.expanded_bytes {
        return Err(InputError::Invalid("expanded archive length"));
    }
    let mut compressed_buffer = expanded.inner.into_inner();
    let mut probe = [0_u8; 1];
    if compressed_buffer.read(&mut probe)? != 0 {
        return Err(InputError::Invalid("trailing compressed data"));
    }
    let compressed = compressed_buffer.into_inner();
    if compressed.bytes != receipt.compressed_bytes
        || format!("{:x}", compressed.hash.finalize()) != receipt.compressed_sha256
    {
        return Err(InputError::Invalid("compressed archive digest or length"));
    }
    let lock_bytes = inventory::read_file(&root.path().join(LOCK_PATH), manifest.lock().bytes)?;
    let lock = ExecutableDatasetLock::from_json_bytes(&lock_bytes)
        .map_err(|_| InputError::Invalid("executable lock"))?;
    let inputs = AcquiredInputs {
        root,
        manifest,
        manifest_bytes,
        lock,
    };
    validate_sources(&inputs)?;
    inputs.compose_overlays()?;
    inputs.reacquire(HarborDatasetSourceLimits {
        bytes: reference.max_expanded_bytes,
        entries: reference.max_entries as usize,
    })?;
    inventory::sync_directories(inputs.root.path())?;
    Ok(inputs)
}

fn validate_manifest(
    format: InputFormat,
    manifest: &InputManifest,
    receipt: &ArchiveReceipt,
) -> Result<(), InputError> {
    if manifest.format() != format
        || manifest.entries().len() as u64 + 1 != u64::from(receipt.entries)
        || !is_sha256_hex(manifest.lock_sha256())
    {
        return Err(InputError::Invalid("manifest schema or bounds"));
    }
    let source_roots = manifest
        .sources()
        .iter()
        .map(|source| source.root.as_str())
        .collect::<BTreeSet<_>>();
    if source_roots.len() != manifest.sources().len() {
        return Err(InputError::Invalid("duplicate source roots"));
    }
    let overlay_paths = manifest
        .compose_overlays()
        .iter()
        .enumerate()
        .map(|(ordinal, file)| {
            if file.path != crate::source::inputs::overlays::overlay_path(ordinal) {
                return Err(InputError::Invalid("overlay ordinal"));
            }
            Ok(file.path.as_str())
        })
        .collect::<Result<BTreeSet<_>, _>>()?;
    let mut dataset_paths = BTreeSet::new();
    let mut previous_file: Option<&str> = None;
    for file in manifest.dataset_files() {
        if !file
            .path
            .starts_with(crate::source::inputs::DATASET_FILES_PREFIX)
            || previous_file.is_some_and(|previous| previous >= file.path.as_str())
        {
            return Err(InputError::Invalid("dataset file inventory"));
        }
        inventory::validate_path(&file.path)?;
        let mut path = Path::new(&file.path);
        while !path.as_os_str().is_empty() {
            dataset_paths.insert(
                path.to_str()
                    .ok_or(InputError::Invalid("dataset file path"))?
                    .to_owned(),
            );
            path = path
                .parent()
                .ok_or(InputError::Invalid("dataset file parent"))?;
        }
        previous_file = Some(&file.path);
    }
    let mut seen: BTreeMap<&str, &InputEntry> = BTreeMap::new();
    let mut payload = 0_u64;
    let mut previous: Option<&str> = None;
    for entry in manifest.entries() {
        let path = entry.path();
        inventory::validate_path(path)?;
        if path == MANIFEST_PATH || previous.is_some_and(|previous| previous >= path) {
            return Err(InputError::Invalid("duplicate or unordered inventory"));
        }
        if let Some(parent) = Path::new(path)
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            && !matches!(
                seen.get(parent.to_str().ok_or(InputError::Invalid("parent path"))?),
                Some(InputEntry::Directory { .. })
            )
        {
            return Err(InputError::Invalid(
                "inventory parent is not an earlier directory",
            ));
        }
        if let InputEntry::File { bytes, sha256, .. } = entry {
            if !is_sha256_hex(sha256) {
                return Err(InputError::Invalid("inventory digest"));
            }
            payload = payload
                .checked_add(*bytes)
                .ok_or(InputError::Invalid("payload length overflow"))?;
            if payload > receipt.expanded_bytes {
                return Err(InputError::Invalid("payload byte bound"));
            }
        }
        let overlay_member = overlay_paths.contains(path)
            || (path == crate::source::inputs::overlays::OVERLAYS_ROOT
                && !overlay_paths.is_empty());
        if !overlay_member
            && !dataset_paths.contains(path)
            && !matches!(path, CONFIG_PATH | LOCK_PATH | IMAGES_PATH | "sources")
        {
            let owner = path.split('/').take(2).collect::<Vec<_>>().join("/");
            if !source_roots.contains(owner.as_str()) {
                return Err(InputError::Invalid("inventory member has no source owner"));
            }
        }
        seen.insert(path, entry);
        previous = Some(path);
    }
    for (file, path) in [
        (manifest.config(), CONFIG_PATH),
        (manifest.lock(), LOCK_PATH),
        (manifest.prepared_images(), IMAGES_PATH),
    ] {
        validate_metadata(file, path, &seen)?;
    }
    for file in manifest.compose_overlays() {
        validate_metadata(file, &file.path, &seen)?;
    }
    for file in manifest.dataset_files() {
        validate_metadata(file, &file.path, &seen)?;
    }
    for source in manifest.sources() {
        if source.root != crate::source::inputs::source_root(source.ordinal)
            || !matches!(
                seen.get(source.root.as_str()),
                Some(InputEntry::Directory { .. })
            )
        {
            return Err(InputError::Invalid("source root"));
        }
    }
    Ok(())
}

fn validate_metadata(
    file: &InputFile,
    path: &str,
    entries: &BTreeMap<&str, &InputEntry>,
) -> Result<(), InputError> {
    if file.path != path
        || !matches!(entries.get(path), Some(InputEntry::File { executable: false, bytes, sha256, .. }) if *bytes == file.bytes && *sha256 == file.sha256)
    {
        return Err(InputError::Invalid("metadata inventory binding"));
    }
    Ok(())
}
