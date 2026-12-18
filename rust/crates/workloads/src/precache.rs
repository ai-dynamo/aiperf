// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Portable `tar+zstd` containers and bounded zstd delivery for prepared inputs.
//!
//! This crate deliberately knows nothing about datasets, graph lowering, or
//! runtime execution. Callers provide named immutable byte members plus JSON
//! provenance; this crate atomically publishes and strictly verifies the
//! archive that carries them between processes.
//!
//! # Abandoned temporary archives
//!
//! Publication is a same-directory temporary file followed by a rename, and the
//! temporary file is removed by an RAII guard on every path the process can
//! observe: an error return, a panic, or a dropped future. A process killed
//! between creating its temporary file and publishing leaves that file behind,
//! nothing collects it, and it is named `.NAME.tmp.<pid>.<counter>` beside the
//! destination. One observed leak was 21,785 B for a single `SIGKILL`
//! mid-write, though a larger write leaves a larger file and repeated kills
//! accumulate — so it is a leak: this crate does not sweep it, because a
//! filename is not proof of ownership and a sibling sweep can delete a
//! published archive.

#![deny(missing_docs)]

use std::{
    collections::BTreeMap,
    ffi::{OsStr, OsString},
    fs::{self, File, OpenOptions},
    io::{self, Cursor, Read},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tar::{Entry, EntryType, Header};

/// Maximum decoded size of one HTTP-delivered runtime snapshot (64 GiB).
///
/// Enforced before publication and while decoding, independently of compressed
/// length or frame metadata. This is not a bound on restored resident memory.
pub const MAX_DELIVERY_SNAPSHOT_BYTES: u64 = 64 << 30;

/// Stable repository and tokenizer-class identity for prepared-artifact compatibility.
///
/// Online/offline mode and process-local source directories are deliberately
/// excluded: they do not change a binding's repository or tokenizer class.
pub fn tokenizer_identity_json(
    tokenizer: &aiperf_core::protocol::protocol_dto::TokenizerSpec,
) -> serde_json::Value {
    let per_model_repository: BTreeMap<&str, &str> = tokenizer
        .per_model_identity
        .iter()
        .filter_map(|(model, identity)| Some((model.as_str(), identity.repository.as_deref()?)))
        .collect();
    let per_model_class: BTreeMap<&str, _> = tokenizer
        .per_model_identity
        .iter()
        .map(|(model, identity)| (model.as_str(), identity.class))
        .collect();
    serde_json::json!({
        "repository": tokenizer.identity.repository,
        "per_model_repository": per_model_repository,
        "class_identity": tokenizer.identity.class,
        "per_model_class_identity": per_model_class,
    })
}

/// Streaming zstd encoder shared by artifact shipping and corpus publication.
/// Level 3 matches the artifact plane's compression policy.
pub fn zstd_encoder<R: Read>(
    input: R,
) -> io::Result<zstd::stream::read::Encoder<'static, io::BufReader<R>>> {
    zstd::stream::read::Encoder::new(input, 3)
}

/// Compress a runtime snapshot once, retaining only compressed bytes at publication.
pub fn compress_delivery_snapshot(bytes: &[u8], output: &mut impl io::Write) -> io::Result<()> {
    if bytes.len() as u64 > MAX_DELIVERY_SNAPSHOT_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "prepared corpus exceeds decoded byte ceiling",
        ));
    }
    io::copy(&mut zstd_encoder(bytes)?, output)?;
    Ok(())
}

/// Decode the delivered zstd stream under an explicit output ceiling.
/// Reads through frame completion, rejecting truncation and invalid suffixes.
pub fn decompress_delivery_snapshot(bytes: &[u8]) -> io::Result<Vec<u8>> {
    decompress_zstd_bounded(bytes, MAX_DELIVERY_SNAPSHOT_BYTES)
}

fn decompress_zstd_bounded(bytes: &[u8], max_bytes: u64) -> io::Result<Vec<u8>> {
    let decoder = zstd::stream::read::Decoder::new(bytes)?;
    let mut decoded = Vec::new();
    decoder.take(max_bytes + 1).read_to_end(&mut decoded)?;
    if decoded.len() as u64 > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "prepared corpus exceeds decoded byte ceiling",
        ));
    }
    Ok(decoded)
}

#[cfg(test)]
mod delivery_codec_tests {
    use super::*;

    #[test]
    fn compression_round_trip_and_output_ceiling() {
        let source = vec![42; 1024 * 1024];
        let mut compressed = Vec::new();
        compress_delivery_snapshot(&source, &mut compressed).unwrap();
        assert!(compressed.len() < source.len() / 10);
        assert_eq!(
            decompress_zstd_bounded(&compressed, source.len() as u64).unwrap(),
            source
        );
        assert!(
            decompress_zstd_bounded(&compressed, source.len() as u64 - 1)
                .unwrap_err()
                .to_string()
                .contains("ceiling")
        );
    }

    #[test]
    fn invalid_truncated_and_trailing_bytes_are_refused() {
        let mut compressed = Vec::new();
        compress_delivery_snapshot(b"runtime snapshot", &mut compressed).unwrap();
        assert!(decompress_delivery_snapshot(b"uncompressed").is_err());
        assert!(decompress_delivery_snapshot(&compressed[..compressed.len() - 1]).is_err());
        compressed.extend_from_slice(b"unexpected suffix");
        assert!(decompress_delivery_snapshot(&compressed).is_err());
    }

    #[test]
    fn concatenated_frames_share_one_output_ceiling() {
        let mut compressed = Vec::new();
        compress_delivery_snapshot(b"first", &mut compressed).unwrap();
        compress_delivery_snapshot(b"second", &mut compressed).unwrap();
        assert!(decompress_zstd_bounded(&compressed, 10).is_err());
        assert_eq!(
            decompress_zstd_bounded(&compressed, 11).unwrap(),
            b"firstsecond"
        );
    }
}

/// Current version of the prepared-input cache format.
pub const CACHE_FORMAT_VERSION: u32 = 1;

/// Archive member that declares the complete contents and provenance.
pub const MANIFEST_MEMBER: &str = "manifest.json";

const PAYLOAD_PREFIX: &str = "members/";
const DEFAULT_MAX_MANIFEST_BYTES: u64 = 16 * 1024 * 1024;
const DEFAULT_MAX_MEMBER_BYTES: u64 = 1 << 40;
const DEFAULT_MAX_TOTAL_PAYLOAD_BYTES: u64 = 4 << 40;
const DEFAULT_MAX_MEMBERS: usize = 10_000_000;
static TEMPORARY_COUNTER: AtomicU64 = AtomicU64::new(0);

/// One caller-provided immutable file to package in a prepared-input archive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArchiveMember {
    path: String,
    bytes: Vec<u8>,
}

impl ArchiveMember {
    /// Constructs a member with a logical, archive-root-relative path.
    ///
    /// The path is validated during archive creation so callers can build
    /// member lists without a separate normalization pass.
    pub fn new(path: impl Into<String>, bytes: Vec<u8>) -> Self {
        Self {
            path: path.into(),
            bytes,
        }
    }

    /// Borrows the member's logical path.
    pub fn path(&self) -> &str {
        &self.path
    }

    /// Borrows the member's immutable bytes.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Splits the member into its logical path and bytes.
    pub fn into_parts(self) -> (String, Vec<u8>) {
        (self.path, self.bytes)
    }
}

/// One manifest declaration for an immutable archive member.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PrecacheFile {
    /// Logical path passed by the producer.
    pub path: String,
    /// Exact uncompressed byte length.
    pub byte_size: u64,
    /// Lowercase `blake3:` digest for the member bytes.
    pub blake3: String,
}

/// Versioned archive declaration and source configuration provenance.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PrecacheManifest {
    /// Strict format version understood by this reader.
    pub cache_format_version: u32,
    /// Producer-owned resolved configuration and source provenance.
    pub config_provenance: Value,
    /// All payload members, sorted in strict lexical path order.
    pub files: Vec<PrecacheFile>,
}

/// A fully validated prepared-input archive restored into memory.
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedInputArchive {
    manifest: PrecacheManifest,
    files: BTreeMap<String, Vec<u8>>,
}

impl PreparedInputArchive {
    /// Borrows the validated archive manifest.
    pub fn manifest(&self) -> &PrecacheManifest {
        &self.manifest
    }

    /// Borrows the producer's configuration provenance.
    pub fn config_provenance(&self) -> &Value {
        &self.manifest.config_provenance
    }

    /// Returns one validated payload by its logical path.
    pub fn file(&self, path: &str) -> Option<&[u8]> {
        self.files.get(path).map(Vec::as_slice)
    }

    /// Borrows every validated payload in lexical path order.
    pub fn files(&self) -> &BTreeMap<String, Vec<u8>> {
        &self.files
    }

    /// Returns every validated payload in lexical path order.
    pub fn into_files(self) -> BTreeMap<String, Vec<u8>> {
        self.files
    }
}

/// Limits applied before allocating while reading an untrusted archive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArchiveReadLimits {
    /// Maximum number of declared payload members.
    pub max_members: usize,
    /// Maximum accepted manifest byte length.
    pub max_manifest_bytes: u64,
    /// Maximum accepted byte length for one payload member.
    pub max_member_bytes: u64,
    /// Maximum accepted total uncompressed payload length.
    pub max_total_payload_bytes: u64,
}

impl Default for ArchiveReadLimits {
    fn default() -> Self {
        Self {
            max_members: DEFAULT_MAX_MEMBERS,
            max_manifest_bytes: DEFAULT_MAX_MANIFEST_BYTES,
            max_member_bytes: DEFAULT_MAX_MEMBER_BYTES,
            max_total_payload_bytes: DEFAULT_MAX_TOTAL_PAYLOAD_BYTES,
        }
    }
}

/// Errors from archive creation or strict archive validation.
#[derive(Debug, thiserror::Error)]
pub enum PrecacheError {
    /// Caller-provided member data cannot form a valid archive.
    #[error("invalid precache archive input: {0}")]
    InvalidInput(String),
    /// The archive is unsupported, malformed, incomplete, or fails integrity checks.
    #[error("invalid precache archive: {0}")]
    InvalidArchive(String),
    /// Local file-system publication or source access failed.
    #[error("precache archive I/O while {operation}: {source}")]
    Io {
        /// File-system operation that failed.
        operation: &'static str,
        /// Underlying failure.
        #[source]
        source: io::Error,
    },
}

/// Runtime-independent read and write operations for prepared-input archives.
pub struct PrecacheArchive;

impl PrecacheArchive {
    /// Writes a deterministic `tar+zstd` archive and atomically publishes it at `path`.
    ///
    /// A private temporary file is created beside `path`, synchronized, and renamed
    /// only after tar and zstd finalization succeeds. An existing regular file or
    /// link at `path` is atomically replaced on platforms where [`fs::rename`]
    /// supports replacement; a destination of any other type is refused rather
    /// than destroyed.
    ///
    /// The members and manifest must fit the default [`ArchiveReadLimits`], and
    /// the payload is additionally capped at [`MAX_DELIVERY_SNAPSHOT_BYTES`], so
    /// this writer cannot emit an archive that [`Self::read`] or the delivery
    /// decoder would refuse. Use [`Self::write_with_limits`] to select explicit
    /// limits.
    ///
    /// Temporary archives abandoned by a killed earlier process are not
    /// collected: a process killed between creating its temporary file and
    /// publishing leaves `.NAME.tmp.<pid>.<counter>` beside the destination,
    /// and nothing removes it. See [`Self::write_with_limits`].
    pub fn write(
        path: impl AsRef<Path>,
        config_provenance: Value,
        members: impl IntoIterator<Item = ArchiveMember>,
    ) -> Result<PrecacheManifest, PrecacheError> {
        Self::write_with_limits(
            path,
            config_provenance,
            members,
            ArchiveReadLimits::default(),
        )
    }

    /// Writes an archive while enforcing explicit member, manifest, and payload limits.
    ///
    /// The limits are the same shape the reader applies, so a producer can make
    /// its output acceptable to a reader configured with the same limits. The
    /// per-member and total payload ceilings are additionally capped at
    /// [`MAX_DELIVERY_SNAPSHOT_BYTES`], the delivery decoder's ceiling, so no
    /// caller can select limits that let this writer publish an archive no
    /// consumer accepts. The limits are checked before the temporary file is
    /// created, so a refused write leaves the destination directory untouched.
    ///
    /// The destination is inspected before anything is created: an existing
    /// destination that is neither a regular file nor a link is refused, because
    /// [`fs::rename`] replaces the directory entry regardless of type and would
    /// silently destroy a FIFO, socket, or device node. Links are replaced as
    /// links and never followed.
    ///
    /// This writer does not sweep same-directory siblings. A process killed
    /// between creating its temporary file and publishing leaves that file
    /// behind, nothing collects it, and it is named
    /// `.NAME.tmp.<pid>.<counter>` beside the destination. One observed leak
    /// was 21,785 B for a single `SIGKILL` mid-write, though a larger write
    /// leaves a larger file and repeated kills accumulate — so it is not
    /// closed. Sweeping by filename cannot prove ownership: a destination
    /// legally named `.prepared.tar.zst.tmp.<dead-pid>.0` is indistinguishable
    /// from an abandoned temporary file, and a process id absent from this
    /// process's pid namespace does not prove a writer in another namespace is
    /// dead, so a sweep can unlink a published archive or a live writer's file.
    pub fn write_with_limits(
        path: impl AsRef<Path>,
        config_provenance: Value,
        members: impl IntoIterator<Item = ArchiveMember>,
        limits: ArchiveReadLimits,
    ) -> Result<PrecacheManifest, PrecacheError> {
        let path = path.as_ref();
        let members = canonical_members(members)?;
        let manifest = manifest_for(config_provenance, &members)?;
        let manifest_bytes = serde_json::to_vec(&manifest).map_err(|error| {
            PrecacheError::InvalidInput(format!("serializing manifest JSON: {error}"))
        })?;
        validate_write_limits(&members, manifest_bytes.len(), limits)?;

        let parent = parent_directory(path)?;
        reject_non_regular_destination(path)?;
        let mut temporary = TemporaryArchive::create(parent, path)?;
        write_archive(temporary.file_mut(), &manifest_bytes, &members)?;
        temporary.sync_all()?;
        temporary.publish(path)?;
        sync_directory(parent)?;

        Ok(manifest)
    }

    /// Reads and strictly validates a prepared-input archive with default limits.
    pub fn read(path: impl AsRef<Path>) -> Result<PreparedInputArchive, PrecacheError> {
        Self::read_with_limits(path, ArchiveReadLimits::default())
    }

    /// Reads and strictly validates a prepared-input archive with caller-selected limits.
    ///
    /// The reader rejects unknown cache versions, malformed manifests, traversal,
    /// links and special tar entries, non-lexical or duplicate members, missing or
    /// unmanifested members, declared-size mismatches, and BLAKE3 mismatches.
    pub fn read_with_limits(
        path: impl AsRef<Path>,
        limits: ArchiveReadLimits,
    ) -> Result<PreparedInputArchive, PrecacheError> {
        let input = open_regular_archive(path.as_ref())?;
        let decoder = zstd::Decoder::new(input)
            .map_err(|error| invalid_archive(format!("opening zstd stream: {error}")))?
            .single_frame();
        let mut archive = tar::Archive::new(decoder);
        let (manifest, files) = {
            let mut entries = archive
                .entries()
                .map_err(|error| invalid_archive(format!("reading tar entries: {error}")))?;

            let mut manifest_entry = entries
                .next()
                .ok_or_else(|| invalid_archive("archive has no manifest member"))?
                .map_err(|error| invalid_archive(format!("reading manifest entry: {error}")))?;
            validate_regular_entry(&manifest_entry)?;
            let manifest_path = entry_path(&manifest_entry)?;
            if manifest_path != MANIFEST_MEMBER {
                return Err(invalid_archive(format!(
                    "first tar member must be {MANIFEST_MEMBER:?}, found {manifest_path:?}"
                )));
            }
            let manifest_bytes = read_entry(
                &mut manifest_entry,
                limits.max_manifest_bytes,
                "manifest member",
            )?;
            let manifest = serde_json::from_slice::<PrecacheManifest>(&manifest_bytes)
                .map_err(|error| invalid_archive(format!("decoding manifest JSON: {error}")))?;
            validate_manifest(&manifest, limits)?;

            let mut files = BTreeMap::new();
            for declaration in &manifest.files {
                let mut entry = entries
                    .next()
                    .ok_or_else(|| {
                        invalid_archive(format!(
                            "manifest member {:?} is missing from tar payload",
                            declaration.path
                        ))
                    })?
                    .map_err(|error| invalid_archive(format!("reading tar entry: {error}")))?;
                validate_regular_entry(&entry)?;

                let expected_path = payload_member_path(&declaration.path);
                let actual_path = entry_path(&entry)?;
                if actual_path != expected_path {
                    return Err(invalid_archive(format!(
                        "expected tar member {expected_path:?}, found {actual_path:?}"
                    )));
                }
                if entry.size() != declaration.byte_size {
                    return Err(invalid_archive(format!(
                        "member {:?} has declared size {}, tar size is {}",
                        declaration.path,
                        declaration.byte_size,
                        entry.size()
                    )));
                }

                let bytes = read_entry(&mut entry, limits.max_member_bytes, "payload member")?;
                if format_digest(&bytes) != declaration.blake3 {
                    return Err(invalid_archive(format!(
                        "member {:?} BLAKE3 digest does not match manifest",
                        declaration.path
                    )));
                }
                files.insert(declaration.path.clone(), bytes);
            }

            if let Some(extra) = entries.next() {
                let extra = extra.map_err(|error| {
                    invalid_archive(format!("reading extra tar entry: {error}"))
                })?;
                let path = entry_path(&extra)?;
                return Err(invalid_archive(format!(
                    "tar contains unmanifested member {path:?}"
                )));
            }
            (manifest, files)
        };

        // tar stops after the first zero header; require its second terminator,
        // zstd frame EOF, and physical EOF rather than accepting hidden suffixes.
        let mut decoder = archive.into_inner();
        let mut terminator = [0_u8; 512];
        decoder
            .read_exact(&mut terminator)
            .map_err(|error| invalid_archive(format!("reading tar terminator: {error}")))?;
        if terminator.iter().any(|byte| *byte != 0) {
            return Err(invalid_archive("tar terminator contains nonzero bytes"));
        }
        let mut byte = [0_u8; 1];
        if decoder
            .read(&mut byte)
            .map_err(|error| invalid_archive(format!("reading zstd frame end: {error}")))?
            != 0
        {
            return Err(invalid_archive("tar contains trailing data"));
        }
        if decoder
            .finish()
            .read(&mut byte)
            .map_err(|error| invalid_archive(format!("reading compressed archive end: {error}")))?
            != 0
        {
            return Err(invalid_archive("zstd frame has trailing bytes"));
        }

        Ok(PreparedInputArchive { manifest, files })
    }
}

fn canonical_members(
    members: impl IntoIterator<Item = ArchiveMember>,
) -> Result<Vec<ArchiveMember>, PrecacheError> {
    let mut members = members.into_iter().collect::<Vec<_>>();
    for member in &members {
        validate_logical_path(&member.path, PrecacheError::InvalidInput)?;
    }
    members.sort_unstable_by(|left, right| left.path.cmp(&right.path));

    for pair in members.windows(2) {
        if pair[0].path == pair[1].path {
            return Err(PrecacheError::InvalidInput(format!(
                "duplicate member path {:?}",
                pair[0].path
            )));
        }
    }
    Ok(members)
}

fn manifest_for(
    config_provenance: Value,
    members: &[ArchiveMember],
) -> Result<PrecacheManifest, PrecacheError> {
    let files = members
        .iter()
        .map(|member| {
            Ok(PrecacheFile {
                path: member.path.clone(),
                byte_size: u64::try_from(member.bytes.len()).map_err(|_| {
                    PrecacheError::InvalidInput(format!(
                        "member {:?} is larger than u64",
                        member.path
                    ))
                })?,
                blake3: format_digest(&member.bytes),
            })
        })
        .collect::<Result<Vec<_>, PrecacheError>>()?;

    Ok(PrecacheManifest {
        cache_format_version: CACHE_FORMAT_VERSION,
        config_provenance,
        files,
    })
}

/// Rejects producer input the paired reader would refuse, before any file is created.
///
/// The reader validates the manifest and every member it decodes, and the
/// delivery decoder caps a decoded snapshot at [`MAX_DELIVERY_SNAPSHOT_BYTES`].
/// A writer that skipped these checks could emit an archive one of its own
/// consumers rejects, which is a defect in the writer rather than in either
/// consumer.
fn validate_write_limits(
    members: &[ArchiveMember],
    manifest_bytes: usize,
    limits: ArchiveReadLimits,
) -> Result<(), PrecacheError> {
    if members.len() > limits.max_members {
        return Err(PrecacheError::InvalidInput(format!(
            "archive declares {} members, exceeding configured limit {}",
            members.len(),
            limits.max_members
        )));
    }
    let manifest_bytes = u64::try_from(manifest_bytes)
        .map_err(|_| PrecacheError::InvalidInput("manifest is larger than u64".to_owned()))?;
    if manifest_bytes > limits.max_manifest_bytes {
        return Err(PrecacheError::InvalidInput(format!(
            "manifest size {manifest_bytes} exceeds configured limit {}",
            limits.max_manifest_bytes
        )));
    }

    let mut total = 0_u64;
    let mut largest = 0_u64;
    for member in members {
        let size = u64::try_from(member.bytes.len()).map_err(|_| {
            PrecacheError::InvalidInput(format!("member {:?} is larger than u64", member.path))
        })?;
        largest = largest.max(size);
        total = total.checked_add(size).ok_or_else(|| {
            PrecacheError::InvalidInput("archive payload size total overflows u64".to_owned())
        })?;
    }
    check_payload_limits(total, largest, limits)
}

/// Applies the payload ceilings shared by the reader and the delivery decoder.
///
/// The effective ceiling is the caller's reader limit capped at
/// [`MAX_DELIVERY_SNAPSHOT_BYTES`]: an archive larger than that can be written
/// but never delivered, so the writer refuses it instead of publishing an
/// artifact no consumer accepts. The ceiling bounds decoded bytes only; it is
/// not a bound on resident memory.
fn check_payload_limits(
    total: u64,
    largest: u64,
    limits: ArchiveReadLimits,
) -> Result<(), PrecacheError> {
    let member_ceiling = limits.max_member_bytes.min(MAX_DELIVERY_SNAPSHOT_BYTES);
    if largest > member_ceiling {
        return Err(PrecacheError::InvalidInput(format!(
            "archive member size {largest} exceeds the writer ceiling {member_ceiling}"
        )));
    }
    let total_ceiling = limits
        .max_total_payload_bytes
        .min(MAX_DELIVERY_SNAPSHOT_BYTES);
    if total > total_ceiling {
        return Err(PrecacheError::InvalidInput(format!(
            "archive payload total {total} exceeds the writer ceiling {total_ceiling}"
        )));
    }
    Ok(())
}

fn write_archive(
    output: &mut File,
    manifest_bytes: &[u8],
    members: &[ArchiveMember],
) -> Result<(), PrecacheError> {
    let encoder = zstd::Encoder::new(output, 3).map_err(|source| PrecacheError::Io {
        operation: "starting zstd encoder",
        source,
    })?;
    let mut builder = tar::Builder::new(encoder);
    append_tar_file(&mut builder, MANIFEST_MEMBER, manifest_bytes)?;
    for member in members {
        append_tar_file(
            &mut builder,
            &payload_member_path(&member.path),
            &member.bytes,
        )?;
    }
    builder.finish().map_err(|source| PrecacheError::Io {
        operation: "finishing tar archive",
        source,
    })?;
    let encoder = builder.into_inner().map_err(|source| PrecacheError::Io {
        operation: "recovering zstd encoder",
        source,
    })?;
    encoder.finish().map_err(|source| PrecacheError::Io {
        operation: "finishing zstd archive",
        source,
    })?;
    Ok(())
}

fn append_tar_file(
    builder: &mut tar::Builder<zstd::Encoder<&mut File>>,
    path: &str,
    bytes: &[u8],
) -> Result<(), PrecacheError> {
    let mut header = Header::new_gnu();
    header.set_entry_type(EntryType::file());
    header.set_size(u64::try_from(bytes.len()).map_err(|_| {
        PrecacheError::InvalidInput(format!("tar member {path:?} is larger than u64"))
    })?);
    header.set_mode(0o600);
    header.set_uid(0);
    header.set_gid(0);
    header.set_mtime(0);
    header.set_cksum();
    builder
        .append_data(&mut header, path, Cursor::new(bytes))
        .map_err(|source| PrecacheError::Io {
            operation: "adding tar member",
            source,
        })
}

fn validate_manifest(
    manifest: &PrecacheManifest,
    limits: ArchiveReadLimits,
) -> Result<(), PrecacheError> {
    if manifest.cache_format_version != CACHE_FORMAT_VERSION {
        return Err(invalid_archive(format!(
            "unsupported cache format version {}; expected {}",
            manifest.cache_format_version, CACHE_FORMAT_VERSION
        )));
    }
    if manifest.files.len() > limits.max_members {
        return Err(invalid_archive(format!(
            "manifest declares {} members, exceeding configured limit {}",
            manifest.files.len(),
            limits.max_members
        )));
    }

    let mut total = 0_u64;
    let mut previous = None::<&str>;
    for declaration in &manifest.files {
        validate_logical_path(&declaration.path, PrecacheError::InvalidArchive)?;
        if previous.is_some_and(|path| path >= declaration.path.as_str()) {
            return Err(invalid_archive(format!(
                "manifest paths must be strictly lexical: {:?}",
                declaration.path
            )));
        }
        previous = Some(&declaration.path);

        validate_digest(&declaration.blake3)?;
        if declaration.byte_size > limits.max_member_bytes {
            return Err(invalid_archive(format!(
                "member {:?} exceeds configured per-member limit",
                declaration.path
            )));
        }
        total = total
            .checked_add(declaration.byte_size)
            .ok_or_else(|| invalid_archive("manifest payload size total overflows u64"))?;
    }
    if total > limits.max_total_payload_bytes {
        return Err(invalid_archive(format!(
            "manifest payload total {total} exceeds configured limit {}",
            limits.max_total_payload_bytes
        )));
    }
    Ok(())
}

fn validate_regular_entry(entry: &Entry<'_, impl Read>) -> Result<(), PrecacheError> {
    if !entry.header().entry_type().is_file() {
        return Err(invalid_archive(format!(
            "tar member has unsupported entry type {:?}",
            entry.header().entry_type()
        )));
    }
    Ok(())
}

fn entry_path(entry: &Entry<'_, impl Read>) -> Result<String, PrecacheError> {
    let raw = entry.path_bytes();
    let path = std::str::from_utf8(raw.as_ref())
        .map_err(|_| invalid_archive("tar member path is not valid UTF-8"))?;
    validate_archive_path(path)?;
    Ok(path.to_owned())
}

fn validate_logical_path(
    path: &str,
    make_error: impl FnOnce(String) -> PrecacheError + Copy,
) -> Result<(), PrecacheError> {
    validate_relative_path(path, make_error)
}

fn validate_archive_path(path: &str) -> Result<(), PrecacheError> {
    validate_relative_path(path, PrecacheError::InvalidArchive)
}

fn validate_relative_path(
    path: &str,
    make_error: impl FnOnce(String) -> PrecacheError + Copy,
) -> Result<(), PrecacheError> {
    if path.is_empty()
        || path.starts_with('/')
        || path.ends_with('/')
        || path.contains('\\')
        || path.as_bytes().contains(&0)
        || path
            .split('/')
            .any(|component| component.is_empty() || component == "." || component == "..")
    {
        return Err(make_error(format!(
            "member path {path:?} is not a safe relative POSIX path"
        )));
    }
    Ok(())
}

fn validate_digest(digest: &str) -> Result<(), PrecacheError> {
    let Some(hex) = digest.strip_prefix("blake3:") else {
        return Err(invalid_archive(
            "manifest digest must have a blake3: prefix",
        ));
    };
    if hex.len() != 64
        || !hex
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(invalid_archive(
            "manifest digest must contain 64 lowercase hexadecimal bytes",
        ));
    }
    Ok(())
}

fn read_entry(
    entry: &mut Entry<'_, impl Read>,
    max_bytes: u64,
    member_kind: &str,
) -> Result<Vec<u8>, PrecacheError> {
    let size = entry.size();
    if size > max_bytes {
        return Err(invalid_archive(format!(
            "{member_kind} size {size} exceeds configured limit {max_bytes}"
        )));
    }
    let expected_len = usize::try_from(size)
        .map_err(|_| invalid_archive(format!("{member_kind} size cannot fit in memory")))?;
    let mut bytes = Vec::new();
    let mut buffer = [0_u8; 64 * 1024];
    while bytes.len() < expected_len {
        let remaining = expected_len - bytes.len();
        let chunk_size = remaining.min(buffer.len());
        let count = entry
            .read(&mut buffer[..chunk_size])
            .map_err(|error| invalid_archive(format!("reading {member_kind}: {error}")))?;
        if count == 0 {
            return Err(invalid_archive(format!(
                "{member_kind} is truncated: expected {size} bytes, found {}",
                bytes.len()
            )));
        }
        bytes.try_reserve(count).map_err(|error| {
            invalid_archive(format!(
                "allocating {member_kind} within configured limit: {error}"
            ))
        })?;
        bytes.extend_from_slice(&buffer[..count]);
    }
    Ok(bytes)
}

#[cfg(target_os = "linux")]
fn open_regular_archive(path: &Path) -> Result<File, PrecacheError> {
    use std::{
        ffi::{CString, OsStr},
        os::{
            fd::{AsRawFd, FromRawFd},
            unix::ffi::OsStrExt,
        },
        path::Component,
    };

    // Linux descriptor-relative walk: each component is opened with openat
    // relative to the preceding directory descriptor with O_NOFOLLOW, which
    // prevents symlink redirection and pins each already-opened directory
    // descriptor against rename or deletion. A component replaced with an
    // ordinary directory mid-walk is still possible, so the leaf descriptor
    // check below remains the final regular-file gate. Directories use O_PATH
    // so a search-only (execute-only) parent needs no read permission;
    // symlinked parents are rejected by O_DIRECTORY|O_NOFOLLOW at the
    // component's own open. O_NONBLOCK on the leaf keeps a FIFO from blocking
    // the open; it has no effect on regular-file reads.
    const DIRECTORY_FLAGS: libc::c_int =
        libc::O_PATH | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
    const FILE_FLAGS: libc::c_int =
        libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC;
    let mut directory = {
        use std::os::unix::fs::OpenOptionsExt;
        OpenOptions::new()
            .read(true)
            .custom_flags(DIRECTORY_FLAGS)
            .open(if path.is_absolute() { "/" } else { "." })
            .map_err(|source| PrecacheError::Io {
                operation: "opening archive path root",
                source,
            })?
    };
    let mut components = path
        .components()
        .filter_map(|component| match component {
            Component::Normal(name) => Some(name),
            Component::ParentDir => Some(OsStr::new("..")),
            _ => None,
        })
        .peekable();
    if components.peek().is_none() {
        return Err(invalid_archive("archive path has no file name"));
    }
    while let Some(component) = components.next() {
        let name = CString::new(component.as_bytes())
            .map_err(|_| invalid_archive("archive path contains a NUL byte"))?;
        let flags = if components.peek().is_some() {
            DIRECTORY_FLAGS
        } else {
            FILE_FLAGS
        };
        // SAFETY: name is NUL-terminated and outlives the call; directory
        // remains open for its duration. Neither flag set includes O_CREAT, so
        // openat reads no variadic mode argument.
        let descriptor = unsafe { libc::openat(directory.as_raw_fd(), name.as_ptr(), flags) };
        if descriptor < 0 {
            return Err(PrecacheError::Io {
                operation: "opening archive path without following links",
                source: io::Error::last_os_error(),
            });
        }
        // SAFETY: a successful openat returns a newly owned descriptor, whose
        // ownership transfers to the File here.
        directory = unsafe { File::from_raw_fd(descriptor) };
    }
    if !directory
        .metadata()
        .map_err(|source| PrecacheError::Io {
            operation: "inspecting opened archive",
            source,
        })?
        .is_file()
    {
        return Err(invalid_archive("opened archive is not a regular file"));
    }
    Ok(directory)
}

#[cfg(not(target_os = "linux"))]
fn open_regular_archive(path: &Path) -> Result<File, PrecacheError> {
    // Without descriptor-relative no-follow opens this rejects an existing
    // leaf link but cannot close a concurrent replacement race; callers must
    // trust the archive's parent directory. The descriptor check remains
    // authoritative after acquisition.
    let source_metadata = fs::symlink_metadata(path).map_err(|source| PrecacheError::Io {
        operation: "inspecting archive path",
        source,
    })?;
    if !source_metadata.file_type().is_file() {
        return Err(invalid_archive("archive path is not a regular file"));
    }

    let file = File::open(path).map_err(|source| PrecacheError::Io {
        operation: "opening archive",
        source,
    })?;
    if !file
        .metadata()
        .map_err(|source| PrecacheError::Io {
            operation: "inspecting opened archive",
            source,
        })?
        .is_file()
    {
        return Err(invalid_archive("opened archive is not a regular file"));
    }
    Ok(file)
}

fn payload_member_path(path: &str) -> String {
    format!("{PAYLOAD_PREFIX}{path}")
}

fn format_digest(bytes: &[u8]) -> String {
    format!("blake3:{}", blake3::hash(bytes).to_hex())
}

fn parent_directory(path: &Path) -> Result<&Path, PrecacheError> {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .or(Some(Path::new(".")))
        .filter(|_| path.file_name().is_some())
        .ok_or_else(|| {
            PrecacheError::InvalidInput("archive destination has no file name".to_owned())
        })
}

/// A same-directory temporary archive that removes itself unless it is published.
///
/// The guard covers every failure the process can observe: an error return, a
/// panic while tar or zstd writes, and a dropped future. A `SIGKILL` cannot run
/// this destructor, so a process killed mid-write leaves its temporary file
/// behind and nothing collects it.
struct TemporaryArchive {
    path: Option<PathBuf>,
    file: Option<File>,
}

impl TemporaryArchive {
    fn create(parent: &Path, destination: &Path) -> Result<Self, PrecacheError> {
        let (path, file) = create_temporary_file(parent, destination)?;
        Ok(Self {
            path: Some(path),
            file: Some(file),
        })
    }

    /// Borrows the open temporary file. The file is present until publication.
    #[expect(
        clippy::expect_used,
        reason = "invariant: only `publish`, which consumes the archive, takes the file"
    )]
    fn file_mut(&mut self) -> &mut File {
        self.file
            .as_mut()
            .expect("temporary archive file is present until publication")
    }

    fn sync_all(&self) -> Result<(), PrecacheError> {
        self.file
            .as_ref()
            .ok_or_else(|| PrecacheError::Io {
                operation: "synchronizing temporary archive",
                source: std::io::Error::other("the temporary archive was already published"),
            })?
            .sync_all()
            .map_err(|source| PrecacheError::Io {
                operation: "synchronizing temporary archive",
                source,
            })
    }

    /// Closes the file and renames it onto `destination`, disarming cleanup.
    fn publish(mut self, destination: &Path) -> Result<(), PrecacheError> {
        drop(self.file.take());
        let path = self.path.take().ok_or_else(|| PrecacheError::Io {
            operation: "publishing temporary archive",
            source: std::io::Error::other("the temporary archive was already published"),
        })?;
        match fs::rename(&path, destination) {
            Ok(()) => Ok(()),
            Err(source) => {
                // Re-arm so the guard removes the unpublished temporary file.
                self.path = Some(path);
                Err(PrecacheError::Io {
                    operation: "atomically publishing archive",
                    source,
                })
            }
        }
    }
}

impl Drop for TemporaryArchive {
    fn drop(&mut self) {
        drop(self.file.take());
        if let Some(path) = self.path.take() {
            let _ = fs::remove_file(path);
        }
    }
}

fn create_temporary_file(
    parent: &Path,
    destination: &Path,
) -> Result<(PathBuf, File), PrecacheError> {
    let file_name = destination.file_name().ok_or_else(|| {
        PrecacheError::InvalidInput("archive destination has no file name".to_owned())
    })?;
    for _ in 0..128 {
        let counter = TEMPORARY_COUNTER.fetch_add(1, Ordering::Relaxed);
        let temporary_path = parent.join(temporary_file_name(file_name, counter));
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        match options.open(&temporary_path) {
            Ok(file) => return Ok((temporary_path, file)),
            Err(source) if source.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(source) => {
                return Err(PrecacheError::Io {
                    operation: "creating same-directory temporary archive",
                    source,
                });
            }
        }
    }
    Err(PrecacheError::Io {
        operation: "creating unique same-directory temporary archive",
        source: io::Error::new(
            io::ErrorKind::AlreadyExists,
            "temporary archive name collision limit reached",
        ),
    })
}

/// Builds the same-directory temporary name for `file_name`:
/// `.` + bounded destination stem + `.tmp.<pid>.<counter>`.
///
/// This is the single owner of the temporary-name shape. The destination name
/// is embedded so an orphaned temporary file is identifiable, but it is
/// bounded: appending `".tmp.<pid>.<counter>"` to a destination name close to
/// `NAME_MAX` would otherwise exceed the per-component limit and fail a
/// destination that is itself a legal name.
fn temporary_file_name(file_name: &OsStr, counter: u64) -> OsString {
    let mut temporary_name = OsString::from(".");
    temporary_name.push(bounded_temporary_stem(file_name));
    temporary_name.push(format!(".tmp.{}.{}", std::process::id(), counter));
    temporary_name
}

/// Truncates the embedded destination name so the temporary name stays inside
/// the platform's per-component limit.
///
/// This is Unix-only. A non-Unix destination near `NAME_MAX` is not shortened,
/// so its temporary name exceeds the limit and the write fails with
/// `ENAMETOOLONG`; the destination is legal but this writer cannot publish it.
#[cfg(unix)]
fn bounded_temporary_stem(file_name: &OsStr) -> &OsStr {
    use std::os::unix::ffi::OsStrExt;

    // 128 bytes plus the fixed `.tmp.<pid>.<counter>` suffix stays under the
    // 255-byte `NAME_MAX` used by every supported Unix target.
    const MAX_EMBEDDED_BYTES: usize = 128;
    let bytes = file_name.as_bytes();
    if bytes.len() <= MAX_EMBEDDED_BYTES {
        file_name
    } else {
        OsStr::from_bytes(&bytes[..MAX_EMBEDDED_BYTES])
    }
}

/// Non-Unix targets keep the destination name unchanged; their path-length
/// rules are enforced by the file-system call itself.
#[cfg(not(unix))]
fn bounded_temporary_stem(file_name: &OsStr) -> &OsStr {
    file_name
}

/// Refuses to publish over a destination that is neither absent nor a regular
/// file or link.
///
/// [`fs::rename`] replaces the destination directory entry regardless of its
/// type, so an unchecked destination that is a FIFO, socket, or device node
/// would be silently destroyed by an otherwise successful publication. Links
/// are accepted and replaced as links rather than followed. The inspection is
/// advisory against concurrent replacement: it keeps a static special-file
/// destination from being destroyed, not a racing one.
fn reject_non_regular_destination(path: &Path) -> Result<(), PrecacheError> {
    match fs::symlink_metadata(path) {
        Ok(metadata) => {
            let file_type = metadata.file_type();
            if file_type.is_file() || file_type.is_symlink() {
                Ok(())
            } else {
                Err(PrecacheError::InvalidInput(format!(
                    "archive destination {} is not a regular file",
                    path.display()
                )))
            }
        }
        Err(source) if source.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(source) => Err(PrecacheError::Io {
            operation: "inspecting archive destination",
            source,
        }),
    }
}

fn sync_directory(path: &Path) -> Result<(), PrecacheError> {
    #[cfg(unix)]
    {
        File::open(path)
            .and_then(|directory| directory.sync_all())
            .map_err(|source| PrecacheError::Io {
                operation: "synchronizing archive directory",
                source,
            })
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        Ok(())
    }
}

fn invalid_archive(message: impl Into<String>) -> PrecacheError {
    PrecacheError::InvalidArchive(message.into())
}

#[cfg(test)]
mod writer_ceiling_tests {
    use super::*;

    #[test]
    fn the_writer_ceiling_is_the_delivery_decoder_ceiling() {
        let limits = ArchiveReadLimits::default();
        assert!(
            check_payload_limits(
                MAX_DELIVERY_SNAPSHOT_BYTES,
                MAX_DELIVERY_SNAPSHOT_BYTES,
                limits
            )
            .is_ok(),
            "an archive exactly at the delivery ceiling must be writable"
        );

        let error = check_payload_limits(MAX_DELIVERY_SNAPSHOT_BYTES + 1, 1, limits)
            .expect_err("a total above the delivery ceiling must be refused");
        assert!(error.to_string().contains("writer ceiling"), "{error}");

        let error = check_payload_limits(1, MAX_DELIVERY_SNAPSHOT_BYTES + 1, limits)
            .expect_err("a member above the delivery ceiling must be refused");
        assert!(error.to_string().contains("writer ceiling"), "{error}");
    }

    #[test]
    fn a_caller_limit_below_the_delivery_ceiling_still_wins() {
        let limits = ArchiveReadLimits {
            max_member_bytes: 2,
            max_total_payload_bytes: 3,
            ..ArchiveReadLimits::default()
        };
        assert!(check_payload_limits(3, 2, limits).is_ok());
        assert!(check_payload_limits(4, 2, limits).is_err());
        assert!(check_payload_limits(3, 3, limits).is_err());
    }
}

#[cfg(test)]
mod temporary_archive_tests {
    use super::*;

    #[test]
    fn an_unpublished_temporary_archive_removes_itself() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let destination = directory.path().join("prepared.tar.zst");
        let temporary =
            TemporaryArchive::create(directory.path(), &destination).expect("temporary archive");
        let path = temporary.path.clone().expect("temporary path");
        assert!(path.exists());

        drop(temporary);

        assert!(
            !path.exists(),
            "an unpublished temporary archive must not survive its guard"
        );
        assert!(!destination.exists());
    }
}
