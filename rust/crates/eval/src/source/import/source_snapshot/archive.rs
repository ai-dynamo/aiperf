// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Streaming complete retained-source archives; no mutable origin is reopened.

use super::{
    AcquiredSource, SOURCE_TREE_DOMAIN, SourceArtifact, SourceEntry, SourceEntryKind, SourcePath,
    SourcePayload, SourceTreeSnapshot, capture_source_file, digest_entries,
};
use crate::model::wire::import::{HarborDatasetSourceLimits, HarborImportError};
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeSet,
    fs,
    io::{Read, Write},
    os::unix::fs::PermissionsExt,
    path::Path,
    sync::Arc,
};

const SCHEMA: &str = "aiperf.eval.retained-source/1";
const MANIFEST: &str = "source-manifest.json";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Metadata {
    schema: String,
    primary_path: String,
    is_tree: bool,
    #[serde(deserialize_with = "Option::deserialize")]
    local_root_name: Option<String>,
    source_digest: ArtifactDigest,
}

fn invalid() -> HarborImportError {
    HarborImportError::InvalidPackage("invalid retained source archive".into())
}

fn io_unavailable(error: std::io::Error) -> HarborImportError {
    HarborImportError::Unavailable(format!("retained source archive I/O: {:?}", error.kind()))
}

fn captured_path(path: &str) -> Result<SourcePath, HarborImportError> {
    if path.as_bytes().contains(&0)
        || path
            .split('/')
            .any(|part| part.is_empty() || part == "." || part == "..")
    {
        return Err(invalid());
    }
    SourcePath::parse(path)
}

fn append<W: Write>(
    archive: &mut tar::Builder<W>,
    path: &str,
    kind: tar::EntryType,
    mode: u32,
    length: u64,
    input: impl Read,
) -> Result<(), HarborImportError> {
    let mut header = tar::Header::new_gnu();
    header.set_mode(mode);
    header.set_uid(0);
    header.set_gid(0);
    header.set_mtime(0);
    header.set_entry_type(kind);
    header.set_size(length);

    header.set_cksum();
    archive
        .append_data(&mut header, path, input)
        .map_err(io_unavailable)
}

// This is the AIPerf-owned canonical source wire, not upstream task-tar ingestion.
// Keep tar-rs framing while admitting only record forms emitted by its GNU writer.
struct LogicalEntry<'a, R: Read> {
    entry: tar::Entry<'a, R>,
    long_name: Option<Vec<u8>>,
}

impl<R: Read> LogicalEntry<'_, R> {
    fn path_bytes(&self) -> std::borrow::Cow<'_, [u8]> {
        match &self.long_name {
            Some(name) => std::borrow::Cow::Borrowed(name),
            None => self.entry.path_bytes(),
        }
    }
}

fn next_source_entry<'a, R: Read>(
    entries: &mut tar::Entries<'a, R>,
    maximum_metadata_bytes: u64,
) -> Result<Option<LogicalEntry<'a, R>>, HarborImportError> {
    let mut long_name = None;
    loop {
        let Some(mut entry) = entries.next().transpose().map_err(|_| invalid())? else {
            if long_name.is_some() {
                return Err(invalid());
            }
            return Ok(None);
        };
        match entry.header().entry_type() {
            tar::EntryType::GNULongName => {
                if long_name.is_some() || entry.size() > maximum_metadata_bytes {
                    return Err(invalid());
                }
                let mut bytes = Vec::new();
                entry.read_to_end(&mut bytes).map_err(|_| invalid())?;
                if bytes.last() == Some(&0) {
                    bytes.pop();
                }
                long_name = Some(bytes);
            }
            tar::EntryType::Regular | tar::EntryType::Directory => {
                return Ok(Some(LogicalEntry { entry, long_name }));
            }
            _ => return Err(invalid()),
        }
    }
}

impl AcquiredSource {
    /// Streams the complete original source, including verifier and solution context.
    /// Metadata preserves primary-file and local naming context; this grants no execution authority.
    pub fn write_retained_archive(&self, output: impl Write) -> Result<(), HarborImportError> {
        let metadata = serde_json::to_vec(&Metadata {
            schema: SCHEMA.into(),
            primary_path: self.primary_path.as_str().into(),
            is_tree: matches!(&self.artifact, SourceArtifact::Tree(_)),
            local_root_name: self.local_root_name.clone(),
            source_digest: self.source_digest(),
        })
        .map_err(|_| invalid())?;
        let mut archive = tar::Builder::new(output);
        append(
            &mut archive,
            MANIFEST,
            tar::EntryType::Regular,
            0o644,
            metadata.len() as u64,
            metadata.as_slice(),
        )?;
        match &self.artifact {
            SourceArtifact::File(_) => append(
                &mut archive,
                &format!("source/{}", self.primary_path.as_str()),
                tar::EntryType::Regular,
                0o644,
                self.primary_bytes.len() as u64,
                self.primary_bytes.as_ref(),
            )?,
            SourceArtifact::Tree(tree) => {
                for entry in &tree.entries {
                    let kind = match entry.kind {
                        SourceEntryKind::Directory => tar::EntryType::Directory,
                        SourceEntryKind::File => tar::EntryType::Regular,
                    };
                    append(
                        &mut archive,
                        &format!("source/{}", entry.path.as_str()),
                        kind,
                        entry.mode,
                        entry.payload.length,
                        entry.payload.reader(),
                    )?;
                }
            }
        }
        archive.finish().map_err(io_unavailable)
    }

    /// Reloads original source into anonymous custody without materializing archive paths.
    /// The caller supplies existing metadata and source budgets; payloads remain streamed/spooled.
    /// Self-consistency is not independent provenance or permission to execute the source.
    pub fn read_retained_archive(
        input: impl Read,
        maximum_metadata_bytes: u64,
        source_limits: HarborDatasetSourceLimits,
    ) -> Result<Self, HarborImportError> {
        if source_limits.bytes == 0 || source_limits.entries == 0 {
            return Err(invalid());
        }
        let mut total_bytes = 0_u64;
        let mut archive = tar::Archive::new(input);
        let metadata;
        let spool = tempfile::tempfile().map_err(io_unavailable)?;
        spool
            .set_permissions(fs::Permissions::from_mode(0o600))
            .map_err(io_unavailable)?;
        let spool = Arc::new(spool);
        let mut captured: Vec<SourceEntry> = Vec::new();
        let mut directories = BTreeSet::new();
        {
            let mut entries = archive.entries().map_err(|_| invalid())?.raw(true);
            let mut first =
                next_source_entry(&mut entries, maximum_metadata_bytes)?.ok_or_else(invalid)?;
            if first.path_bytes().as_ref() != MANIFEST.as_bytes()
                || first.entry.header().entry_type() != tar::EntryType::Regular
                || first.entry.header().mode().map_err(|_| invalid())? != 0o644
                || first
                    .entry
                    .size()
                    .checked_add(first.long_name.as_ref().map_or(0, |name| name.len() as u64))
                    .is_none_or(|bytes| bytes > maximum_metadata_bytes)
            {
                return Err(invalid());
            }
            let mut bytes = Vec::new();
            first.entry.read_to_end(&mut bytes).map_err(|_| invalid())?;
            metadata = serde_json::from_slice::<Metadata>(&bytes).map_err(|_| invalid())?;
            if metadata.schema != SCHEMA {
                return Err(invalid());
            }
            captured_path(&metadata.primary_path)?;
            drop(first);
            while let Some(mut logical) = next_source_entry(&mut entries, maximum_metadata_bytes)? {
                let raw = logical.path_bytes();
                let path = std::str::from_utf8(raw.as_ref())
                    .map_err(|_| invalid())?
                    .strip_prefix("source/")
                    .ok_or_else(invalid)?;
                // Tar directory names may carry one trailing slash; the source contract does not.
                let path = if logical.entry.header().entry_type().is_dir() {
                    path.strip_suffix('/').unwrap_or(path)
                } else {
                    path
                };
                let path = captured_path(path)?;
                let entry = &mut logical.entry;

                total_bytes = total_bytes.checked_add(entry.size()).ok_or_else(invalid)?;
                if total_bytes > source_limits.bytes || captured.len() >= source_limits.entries {
                    return Err(invalid());
                }
                if path
                    .as_str()
                    .rsplit_once('/')
                    .is_some_and(|(parent, _)| !directories.contains(parent))
                {
                    return Err(invalid());
                }
                if captured.last().is_some_and(|last| last.path >= path) {
                    return Err(invalid());
                }
                let mode = entry.header().mode().map_err(|_| invalid())?;
                let (kind, payload) = match entry.header().entry_type() {
                    tar::EntryType::Directory if mode == 0o755 && entry.size() == 0 => {
                        (SourceEntryKind::Directory, SourcePayload::empty(&spool))
                    }
                    tar::EntryType::Regular if mode == 0o644 || mode == 0o755 => {
                        let length = entry.size();
                        let payload =
                            capture_source_file(entry, Path::new(path.as_str()), length, &spool)?;
                        (SourceEntryKind::File, payload)
                    }
                    _ => return Err(invalid()),
                };
                if kind == SourceEntryKind::Directory {
                    directories.insert(path.as_str().to_owned());
                }
                captured.push(SourceEntry {
                    path,
                    kind,
                    mode,
                    payload,
                });
            }
        }
        let mut remainder = archive.into_inner();
        let mut buffer = [0u8; 8192];
        loop {
            let read = match remainder.read(&mut buffer) {
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                result => result.map_err(|_| invalid())?,
            };
            if read == 0 {
                break;
            }
            if buffer[..read].iter().any(|byte| *byte != 0) {
                return Err(invalid());
            }
        }
        let source = if metadata.is_tree {
            let digest = digest_entries(SOURCE_TREE_DOMAIN, &captured)?;
            Self::tree(
                &metadata.primary_path,
                SourceTreeSnapshot {
                    entries: captured,
                    digest,
                },
            )?
        } else {
            let [entry] = captured.as_slice() else {
                return Err(invalid());
            };
            if entry.path.as_str() != "task.json"
                || metadata.primary_path != "task.json"
                || entry.kind != SourceEntryKind::File
                || entry.mode != 0o644
            {
                return Err(invalid());
            }
            let bytes = Arc::clone(entry.payload.bytes()?);
            Self {
                primary_path: entry.path.clone(),
                primary_bytes: Arc::clone(&bytes),
                artifact: SourceArtifact::File(bytes),
                local_root_name: None,
            }
        }
        .with_local_root_name(metadata.local_root_name);
        if source.source_digest() != metadata.source_digest {
            return Err(invalid());
        }
        Ok(source)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs::File,
        io::{Seek, SeekFrom},
    };
    const METADATA_BOUND: u64 = 64 * 1024 * 1024;
    const SOURCE_LIMITS: HarborDatasetSourceLimits = HarborDatasetSourceLimits {
        bytes: 16 * 1024 * 1024,
        entries: 64,
    };

    /// Minimal Harbor-compatible task package for the retained-archive identity proof.
    const TASK_TOML: &str = r#"schema_version = "1.1"

[task]
name = "example/retained-identity"

[native_graph]
profile = "externally_driven"
adapter_manifest = "adapters.toml"
driver = "driver-adapter"
external_driver_factory_id = "terminal_v1"
[environment]
network = "public"

[agent]
network = "public"
timeout_sec = 90.0

[verifier]
environment_mode = "separate"
timeout_sec = 30.0
"#;

    const ADAPTERS_TOML: &str = r#"[[adapters]]
id = "driver-adapter"
role = "driver"
argv = ["tools/driver.sh"]
executable = "tools/driver.sh"
"#;

    #[test]
    fn retained_normalization_preserves_independent_original_package_identity() {
        let task = tempfile::tempdir().unwrap();
        fs::create_dir_all(task.path().join("environment")).unwrap();
        fs::create_dir_all(task.path().join("tests")).unwrap();
        fs::create_dir_all(task.path().join("solution")).unwrap();
        fs::create_dir_all(task.path().join("tools")).unwrap();
        fs::write(task.path().join("environment/Dockerfile"), "FROM scratch\n").unwrap();
        fs::write(task.path().join("instruction.md"), "Do work.\n").unwrap();
        fs::write(task.path().join("tests/test.sh"), "exit 0\n").unwrap();
        fs::write(
            task.path().join("solution/solve.sh"),
            "write answer.txt 42\n",
        )
        .unwrap();
        fs::write(task.path().join("tools/driver.sh"), "#!/bin/sh\nexit 0\n").unwrap();
        fs::write(task.path().join("task.toml"), TASK_TOML).unwrap();
        fs::write(task.path().join("adapters.toml"), ADAPTERS_TOML).unwrap();
        let original = crate::source::import::HarborImporter::new(
            &crate::source::import::NativeSourceAcquirer,
        )
        .import(&crate::source::import::HarborSource::local(task.path().to_string_lossy()).unwrap())
        .unwrap();
        let source = original.package.retained_source().clone();
        let name = original.package.id().to_owned();
        let expected = original.report.clone();
        drop(original);
        let (bytes, entries) = source.source_usage();
        let mut archive = Vec::new();
        source.write_retained_archive(&mut archive).unwrap();
        let source = AcquiredSource::read_retained_archive(
            archive.as_slice(),
            METADATA_BOUND,
            HarborDatasetSourceLimits { bytes, entries },
        )
        .unwrap();
        let imported =
            crate::source::import::HarborImporter::import_named_acquired(source, &name).unwrap();
        assert_eq!(imported.report, expected);
        assert_eq!(imported.package.id(), name);
        assert_eq!(
            imported.package.identity_digest(),
            expected.normalized_digest
        );
    }

    #[test]
    fn extension_budget_is_checked_before_reading_extension_bodies() {
        use std::{
            cell::Cell,
            io::{self, Cursor},
        };
        struct HeaderOnly<'a> {
            header: Cursor<Vec<u8>>,
            body_reads: &'a Cell<usize>,
        }
        impl Read for HeaderOnly<'_> {
            fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
                if self.header.position() == self.header.get_ref().len() as u64 {
                    self.body_reads.set(self.body_reads.get() + 1);
                    return Err(io::Error::other("extension body must not be consumed"));
                }
                self.header.read(out)
            }
        }
        let mut counts = Vec::new();
        for kind in [
            tar::EntryType::GNULongName,
            tar::EntryType::GNULongLink,
            tar::EntryType::XHeader,
        ] {
            let mut header = tar::Header::new_gnu();
            header.set_path("././@LongLink").unwrap();
            header.set_entry_type(kind);
            header.set_mode(0o644);
            header.set_size(1024 * 1024);
            header.set_cksum();
            let reads = Cell::new(0);
            let input = HeaderOnly {
                header: Cursor::new(header.as_bytes().to_vec()),
                body_reads: &reads,
            };
            assert!(AcquiredSource::read_retained_archive(input, 1024, SOURCE_LIMITS).is_err());
            counts.push(reads.get());
        }
        assert_eq!(counts, [0, 0, 0]);
    }

    #[test]
    fn archive_rejects_self_consistent_missing_and_file_parents() {
        let root = tempfile::tempdir().unwrap();
        fs::create_dir(root.path().join("parent")).unwrap();
        fs::write(root.path().join("task.toml"), b"manifest").unwrap();
        fs::write(root.path().join("parent/child"), b"payload").unwrap();
        let mut refused = Vec::new();
        for is_file_parent in [false, true] {
            let mut tree = SourceTreeSnapshot::capture(root.path()).unwrap();
            if is_file_parent {
                let parent = tree
                    .entries
                    .iter_mut()
                    .find(|entry| entry.path.as_str() == "parent")
                    .unwrap();
                parent.kind = SourceEntryKind::File;
                parent.mode = 0o644;
            } else {
                tree.entries.retain(|entry| entry.path.as_str() != "parent");
            }
            tree.digest = digest_entries(SOURCE_TREE_DOMAIN, &tree.entries).unwrap();
            let source = AcquiredSource::tree("task.toml", tree).unwrap();
            let mut bytes = Vec::new();
            source.write_retained_archive(&mut bytes).unwrap();
            refused.push(
                AcquiredSource::read_retained_archive(
                    bytes.as_slice(),
                    METADATA_BOUND,
                    SOURCE_LIMITS,
                )
                .is_err(),
            );
        }
        assert_eq!(refused, [true, true]);
    }

    #[test]
    fn valid_unicode_punctuation_and_long_paths_roundtrip() {
        let root = tempfile::tempdir().unwrap();
        let directory = "long-dir-".repeat(15);
        let leaf = "unicode-\u{03bb} punctuation + spaces.txt";
        fs::create_dir(root.path().join(&directory)).unwrap();
        fs::write(root.path().join("task.toml"), b"manifest").unwrap();
        fs::write(
            root.path().join(&directory).join(leaf),
            b"retained long path",
        )
        .unwrap();
        let source = AcquiredSource::tree(
            "task.toml",
            SourceTreeSnapshot::capture(root.path()).unwrap(),
        )
        .unwrap();
        let mut bytes = Vec::new();
        source.write_retained_archive(&mut bytes).unwrap();
        let restored =
            AcquiredSource::read_retained_archive(bytes.as_slice(), METADATA_BOUND, SOURCE_LIMITS)
                .unwrap();
        assert_eq!(source.source_digest(), restored.source_digest());
        assert_eq!(
            restored.read(&format!("{directory}/{leaf}")).unwrap(),
            b"retained long path"
        );
    }

    #[test]
    fn captured_names_cannot_alias_or_contain_nuls() {
        for path in [
            "parent//child",
            "parent/./child",
            "parent/../child",
            "parent/child\0suffix",
        ] {
            assert!(captured_path(path).is_err(), "{path:?}");
        }
        for path in [
            "parent/child",
            "unicode-\u{03bb} + spaces/data file",
            "punctuation-!@#$%/artifact",
        ] {
            assert_eq!(captured_path(path).unwrap().as_str(), path);
        }
    }

    #[test]
    fn custody_errors_keep_io_kind_without_private_details() {
        for kind in [
            std::io::ErrorKind::PermissionDenied,
            std::io::ErrorKind::StorageFull,
        ] {
            let error = io_unavailable(std::io::Error::new(kind, "private custody canary"));
            let HarborImportError::Unavailable(reason) = error else {
                panic!("unavailable");
            };
            assert!(reason.contains(&format!("{kind:?}")));
            assert!(!reason.contains("private custody canary"));
        }
    }

    #[test]
    fn writer_unavailability_is_not_a_malformed_package() {
        struct Broken;
        impl Write for Broken {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "test output unavailable",
                ))
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let error = AcquiredSource::file(b"source".to_vec())
            .write_retained_archive(Broken)
            .unwrap_err();
        assert!(
            matches!(error, HarborImportError::Unavailable(_)),
            "{error}"
        );
    }

    #[test]
    fn full_archive_preserves_deleted_origin_context_and_spooled_payloads() {
        let root = tempfile::tempdir().unwrap();
        for name in ["environment", "tests", "solution", "empty"] {
            fs::create_dir(root.path().join(name)).unwrap();
        }
        fs::write(root.path().join("task.toml"), b"manifest").unwrap();
        fs::write(root.path().join("tests/test.sh"), b"grade").unwrap();
        fs::write(root.path().join("solution/solve.sh"), b"answer").unwrap();
        fs::set_permissions(
            root.path().join("solution/solve.sh"),
            fs::Permissions::from_mode(0o755),
        )
        .unwrap();
        let mut opaque = File::create(root.path().join("environment/input.bin")).unwrap();
        opaque.set_len(8 * 1024 * 1024 + 11).unwrap();
        opaque.write_all(b"begin").unwrap();
        opaque.seek(SeekFrom::End(-3)).unwrap();
        opaque.write_all(b"end").unwrap();
        drop(opaque);
        let source = AcquiredSource::tree(
            "task.toml",
            SourceTreeSnapshot::capture(root.path()).unwrap(),
        )
        .unwrap()
        .with_local_root_name(Some("original-name".into()));
        let digest = source.source_digest();
        fs::remove_dir_all(root.path()).unwrap();
        let mut encoded = tempfile::tempfile().unwrap();
        source.write_retained_archive(&mut encoded).unwrap();
        encoded.rewind().unwrap();
        let restored =
            AcquiredSource::read_retained_archive(encoded, METADATA_BOUND, SOURCE_LIMITS).unwrap();
        assert_eq!(restored.source_digest(), digest);
        assert_eq!(restored.local_root_name(), Some("original-name"));
        assert_eq!(restored.read("tests/test.sh").unwrap(), b"grade");
        assert_eq!(restored.read("solution/solve.sh").unwrap(), b"answer");
        let SourceArtifact::Tree(tree) = &restored.artifact else {
            panic!("tree");
        };
        let opaque = tree
            .entries
            .iter()
            .find(|entry| entry.path.as_str() == "environment/input.bin")
            .unwrap();
        assert!(opaque.payload.bytes.get().is_none());
        let output = tempfile::tempdir().unwrap();
        restored.materialize_into(output.path()).unwrap();
        assert_eq!(
            fs::metadata(output.path().join("environment/input.bin"))
                .unwrap()
                .len(),
            8 * 1024 * 1024 + 11
        );
        assert!(output.path().join("empty").is_dir());
        assert_eq!(
            fs::metadata(output.path().join("solution/solve.sh"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o755
        );
        assert!(opaque.payload.bytes.get().is_none());
    }

    #[test]
    fn detached_archive_is_deterministic_and_preserves_original_bytes() {
        let source = AcquiredSource::file(b"original detached source".to_vec());
        let mut first = Vec::new();
        let mut second = Vec::new();
        source.write_retained_archive(&mut first).unwrap();
        source.write_retained_archive(&mut second).unwrap();
        assert_eq!(first, second);
        assert!(AcquiredSource::read_retained_archive(first.as_slice(), 1, SOURCE_LIMITS).is_err());
        let restored =
            AcquiredSource::read_retained_archive(first.as_slice(), METADATA_BOUND, SOURCE_LIMITS)
                .unwrap();
        assert_eq!(restored, source);
        let exact = HarborDatasetSourceLimits {
            bytes: source.primary_bytes().len() as u64,
            entries: 1,
        };
        assert!(
            AcquiredSource::read_retained_archive(first.as_slice(), METADATA_BOUND, exact).is_ok()
        );
        for limits in [
            HarborDatasetSourceLimits {
                bytes: exact.bytes - 1,
                entries: 1,
            },
            HarborDatasetSourceLimits {
                bytes: exact.bytes,
                entries: 0,
            },
        ] {
            assert!(
                AcquiredSource::read_retained_archive(first.as_slice(), METADATA_BOUND, limits)
                    .is_err()
            );
        }
        let mut bad_tail = first.clone();
        bad_tail.push(1);
        assert!(
            AcquiredSource::read_retained_archive(
                bad_tail.as_slice(),
                METADATA_BOUND,
                SOURCE_LIMITS
            )
            .is_err()
        );
        assert!(
            AcquiredSource::read_retained_archive(&first[..512], METADATA_BOUND, SOURCE_LIMITS)
                .is_err()
        );
    }

    fn hostile(metadata: &[u8], names: &[(&str, tar::EntryType)]) -> Vec<u8> {
        let mut archive = tar::Builder::new(Vec::new());
        append(
            &mut archive,
            MANIFEST,
            tar::EntryType::Regular,
            0o644,
            metadata.len() as u64,
            metadata,
        )
        .unwrap();
        for (name, kind) in names {
            let mut header = tar::Header::new_gnu();
            header.set_mode(0o644);
            header.set_size(1);
            header.set_entry_type(*kind);
            header.as_mut_bytes()[..name.len()].copy_from_slice(name.as_bytes());
            header.set_cksum();
            archive.append(&header, b"x".as_slice()).unwrap();
        }
        archive.into_inner().unwrap()
    }

    #[test]
    fn archive_rejects_ambiguous_metadata_unsafe_paths_links_and_duplicate_members() {
        let source = AcquiredSource::file(b"x".to_vec());
        let metadata = serde_json::to_vec(&Metadata {
            schema: SCHEMA.into(),
            primary_path: "task.json".into(),
            is_tree: false,
            local_root_name: None,
            source_digest: source.source_digest(),
        })
        .unwrap();
        let duplicate = format!(
            r#"{{"schema":"foreign",{}"#,
            std::str::from_utf8(&metadata)
                .unwrap()
                .trim_start_matches('{')
        );
        for bytes in [
            hostile(
                duplicate.as_bytes(),
                &[("source/task.json", tar::EntryType::Regular)],
            ),
            hostile(&metadata, &[("source/../escape", tar::EntryType::Regular)]),
            hostile(&metadata, &[("source/task.json", tar::EntryType::Symlink)]),
            hostile(
                &metadata,
                &[
                    ("source/task.json", tar::EntryType::Regular),
                    ("source/task.json", tar::EntryType::Regular),
                ],
            ),
            hostile(&metadata, &[("foreign/task.json", tar::EntryType::Regular)]),
        ] {
            assert!(
                AcquiredSource::read_retained_archive(
                    bytes.as_slice(),
                    METADATA_BOUND,
                    SOURCE_LIMITS
                )
                .is_err()
            );
        }
        let mut wrong = serde_json::from_slice::<Metadata>(&metadata).unwrap();
        wrong.source_digest = ArtifactDigest::from_bytes(b"foreign");
        let bytes = hostile(
            &serde_json::to_vec(&wrong).unwrap(),
            &[("source/task.json", tar::EntryType::Regular)],
        );
        assert!(
            AcquiredSource::read_retained_archive(bytes.as_slice(), METADATA_BOUND, SOURCE_LIMITS)
                .is_err()
        );
    }
}
