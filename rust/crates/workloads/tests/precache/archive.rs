// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    fs::File,
    io::{Cursor, Write as _},
    path::Path,
};

use aiperf_workloads::precache::{
    ArchiveMember, ArchiveReadLimits, CACHE_FORMAT_VERSION, MANIFEST_MEMBER, PrecacheArchive,
    PrecacheError,
};
use serde_json::{Value, json};
use tar::{EntryType, Header};

fn member(path: &str, bytes: &[u8]) -> ArchiveMember {
    ArchiveMember::new(path, bytes.to_vec())
}

fn digest(bytes: &[u8]) -> String {
    format!("blake3:{}", blake3::hash(bytes).to_hex())
}

fn manifest(files: &[(&str, &[u8])]) -> Vec<u8> {
    let files = files
        .iter()
        .map(|(path, bytes)| {
            json!({
                "path": path,
                "byte_size": bytes.len(),
                "blake3": digest(bytes),
            })
        })
        .collect::<Vec<_>>();
    serde_json::to_vec(&json!({
        "cache_format_version": CACHE_FORMAT_VERSION,
        "config_provenance": {"dataset": "fixture"},
        "files": files,
    }))
    .expect("manifest JSON")
}

fn write_raw_archive(path: &Path, entries: &[(&str, EntryType, &[u8])]) {
    let output = File::create(path).expect("archive output");
    let encoder = zstd::Encoder::new(output, 1).expect("zstd encoder");
    let mut builder = tar::Builder::new(encoder);

    for (path, kind, bytes) in entries {
        let mut header = Header::new_gnu();
        header.set_size(bytes.len() as u64);
        header.set_entry_type(*kind);
        header.set_mode(0o600);
        header.set_mtime(0);
        header.set_cksum();
        builder
            .append_data(&mut header, path, Cursor::new(*bytes))
            .expect("tar member");
    }
    builder.finish().expect("tar finish");
    builder
        .into_inner()
        .expect("tar output")
        .finish()
        .expect("zstd finish");
}

fn tar_member_paths(path: &Path) -> Vec<String> {
    let input = File::open(path).expect("archive input");
    let decoder = zstd::Decoder::new(input).expect("zstd decoder");
    let mut archive = tar::Archive::new(decoder);
    archive
        .entries()
        .expect("tar entries")
        .map(|entry| {
            entry
                .expect("tar entry")
                .path()
                .expect("tar path")
                .to_string_lossy()
                .into_owned()
        })
        .collect()
}

fn write_traversal_archive(path: &Path, traversal_path: &str, manifest: &[u8]) {
    let mut tar_bytes = Vec::new();
    append_raw_tar_file(&mut tar_bytes, traversal_path, manifest);
    tar_bytes.extend_from_slice(&[0; 1024]);

    let output = File::create(path).expect("archive output");
    let mut encoder = zstd::Encoder::new(output, 1).expect("zstd encoder");
    encoder.write_all(&tar_bytes).expect("zstd input");
    encoder.finish().expect("zstd finish");
}

fn append_raw_tar_file(output: &mut Vec<u8>, path: &str, bytes: &[u8]) {
    append_raw_tar_header(output, path, bytes.len() as u64);
    output.extend_from_slice(bytes);
    output.resize((output.len() + 511) & !511, 0);
}

fn append_raw_tar_header(output: &mut Vec<u8>, path: &str, declared_size: u64) {
    assert!(path.len() <= 100, "test path fits legacy tar header");
    let mut header = [0_u8; 512];
    header[..path.len()].copy_from_slice(path.as_bytes());
    write_octal(&mut header[100..108], 0o600);
    write_octal(&mut header[108..116], 0);
    write_octal(&mut header[116..124], 0);
    write_octal(&mut header[124..136], declared_size);
    write_octal(&mut header[136..148], 0);
    header[148..156].fill(b' ');
    header[156] = b'0';
    let checksum = header.iter().map(|byte| u32::from(*byte)).sum::<u32>();
    let checksum = format!("{checksum:06o}\0 ");
    header[148..156].copy_from_slice(checksum.as_bytes());

    output.extend_from_slice(&header);
}

fn write_octal(field: &mut [u8], value: u64) {
    let digits = field.len() - 1;
    let encoded = format!("{value:0digits$o}");
    field[..digits].copy_from_slice(encoded.as_bytes());
    field[digits] = 0;
}

#[cfg(target_os = "linux")]
#[test]
fn truncated_huge_member_fails_under_small_address_space() {
    const DECLARED_SIZE: u64 = 1 << 30;
    if let Some(path) = std::env::var_os("AIPERF_PRECACHE_TRUNCATED_ARCHIVE") {
        let error = PrecacheArchive::read(Path::new(&path))
            .expect_err("truncated huge member must fail without allocating its declared size");
        assert!(matches!(error, PrecacheError::InvalidArchive(_)));
        return;
    }

    let directory = tempfile::tempdir().expect("temporary directory");
    let path = directory.path().join("truncated.tar.zst");
    let manifest = serde_json::to_vec(&json!({
        "cache_format_version": CACHE_FORMAT_VERSION,
        "config_provenance": null,
        "files": [{
            "path": "request.bin",
            "byte_size": DECLARED_SIZE,
            "blake3": digest(b""),
        }],
    }))
    .expect("manifest JSON");
    let mut tar_bytes = Vec::new();
    append_raw_tar_file(&mut tar_bytes, MANIFEST_MEMBER, &manifest);
    append_raw_tar_header(&mut tar_bytes, "members/request.bin", DECLARED_SIZE);
    std::fs::write(
        &path,
        zstd::encode_all(&tar_bytes[..], 1).expect("compressed tar"),
    )
    .expect("archive file");

    let output = std::process::Command::new("sh")
        .arg("-c")
        .arg("ulimit -v 262144; exec \"$@\"")
        .arg("sh")
        .arg(std::env::current_exe().expect("test executable"))
        .arg("--exact")
        .arg(format!(
            "{}::truncated_huge_member_fails_under_small_address_space",
            module_path!().split_once("::").expect("qualified module").1
        ))
        .env("AIPERF_PRECACHE_TRUNCATED_ARCHIVE", &path)
        .output()
        .expect("constrained child process");
    assert!(
        output.status.success(),
        "constrained reader failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[cfg(unix)]
#[test]
fn refuses_symlink_archive_path() {
    use std::os::unix::fs::symlink;

    let directory = tempfile::tempdir().expect("temporary directory");
    let archive = directory.path().join("actual.tar.zst");
    PrecacheArchive::write(&archive, Value::Null, [member("request.bin", b"secret")])
        .expect("write archive");
    let link = directory.path().join("linked.tar.zst");
    symlink(&archive, &link).expect("create symlink");
    assert!(PrecacheArchive::read(&link).is_err());
}

#[cfg(target_os = "linux")]
#[test]
fn refuses_symlink_in_archive_parent_path() {
    use std::os::unix::fs::symlink;

    let directory = tempfile::tempdir().expect("temporary directory");
    let actual_parent = directory.path().join("actual");
    std::fs::create_dir(&actual_parent).expect("archive directory");
    let archive = actual_parent.join("prepared.tar.zst");
    PrecacheArchive::write(&archive, Value::Null, [member("request.bin", b"private")])
        .expect("write archive");
    let link = directory.path().join("linked");
    symlink(&actual_parent, &link).expect("parent symlink");
    assert!(PrecacheArchive::read(link.join("prepared.tar.zst")).is_err());
    assert!(PrecacheArchive::read(&archive).is_ok());
}

#[cfg(target_os = "linux")]
#[test]
fn opens_archive_under_execute_only_parent() {
    use std::os::unix::fs::PermissionsExt;

    let directory = tempfile::tempdir().expect("temporary directory");
    let parent = directory.path().join("search_only");
    std::fs::create_dir(&parent).expect("archive directory");
    let archive = parent.join("prepared.tar.zst");
    PrecacheArchive::write(&archive, Value::Null, [member("request.bin", b"private")])
        .expect("write archive");
    // Search-only parent: the descriptor-relative walk must not require
    // directory read permission. Restore permissions afterward so the
    // temporary directory can clean up. (Vacuous when tests run as root.)
    std::fs::set_permissions(&parent, std::fs::Permissions::from_mode(0o111))
        .expect("restrict parent to search-only");
    let result = PrecacheArchive::read(&archive);
    std::fs::set_permissions(&parent, std::fs::Permissions::from_mode(0o755))
        .expect("restore parent permissions");
    assert!(
        result.is_ok(),
        "archive under a search-only parent must open: {result:?}"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn refuses_fifo_archive_path_without_blocking() {
    use std::sync::mpsc;
    use std::time::Duration;

    let directory = tempfile::tempdir().expect("temporary directory");
    let path = directory.path().join("archive.fifo");
    assert!(
        std::process::Command::new("mkfifo")
            .arg(&path)
            .status()
            .expect("mkfifo")
            .success()
    );
    let (sender, receiver) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = sender.send(PrecacheArchive::read(&path).is_err());
    });
    assert_eq!(receiver.recv_timeout(Duration::from_secs(2)), Ok(true));
}

#[test]
fn writes_a_lexically_ordered_verified_archive_and_replaces_atomically() {
    let directory = tempfile::tempdir().expect("temporary directory");
    let path = directory.path().join("prepared.tar.zst");
    std::fs::write(&path, b"previous archive").expect("preexisting archive");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644))
            .expect("public preexisting archive");
    }

    let manifest = PrecacheArchive::write(
        &path,
        json!({
            "config_digest": "blake3:source-config",
            "dataset": {"kind": "synthetic", "seed": 7},
        }),
        [
            member("requests/request-2.bin", b"second"),
            member("requests/request-10.bin", b"first"),
        ],
    )
    .expect("write archive");

    assert_eq!(manifest.cache_format_version, CACHE_FORMAT_VERSION);
    assert_eq!(
        manifest
            .files
            .iter()
            .map(|file| &file.path)
            .collect::<Vec<_>>(),
        vec!["requests/request-10.bin", "requests/request-2.bin"]
    );
    assert_eq!(manifest.files[0].byte_size, 5);
    assert_eq!(manifest.files[0].blake3, digest(b"first"));
    assert_eq!(
        tar_member_paths(&path),
        vec![
            MANIFEST_MEMBER.to_owned(),
            "members/requests/request-10.bin".to_owned(),
            "members/requests/request-2.bin".to_owned(),
        ]
    );

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            std::fs::metadata(&path)
                .expect("published archive metadata")
                .permissions()
                .mode()
                & 0o777,
            0o600,
            "replacing an existing archive must not inherit its public mode"
        );
    }

    let restored = PrecacheArchive::read(&path).expect("validated archive");
    assert_eq!(restored.manifest(), &manifest);
    assert_eq!(
        restored.config_provenance(),
        &json!({
            "config_digest": "blake3:source-config",
            "dataset": {"kind": "synthetic", "seed": 7},
        })
    );
    assert_eq!(
        restored.file("requests/request-10.bin"),
        Some(&b"first"[..])
    );
    assert_eq!(
        restored.file("requests/request-2.bin"),
        Some(&b"second"[..])
    );
}

#[cfg(unix)]
#[test]
fn publishes_new_archive_with_private_mode() {
    use std::os::unix::fs::PermissionsExt;

    let directory = tempfile::tempdir().expect("temporary directory");
    let path = directory.path().join("private.tar.zst");
    PrecacheArchive::write(&path, Value::Null, [member("grader-truth.bin", b"private")])
        .expect("write archive");
    assert_eq!(
        std::fs::metadata(&path)
            .expect("archive metadata")
            .permissions()
            .mode()
            & 0o777,
        0o600
    );
}

#[test]
fn rejects_truncated_huge_member_without_allocating_declared_size() {
    const DECLARED_SIZE: u64 = 1 << 30;
    let directory = tempfile::tempdir().expect("temporary directory");
    let path = directory.path().join("truncated-huge.tar.zst");
    let manifest = serde_json::to_vec(&json!({
        "cache_format_version": CACHE_FORMAT_VERSION,
        "config_provenance": null,
        "files": [{
            "path": "truth.bin",
            "byte_size": DECLARED_SIZE,
            "blake3": digest(b""),
        }],
    }))
    .expect("huge manifest");
    let mut tar_bytes = Vec::new();
    append_raw_tar_file(&mut tar_bytes, MANIFEST_MEMBER, &manifest);
    append_raw_tar_header(&mut tar_bytes, "members/truth.bin", DECLARED_SIZE);
    std::fs::write(
        &path,
        zstd::encode_all(&tar_bytes[..], 1).expect("compress tar"),
    )
    .expect("write truncated archive");

    let error = PrecacheArchive::read(&path).expect_err("truncated member must fail");
    assert!(matches!(error, PrecacheError::InvalidArchive(_)));
    assert!(error.to_string().contains("truncated"));
}

#[test]
fn rejects_trailing_tar_and_zstd_container_bytes() {
    let directory = tempfile::tempdir().expect("temporary directory");
    let path = directory.path().join("prepared.tar.zst");
    PrecacheArchive::write(&path, Value::Null, [member("request.bin", b"payload")])
        .expect("write archive");
    let compressed = std::fs::read(&path).expect("archive bytes");

    let mut raw_suffix = compressed.clone();
    raw_suffix.extend_from_slice(b"untrusted suffix");
    std::fs::write(&path, raw_suffix).expect("appended compressed bytes");
    assert!(matches!(
        PrecacheArchive::read(&path),
        Err(PrecacheError::InvalidArchive(_))
    ));

    let second_frame = zstd::encode_all(&b"second frame"[..], 1).expect("second zstd frame");
    let mut concatenated = compressed.clone();
    concatenated.extend_from_slice(&second_frame);
    std::fs::write(&path, concatenated).expect("appended frame");
    assert!(matches!(
        PrecacheArchive::read(&path),
        Err(PrecacheError::InvalidArchive(_))
    ));

    let mut tar_bytes = zstd::decode_all(&compressed[..]).expect("decompress original tar");
    tar_bytes.extend_from_slice(b"trailing tar data");
    std::fs::write(
        &path,
        zstd::encode_all(&tar_bytes[..], 1).expect("recompress tar"),
    )
    .expect("appended tar bytes");
    assert!(matches!(
        PrecacheArchive::read(&path),
        Err(PrecacheError::InvalidArchive(_))
    ));

    let mut tar_bytes = zstd::decode_all(&compressed[..]).expect("decompress original tar");
    *tar_bytes.last_mut().expect("nonempty tar terminator") = 1;
    std::fs::write(
        &path,
        zstd::encode_all(&tar_bytes[..], 1).expect("recompress tar"),
    )
    .expect("tampered tar terminator");
    assert!(matches!(
        PrecacheArchive::read(&path),
        Err(PrecacheError::InvalidArchive(_))
    ));
}

#[test]
fn rejects_unsafe_and_duplicate_logical_paths_before_writing() {
    let directory = tempfile::tempdir().expect("temporary directory");
    let path = directory.path().join("prepared.tar.zst");

    let traversal = PrecacheArchive::write(
        &path,
        Value::Null,
        [member("../escape.bin", b"not allowed")],
    )
    .expect_err("traversal path must fail");
    assert!(matches!(traversal, PrecacheError::InvalidInput(_)));
    assert!(!path.exists());

    let duplicate = PrecacheArchive::write(
        &path,
        Value::Null,
        [member("request.bin", b"one"), member("request.bin", b"two")],
    )
    .expect_err("duplicate path must fail");
    assert!(matches!(duplicate, PrecacheError::InvalidInput(_)));
    assert!(!path.exists());
}

#[test]
fn rejects_a_payload_that_does_not_match_its_manifest_blake3() {
    let directory = tempfile::tempdir().expect("temporary directory");
    let path = directory.path().join("digest-mismatch.tar.zst");
    let manifest = manifest(&[("request.bin", b"expected")]);
    write_raw_archive(
        &path,
        &[
            (MANIFEST_MEMBER, EntryType::file(), &manifest),
            ("members/request.bin", EntryType::file(), b"altered!"),
        ],
    );

    let error = PrecacheArchive::read(&path).expect_err("digest mismatch must fail");
    assert!(matches!(error, PrecacheError::InvalidArchive(_)));
    assert!(error.to_string().contains("digest"));
}

#[test]
fn rejects_missing_unmanifested_and_duplicate_members() {
    let directory = tempfile::tempdir().expect("temporary directory");

    let missing = directory.path().join("missing.tar.zst");
    let missing_manifest = manifest(&[("request.bin", b"expected")]);
    write_raw_archive(
        &missing,
        &[(MANIFEST_MEMBER, EntryType::file(), &missing_manifest)],
    );
    assert!(matches!(
        PrecacheArchive::read(&missing),
        Err(PrecacheError::InvalidArchive(_))
    ));

    let unmanifested = directory.path().join("unmanifested.tar.zst");
    let empty_manifest = manifest(&[]);
    write_raw_archive(
        &unmanifested,
        &[
            (MANIFEST_MEMBER, EntryType::file(), &empty_manifest),
            ("members/extra.bin", EntryType::file(), b"unexpected"),
        ],
    );
    assert!(matches!(
        PrecacheArchive::read(&unmanifested),
        Err(PrecacheError::InvalidArchive(_))
    ));

    let duplicate = directory.path().join("duplicate.tar.zst");
    let duplicate_manifest = manifest(&[("request.bin", b"expected")]);
    write_raw_archive(
        &duplicate,
        &[
            (MANIFEST_MEMBER, EntryType::file(), &duplicate_manifest),
            ("members/request.bin", EntryType::file(), b"expected"),
            ("members/request.bin", EntryType::file(), b"expected"),
        ],
    );
    assert!(matches!(
        PrecacheArchive::read(&duplicate),
        Err(PrecacheError::InvalidArchive(_))
    ));
}

#[test]
fn rejects_traversal_and_non_file_tar_entries() {
    let directory = tempfile::tempdir().expect("temporary directory");
    let manifest = manifest(&[]);

    let traversal = directory.path().join("traversal.tar.zst");
    write_traversal_archive(&traversal, "../manifest.json", &manifest);
    assert!(matches!(
        PrecacheArchive::read(&traversal),
        Err(PrecacheError::InvalidArchive(_))
    ));

    let symlink = directory.path().join("symlink.tar.zst");
    write_raw_archive(
        &symlink,
        &[
            (MANIFEST_MEMBER, EntryType::file(), &manifest),
            ("members/link", EntryType::symlink(), b""),
        ],
    );
    assert!(matches!(
        PrecacheArchive::read(&symlink),
        Err(PrecacheError::InvalidArchive(_))
    ));
}

/// `fs::rename` replaces the destination directory entry regardless of type, so
/// an unchecked publication would silently destroy a FIFO, socket, or device
/// node. Only a regular file (or a link, which is replaced as a link rather
/// than followed) may be replaced.
#[cfg(unix)]
#[test]
fn refuses_to_replace_a_non_regular_destination() {
    use std::os::unix::{ffi::OsStrExt, fs::FileTypeExt};

    let directory = tempfile::tempdir().expect("temporary directory");
    let path = directory.path().join("prepared.tar.zst");
    let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).expect("NUL-free path");
    // SAFETY: c_path is NUL-terminated and outlives the call; mkfifo reads no
    // other variadic argument for a two-argument call.
    assert_eq!(
        unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) },
        0,
        "create FIFO destination"
    );

    let error = PrecacheArchive::write(&path, Value::Null, [member("request.bin", b"payload")])
        .expect_err("a FIFO destination must be refused");
    assert!(matches!(error, PrecacheError::InvalidInput(_)), "{error}");
    assert!(error.to_string().contains("not a regular file"), "{error}");
    assert!(
        std::fs::symlink_metadata(&path)
            .expect("destination still present")
            .file_type()
            .is_fifo(),
        "the refused FIFO must be left intact"
    );
    assert_eq!(
        std::fs::read_dir(directory.path())
            .expect("destination directory")
            .count(),
        1,
        "a refused destination must not leave a temporary file behind"
    );
}

/// A destination name close to `NAME_MAX` is legal, but appending
/// `.tmp.<pid>.<counter>` to it would exceed the per-component limit. The
/// temporary name must not impose an undocumented limit on the destination.
///
/// A successful write is itself the proof that the temporary name is bounded:
/// the temporary file is created in this same directory, so an unbounded
/// embedded name would fail with `ENAMETOOLONG` before publication.
#[cfg(unix)]
#[test]
fn accepts_a_destination_name_near_the_component_limit() {
    let directory = tempfile::tempdir().expect("temporary directory");
    let path = directory.path().join("a".repeat(250));
    PrecacheArchive::write(&path, Value::Null, [member("request.bin", b"payload")])
        .expect("a legal destination name must not be rejected by the temporary name");
    assert!(
        path.is_file(),
        "the archive must be published at the long name"
    );
    assert!(
        PrecacheArchive::read(&path).is_ok(),
        "the archive published under a long destination name must be readable"
    );
}

/// A destination name that happens to look like a temporary archive is a legal
/// destination, not an abandoned temporary file. Nothing may delete it: a
/// filename is not proof of ownership, so a writer must never select a sibling
/// by name and unlink it.
#[test]
fn a_destination_shaped_like_a_temporary_archive_is_never_removed() {
    let directory = tempfile::tempdir().expect("temporary directory");
    let path = directory.path().join(".prepared.tar.zst.tmp.999999999.0");

    PrecacheArchive::write(&path, Value::Null, [member("request.bin", b"payload")])
        .expect("write archive to a legal destination");
    assert!(path.is_file(), "the published archive must survive");

    // A second write to the same directory must not treat the published
    // archive as an abandoned sibling of `prepared.tar.zst`.
    let sibling = directory.path().join("prepared.tar.zst");
    PrecacheArchive::write(&sibling, Value::Null, [member("request.bin", b"payload")])
        .expect("write archive");
    assert!(
        path.is_file(),
        "an archive published at a temporary-looking name must never be swept"
    );
    assert!(PrecacheArchive::read(&path).is_ok());
}

#[test]
fn writer_refuses_input_its_default_reader_would_reject() {
    let directory = tempfile::tempdir().expect("temporary directory");
    let path = directory.path().join("ceiling.tar.zst");
    let limits = ArchiveReadLimits {
        max_members: 8,
        max_manifest_bytes: 1 << 20,
        max_member_bytes: 1 << 20,
        max_total_payload_bytes: 4,
    };

    let error = PrecacheArchive::write_with_limits(
        &path,
        Value::Null,
        [member("request.bin", b"five!")],
        limits,
    )
    .expect_err("payload above the configured total must be refused");
    assert!(matches!(error, PrecacheError::InvalidInput(_)));
    assert!(error.to_string().contains("payload total"), "{error}");
    assert!(!path.exists());
    assert_eq!(
        std::fs::read_dir(directory.path())
            .expect("destination directory")
            .count(),
        0,
        "a refused write must leave no destination and no temporary file"
    );

    let per_member = ArchiveReadLimits {
        max_member_bytes: 2,
        ..limits
    };
    let error = PrecacheArchive::write_with_limits(
        &path,
        Value::Null,
        [member("request.bin", b"five!")],
        per_member,
    )
    .expect_err("member above the configured per-member limit must be refused");
    assert!(error.to_string().contains("member size"), "{error}");

    let member_count = ArchiveReadLimits {
        max_members: 0,
        ..limits
    };
    let error = PrecacheArchive::write_with_limits(
        &path,
        Value::Null,
        [member("request.bin", b"a")],
        member_count,
    )
    .expect_err("member count above the configured limit must be refused");
    assert!(error.to_string().contains("members"), "{error}");
    assert!(!path.exists());
}

#[test]
fn writer_accepts_input_its_own_default_reader_accepts() {
    let directory = tempfile::tempdir().expect("temporary directory");
    let path = directory.path().join("accepted.tar.zst");
    let manifest = PrecacheArchive::write_with_limits(
        &path,
        Value::Null,
        [member("request.bin", b"payload")],
        ArchiveReadLimits::default(),
    )
    .expect("default limits accept an ordinary archive");
    let restored = PrecacheArchive::read(&path).expect("default reader accepts it");
    assert_eq!(restored.manifest(), &manifest);
}

/// The writer must publish only archives its own reader accepts, for every
/// member-path shape the writer itself admits.
///
/// The tar container encodes a path longer than the 100-byte header name field
/// as a GNU long-name extension entry, which is not a regular file. The reader
/// rejects non-regular entries, so this pins that the archive iterator consumes
/// those extensions instead of yielding them. Every existing path test uses a
/// short name, so this dimension was unexercised.
#[test]
fn writer_and_reader_agree_on_every_admitted_member_path_shape() {
    let directory = tempfile::tempdir().expect("temporary directory");
    let long_component = format!("dir/{}", "b".repeat(200));
    let very_long = (0..8)
        .map(|index| format!("segment{index}-{}", "c".repeat(40)))
        .collect::<Vec<_>>()
        .join("/");
    let shapes: Vec<Vec<ArchiveMember>> = vec![
        // `members/` is 8 bytes, so these straddle the 100-byte name field.
        vec![member(&"a".repeat(92), b"exactly-100")],
        vec![member(&"a".repeat(93), b"one-past-100")],
        vec![member(&long_component, b"long component")],
        vec![member(&very_long, b"far beyond the name field")],
        // A logical path that collides with the container's own member prefix.
        vec![member("members", b"prefix collision")],
        vec![member(MANIFEST_MEMBER, b"manifest-named payload")],
        vec![
            member("données/échantillon.bin", b"unicode"),
            member("with space/and-dash.bin", b"spaces"),
        ],
        vec![member("runtime/empty.bin", b"")],
        vec![],
    ];
    for (index, members) in shapes.iter().enumerate() {
        let path = directory.path().join(format!("shape-{index}.tar.zst"));
        let written = PrecacheArchive::write(&path, Value::Null, members.clone())
            .unwrap_or_else(|error| panic!("shape {index}: writer refused its own input: {error}"));
        let restored = PrecacheArchive::read(&path)
            .unwrap_or_else(|error| panic!("shape {index}: reader refused the writer: {error}"));
        assert_eq!(&written, restored.manifest(), "shape {index}: manifest");
        assert_eq!(
            restored.files().len(),
            members.len(),
            "shape {index}: count"
        );
        for expected in members {
            assert_eq!(
                restored.file(expected.path()),
                Some(expected.bytes()),
                "shape {index}: member {:?}",
                expected.path()
            );
        }
    }
}
