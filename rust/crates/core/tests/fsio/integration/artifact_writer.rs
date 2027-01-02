// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Artifact descriptor identity and flush errors retain their actual provenance.

#[cfg(unix)]
#[test]
fn native_directory_leaf_keeps_original_parent_custody_and_refuses_unsafe_entries() {
    use aiperf_core::fsio::artifact_file::open_directory_at;
    use aiperf_core::fsio::artifact_file::open_directory_no_follow;
    use std::{
        ffi::OsStr,
        os::unix::{
            ffi::OsStrExt,
            fs::{MetadataExt, symlink},
        },
    };

    let root = tempfile::tempdir().unwrap();
    let parent = root.path().join("parent");
    std::fs::create_dir(&parent).unwrap();
    let name = OsStr::from_bytes(b"native-\xff-directory");
    std::fs::create_dir(parent.join(name)).unwrap();
    let held = open_directory_no_follow(&parent).unwrap();
    let original = open_directory_at(&held, name).unwrap().metadata().unwrap();
    std::fs::rename(&parent, root.path().join("original-parent")).unwrap();
    std::fs::create_dir(&parent).unwrap();
    std::fs::create_dir(parent.join(name)).unwrap();
    let observed = open_directory_at(&held, name).unwrap().metadata().unwrap();
    assert_eq!(
        (observed.dev(), observed.ino()),
        (original.dev(), original.ino())
    );
    assert_ne!(
        std::fs::metadata(parent.join(name)).unwrap().ino(),
        original.ino()
    );
    for invalid in [b"".as_slice(), b".", b"..", b"nested/leaf", b"nul\0leaf"] {
        assert!(open_directory_at(&held, OsStr::from_bytes(invalid)).is_err());
    }
    let original_parent = root.path().join("original-parent");
    symlink(original_parent.join(name), original_parent.join("linked")).unwrap();
    assert!(open_directory_at(&held, "linked").is_err());
    std::fs::write(original_parent.join("regular"), b"not a directory").unwrap();
    assert!(open_directory_at(&held, "regular").is_err());
}

/// `O_DIRECTORY | O_NOFOLLOW` reports a symlinked leaf as `ELOOP` or
/// `ENOTDIR`; the latter is also what a regular file produces. The refusal must
/// name the no-follow policy rather than leaving "Not a directory" to be read
/// as a path bug, and must not claim a symlink for a leaf that is merely a
/// regular file.
#[cfg(unix)]
#[test]
fn symlinked_directory_leaf_refusal_names_the_no_follow_policy() {
    use aiperf_core::fsio::artifact_file::open_directory_no_follow;
    use std::os::unix::fs::symlink;

    let root = tempfile::tempdir().unwrap();
    std::fs::create_dir(root.path().join("real")).unwrap();
    symlink(root.path().join("real"), root.path().join("linkdir")).unwrap();

    let error = open_directory_no_follow(&root.path().join("linkdir")).unwrap_err();
    let text = format!("{error:#}");
    assert!(
        text.contains("no-follow") && text.contains("symlink"),
        "a symlinked directory leaf must be reported as a no-follow refusal, got: {text}"
    );

    std::fs::write(root.path().join("regular-leaf"), b"not a directory").unwrap();
    let error = open_directory_no_follow(&root.path().join("regular-leaf")).unwrap_err();
    let text = format!("{error:#}");
    assert!(
        !text.contains("symlink"),
        "a regular file is not a symlink and must not be reported as one: {text}"
    );
}

#[cfg(unix)]
#[test]
fn optional_resource_classification_does_not_downgrade_boundaries_or_text() {
    use aiperf_core::fsio::artifact_file::is_resource_unavailable;
    for code in [
        libc::ENOSPC,
        libc::EDQUOT,
        libc::EIO,
        libc::EMFILE,
        libc::ENFILE,
    ] {
        assert!(is_resource_unavailable(&std::io::Error::from_raw_os_error(
            code
        )));
    }
    for code in [
        libc::ELOOP,
        libc::EEXIST,
        libc::EACCES,
        libc::ENOENT,
        libc::EINVAL,
        libc::EBADF,
    ] {
        assert!(!is_resource_unavailable(
            &std::io::Error::from_raw_os_error(code)
        ));
    }
    assert!(!is_resource_unavailable(&std::io::Error::other(
        "ENOSPC: storage full"
    )));
}

#[cfg(target_os = "linux")]
#[test]
fn buffered_flush_preserves_storage_full_source() {
    use std::io::Write as _;

    let file = std::fs::OpenOptions::new()
        .write(true)
        .open("/dev/full")
        .expect("Linux storage-full device");
    let mut writer = std::io::BufWriter::with_capacity(4096, file);
    writer.write_all(b"buffered capture\n").unwrap();
    assert_eq!(writer.buffer(), b"buffered capture\n");
    let error =
        aiperf_core::fsio::artifact_file::finish_writer(writer, std::path::Path::new("capture"))
            .expect_err("flush must report storage full");
    assert!(error.chain().any(|cause| {
        cause
            .downcast_ref::<std::io::Error>()
            .is_some_and(|error| error.raw_os_error() == Some(libc::ENOSPC))
    }));
}
