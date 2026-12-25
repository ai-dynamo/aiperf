// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
fn compose_resource_discovery_requires_project_and_run_labels() {
    let project = ComposeProjectId::new("aiperf-fixture").unwrap();
    let filters = compose_ownership_filters(&project);

    assert_eq!(
        filters[0],
        "label=com.docker.compose.project=aiperf-fixture"
    );
    assert!(filters.contains(&"label=aiperf.project=aiperf-fixture".to_owned()));
    assert!(filters.iter().any(|filter| {
        filter.starts_with("label=aiperf.run=") && filter != "label=aiperf.run=aiperf-fixture"
    }));
}

#[cfg(unix)]
#[test]
fn verifier_tests_archive_normalizes_modes_ownership_and_order() {
    use std::os::unix::fs::PermissionsExt;

    let temporary = tempfile::tempdir().unwrap();
    let source = temporary.path().join("tests");
    fs::create_dir_all(source.join("nested")).unwrap();
    fs::write(source.join("config.json"), b"{}").unwrap();
    fs::write(source.join("test.sh"), b"#!/bin/sh\n").unwrap();
    fs::write(source.join("nested").join("helper.sh"), b"#!/bin/sh\n").unwrap();
    // A private staging tree as produced by source materialization.
    fs::set_permissions(&source, fs::Permissions::from_mode(0o700)).unwrap();
    fs::set_permissions(
        source.join("config.json"),
        fs::Permissions::from_mode(0o600),
    )
    .unwrap();
    fs::set_permissions(source.join("test.sh"), fs::Permissions::from_mode(0o755)).unwrap();
    fs::set_permissions(source.join("nested"), fs::Permissions::from_mode(0o700)).unwrap();
    fs::set_permissions(
        source.join("nested").join("helper.sh"),
        fs::Permissions::from_mode(0o700),
    )
    .unwrap();

    let archive = super::verifier_tests_archive(&source).unwrap();
    // The archive is byte-deterministic for a stable tree.
    assert_eq!(archive, super::verifier_tests_archive(&source).unwrap());
    let mut listing = Vec::new();
    let mut reader = tar::Archive::new(io::Cursor::new(&archive));
    for entry in reader.entries().unwrap() {
        let entry = entry.unwrap();
        let header = entry.header();
        listing.push((
            entry.path().unwrap().to_string_lossy().into_owned(),
            header.mode().unwrap(),
            header.uid().unwrap(),
            header.gid().unwrap(),
            header.mtime().unwrap(),
            header.entry_type(),
            header.size().unwrap(),
        ));
    }
    let names: Vec<&str> = listing.iter().map(|entry| entry.0.as_str()).collect();
    assert_eq!(
        names,
        [
            "tests/",
            "tests/config.json",
            "tests/nested/",
            "tests/nested/helper.sh",
            "tests/test.sh"
        ]
    );
    for (_, _, uid, gid, mtime, _, _) in &listing {
        assert_eq!((*uid, *gid, *mtime), (0, 0, 0));
    }
    let expected: [(&str, u32); 5] = [
        ("tests/", 0o755),
        ("tests/config.json", 0o644),
        ("tests/nested/", 0o755),
        ("tests/nested/helper.sh", 0o755),
        ("tests/test.sh", 0o755),
    ];
    for ((name, mode, ..), (expected_name, expected_mode)) in listing.iter().zip(expected) {
        assert_eq!(name, expected_name);
        assert_eq!(
            *mode, expected_mode,
            "{name} must be readable and removable"
        );
    }
    // File bytes survive normalization.
    let mut reader = tar::Archive::new(io::Cursor::new(&archive));
    let mut config = String::new();
    reader
        .entries()
        .unwrap()
        .find_map(|entry| {
            let mut entry = entry.unwrap();
            (entry.path().unwrap() == Path::new("tests/config.json"))
                .then(|| entry.read_to_string(&mut config).map(|_| ()))
        })
        .expect("config entry")
        .unwrap();
    assert_eq!(config, "{}");
}

#[cfg(unix)]
#[test]
fn verifier_tests_archive_refuses_symlinks_and_oversized_files() {
    let temporary = tempfile::tempdir().unwrap();
    let source = temporary.path().join("tests");
    fs::create_dir(&source).unwrap();
    std::os::unix::fs::symlink("/etc/passwd", source.join("escape")).unwrap();
    assert!(super::verifier_tests_archive(&source).is_err());

    let second = temporary.path().join("second");
    fs::create_dir(&second).unwrap();
    fs::File::create(second.join("big.bin"))
        .unwrap()
        .set_len(65 * 1024 * 1024)
        .unwrap();
    assert!(super::verifier_tests_archive(&second).is_err());
}
