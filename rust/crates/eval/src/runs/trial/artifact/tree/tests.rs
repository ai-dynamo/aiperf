// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Private writer proofs use actual admitted GNU headers, not inert-link substitutes.

use super::*;
use crate::model::wire::plan::{ArtifactSpec, ComposeServiceName};
use crate::runs::trial::{ArtifactOutcome, ArtifactPayload};
use sha2::{Digest, Sha256};
use std::{
    ffi::OsStr,
    fs::{self, OpenOptions},
    io::{Read, Write},
    os::unix::{
        ffi::OsStrExt,
        fs::{MetadataExt, OpenOptionsExt},
    },
    rc::Rc,
};

pub(crate) type Entry<'a> = (&'a [u8], u8, u32, &'a [u8]);
pub(crate) fn artifact(
    entries: &[Entry<'_>],
    directory: bool,
    filtered: bool,
    destination: &str,
) -> CollectedArtifact {
    let mut raw = tempfile::NamedTempFile::new().unwrap();
    {
        let mut builder = tar::Builder::new(raw.as_file_mut());
        for &(path, kind, mode, data) in entries {
            let mut header = tar::Header::new_gnu();
            header.set_entry_type(tar::EntryType::new(kind));
            header.set_mode(mode);
            let body = if matches!(kind, b'1' | b'2' | b'5') {
                b"".as_slice()
            } else {
                data
            };
            header.set_size(body.len() as u64);
            if matches!(kind, b'1' | b'2') {
                header.set_link_name_literal(data).unwrap();
            }
            header.set_cksum();
            builder
                .append_data(&mut header, Path::new(OsStr::from_bytes(path)), body)
                .unwrap();
        }
        builder.finish().unwrap();
    }
    let mut reader = raw.reopen().unwrap();
    let mut hash = Sha256::new();
    let mut length = 0;
    let mut bytes = [0; 64 * 1024];
    loop {
        let count = reader.read(&mut bytes).unwrap();
        if count == 0 {
            break;
        }
        hash.update(&bytes[..count]);
        length += count as u64;
    }
    let mut archive = crate::runs::trial::archive_normalize::normalize(
        raw.as_file(),
        hash.finalize().into(),
        length,
        &mut || Ok(()),
    )
    .unwrap();
    if !directory {
        assert_eq!(archive.members.len(), 1);
        archive.members[0].path.length = 0;
    }
    CollectedArtifact {
        declaration: ArtifactSpec::collected_for_service(
            "/source".into(),
            Some(destination.into()),
            if filtered {
                vec!["never-match-this-pattern".into()]
            } else {
                vec![]
            },
            ComposeServiceName::main(),
        ),
        collection_kind: None,
        outcome: ArtifactOutcome::Collected {
            payload: std::sync::Arc::new(ArtifactPayload {
                archive,
                is_directory: directory,
            }),
        },
    }
}
fn read(path: &Path) -> Vec<u8> {
    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)
        .unwrap();
    assert!(file.metadata().unwrap().is_file());
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).unwrap();
    bytes
}

#[test]
fn selected_file_links_dangling_absolute_targets_and_non_utf8_names_are_actual_links() {
    for target in [
        b"/definitely-absent-target-\xff".as_slice(),
        b"relative-missing".as_slice(),
    ] {
        let trial = tempfile::tempdir().unwrap();
        let capture = artifact(
            &[(b"selected-link", b'2', 0o777, target)],
            false,
            false,
            "chosen/link",
        );
        let entries = write_declared_artifacts(trial.path(), &[capture]).unwrap();
        let path = trial.path().join("artifacts/chosen/link");
        assert_eq!(entries[0]["status"], "ok");
        assert!(fs::symlink_metadata(&path).unwrap().is_symlink());
        assert_eq!(fs::read_link(&path).unwrap().as_os_str().as_bytes(), target);
        let index: Value =
            serde_json::from_slice(&read(&trial.path().join("artifact-inventory/000000.json")))
                .unwrap();
        assert_eq!(index["members"][0]["storage"], "filesystem");
        assert_eq!(
            index["members"][0]["raw_path_bytes"],
            serde_json::json!(b"selected-link".as_slice())
        );
    }
    let trial = tempfile::tempdir().unwrap();
    let capture = artifact(
        &[
            (b".", b'5', 0o700, b""),
            (b"raw-\xff", b'0', 0o640, b"binary\0\xff"),
            (b"inner", b'2', 0o777, b"raw-\xff"),
            (b"empty", b'5', 0o711, b""),
        ],
        true,
        false,
        "tree",
    );
    let entries = write_declared_artifacts(trial.path(), &[capture]).unwrap();
    assert_eq!(entries[0]["status"], "ok");
    let root = trial.path().join("artifacts/tree");
    assert_eq!(
        read(&root.join(OsStr::from_bytes(b"raw-\xff"))),
        b"binary\0\xff"
    );
    assert_eq!(
        fs::read_link(root.join("inner"))
            .unwrap()
            .as_os_str()
            .as_bytes(),
        b"raw-\xff"
    );
    assert!(fs::symlink_metadata(root.join("empty")).unwrap().is_dir());
}

#[test]
fn copy_directory_retains_probe_d_raw_targets_without_data_filter_admission() {
    // Behavioral fixture: deployed Docker 29.8.1 Probe D, source/. copied into
    // a precreated destination (pinned Harbor's ordering), not a claim about
    // any particular go-archive source revision.
    let entries: &[Entry<'_>] = &[
        (b".", b'5', 0o755, b""),
        (b"sub", b'5', 0o755, b""),
        (b"sub/in.txt", b'0', 0o644, b"INNER\n"),
        (b"sub/esc", b'2', 0o777, b"../../outside/f.txt"),
        (b"rel", b'2', 0o777, b"../sub/in.txt"),
        (b"abs", b'2', 0o777, b"/tmp/outside-root/f.txt"),
    ];
    let trial = tempfile::tempdir().unwrap();
    let manifest =
        write_declared_artifacts(trial.path(), &[artifact(entries, true, false, "tree")]).unwrap();
    assert_eq!(manifest[0]["status"], "ok");
    let root = trial.path().join("artifacts/tree");
    let index: Value =
        serde_json::from_slice(&read(&trial.path().join("artifact-inventory/000000.json")))
            .unwrap();
    for (ordinal, path, target) in [
        (3, "sub/esc", b"../../outside/f.txt".as_slice()),
        (4, "rel", b"../sub/in.txt".as_slice()),
        (5, "abs", b"/tmp/outside-root/f.txt".as_slice()),
    ] {
        assert!(fs::symlink_metadata(root.join(path)).unwrap().is_symlink());
        assert_eq!(
            fs::read_link(root.join(path))
                .unwrap()
                .as_os_str()
                .as_bytes(),
            target
        );
        assert_eq!(
            index["members"][ordinal]["link_target_bytes"],
            serde_json::json!(target)
        );
        assert_eq!(
            index["members"][ordinal]["materialized_link_target_bytes"],
            serde_json::json!(target)
        );
    }
    assert_eq!(read(&root.join("sub/in.txt")), b"INNER\n");
    let filtered = tempfile::tempdir().unwrap();
    assert_eq!(
        write_declared_artifacts(filtered.path(), &[artifact(entries, true, true, "tree")])
            .unwrap()[0]["status"],
        "failed"
    );
}

#[test]
fn retained_relative_escape_link_cannot_grant_host_write_or_chmod_authority() {
    for filtered in [false, true] {
        let trial = tempfile::tempdir().unwrap();
        let canary = trial.path().join("canary");
        fs::write(&canary, b"unchanged").unwrap();
        let before = fs::symlink_metadata(&canary).unwrap();
        let captured = artifact(
            &[
                (b".", b'5', 0o755, b""),
                (b"sub", b'5', 0o755, b""),
                (b"sub/escape", b'2', 0o777, b"../../.."),
            ],
            true,
            false,
            "tree",
        );
        let follow = artifact(
            &[
                (b".", b'5', 0o755, b""),
                (b"sub/escape/canary", b'0', 0o777, b"must not write"),
            ],
            true,
            filtered,
            "tree",
        );
        let manifest = write_declared_artifacts(trial.path(), &[captured, follow]).unwrap();
        assert_eq!(manifest[0]["status"], "ok");
        assert_eq!(manifest[1]["status"], "failed");
        let link = trial.path().join("artifacts/tree/sub/escape");
        assert!(fs::symlink_metadata(&link).unwrap().is_symlink());
        assert_eq!(
            fs::read_link(&link).unwrap().as_os_str().as_bytes(),
            b"../../.."
        );
        assert_eq!(read(&canary), b"unchanged");
        assert_eq!(fs::symlink_metadata(&canary).unwrap().mode(), before.mode());
        fs::remove_dir_all(trial.path().join("artifacts")).unwrap();
        assert_eq!(read(&canary), b"unchanged");
    }
}

#[test]
fn escaping_link_text_is_never_followed_for_write_chmod_or_cleanup() {
    let outside = tempfile::tempdir().unwrap();
    let canary = outside.path().join("canary");
    fs::write(&canary, b"unchanged").unwrap();
    let before = fs::symlink_metadata(&canary).unwrap();
    let target = outside.path().as_os_str().as_bytes();
    let trial = tempfile::tempdir().unwrap();
    let capture = artifact(
        &[
            (b".", b'5', 0o755, b""),
            (b"escape", b'2', 0o777, target),
            (b"escape/canary", b'0', 0o777, b"must not write"),
        ],
        true,
        false,
        "tree",
    );
    let entries = write_declared_artifacts(trial.path(), &[capture]).unwrap();
    assert_eq!(entries[0]["status"], "failed");
    assert_eq!(read(&canary), b"unchanged");
    assert_eq!(fs::symlink_metadata(&canary).unwrap().mode(), before.mode());
    assert!(
        fs::symlink_metadata(trial.path().join("artifacts/tree/escape"))
            .unwrap()
            .is_symlink()
    );
    trial.close().unwrap();
    assert_eq!(read(&canary), b"unchanged");
}

#[test]
fn filtered_links_normalize_text_and_follow_only_owned_in_scope_ancestors() {
    let trial = tempfile::tempdir().unwrap();
    let capture = artifact(
        &[
            (b".", b'5', 0o755, b""),
            (b"real", b'5', 0o755, b""),
            (b"alias", b'2', 0o777, b"./real//"),
            (b"alias/file", b'0', 0o644, b"inside"),
        ],
        true,
        true,
        "tree",
    );
    let entries = write_declared_artifacts(trial.path(), &[capture]).unwrap();
    assert_eq!(entries[0]["status"], "ok");
    assert_eq!(
        read(&trial.path().join("artifacts/tree/real/file")),
        b"inside"
    );
    assert_eq!(
        fs::read_link(trial.path().join("artifacts/tree/alias")).unwrap(),
        Path::new("real")
    );
    let index: Value =
        serde_json::from_slice(&read(&trial.path().join("artifact-inventory/000000.json")))
            .unwrap();
    assert_eq!(
        index["members"][2]["link_target_bytes"],
        serde_json::json!(b"./real//".as_slice())
    );
    assert_eq!(
        index["members"][2]["materialized_link_target_bytes"],
        serde_json::json!(b"real".as_slice())
    );
    for target in [
        b"/absolute".as_slice(),
        b"../../outside".as_slice(),
        b"../../outside-\xff".as_slice(),
    ] {
        let trial = tempfile::tempdir().unwrap();
        let capture = artifact(
            &[(b".", b'5', 0o755, b""), (b"bad", b'2', 0o777, target)],
            true,
            true,
            "tree",
        );
        assert_eq!(
            write_declared_artifacts(trial.path(), &[capture]).unwrap()[0]["status"],
            "failed"
        );
    }
}

#[test]
fn per_route_hardlink_aliases_observe_python_truncate_vs_copy_replace() {
    for filtered in [false, true] {
        let trial = tempfile::tempdir().unwrap();
        let capture = artifact(
            &[
                (b".", b'5', 0o755, b""),
                (b"file", b'0', 0o640, b"old"),
                (b"hard", b'1', 0o640, b"file"),
                (b"file", b'0', 0o640, b"new"),
            ],
            true,
            filtered,
            "tree",
        );
        let ArtifactOutcome::Collected { payload } = &capture.outcome else {
            panic!("capture");
        };
        assert_eq!(
            payload.member(1).unwrap().offset,
            payload.member(2).unwrap().offset
        );
        assert_eq!(
            payload.length().unwrap(),
            6,
            "hardlinks retain a range, not a payload-sized duplicate"
        );
        assert_eq!(
            write_declared_artifacts(trial.path(), &[capture]).unwrap()[0]["status"],
            "ok"
        );
        let root = trial.path().join("artifacts/tree");
        assert_eq!(read(&root.join("file")), b"new");
        assert_eq!(
            read(&root.join("hard")),
            if filtered { b"new" } else { b"old" }
        );
        assert_eq!(
            fs::symlink_metadata(root.join("file")).unwrap().ino()
                == fs::symlink_metadata(root.join("hard")).unwrap().ino(),
            filtered
        );
    }
}

#[test]
fn modes_follow_copy_headers_vs_python_data_filter_without_chmod_follow() {
    for filtered in [false, true] {
        let trial = tempfile::tempdir().unwrap();
        fs::create_dir(trial.path().join("default-directory-mode")).unwrap();
        let default_mode = fs::symlink_metadata(trial.path().join("default-directory-mode"))
            .unwrap()
            .mode()
            & 0o7777;
        let capture = artifact(
            &[
                (b".", b'5', 0o000, b""),
                (b"file", b'0', 0o6661, b"mode"),
                (b"directory", b'5', 0o711, b""),
                (b"symlink", b'2', 0o000, b"file"),
            ],
            true,
            filtered,
            "tree",
        );
        assert_eq!(
            write_declared_artifacts(trial.path(), &[capture]).unwrap()[0]["status"],
            "ok"
        );
        let root = trial.path().join("artifacts/tree");
        assert_eq!(
            fs::symlink_metadata(root.join("file")).unwrap().mode() & 0o7777,
            if filtered { 0o640 } else { 0o6661 }
        );
        assert_eq!(
            fs::symlink_metadata(root.join("directory")).unwrap().mode() & 0o7777,
            if filtered { default_mode } else { 0o711 }
        );
        assert!(
            fs::symlink_metadata(root.join("symlink"))
                .unwrap()
                .is_symlink()
        );
        assert_eq!(
            fs::symlink_metadata(root).unwrap().mode() & 0o7777,
            default_mode
        );
    }
}

#[test]
fn hardlinks_to_symlinks_apply_only_the_selected_routes_metadata_rules() {
    for filtered in [false, true] {
        let trial = tempfile::tempdir().unwrap();
        let capture = artifact(
            &[
                (b".", b'5', 0o755, b""),
                (b"file", b'0', 0o640, b"content"),
                (b"symbolic", b'2', 0o777, b"file"),
                (b"hard-symbolic", b'1', 0o777, b"symbolic"),
            ],
            true,
            filtered,
            "tree",
        );
        assert_eq!(
            write_declared_artifacts(trial.path(), &[capture]).unwrap()[0]["status"],
            "ok"
        );
        let root = trial.path().join("artifacts/tree");
        assert!(
            fs::symlink_metadata(root.join("hard-symbolic"))
                .unwrap()
                .is_symlink()
        );
        assert_eq!(
            fs::read_link(root.join("hard-symbolic")).unwrap(),
            Path::new("file")
        );
        assert_eq!(
            fs::symlink_metadata(root.join("hard-symbolic"))
                .unwrap()
                .ino(),
            fs::symlink_metadata(root.join("symbolic")).unwrap().ino()
        );
        assert_eq!(
            fs::symlink_metadata(root.join("file")).unwrap().mode() & 0o777,
            if filtered { 0o755 } else { 0o640 }
        );
        let trial = tempfile::tempdir().unwrap();
        let capture = artifact(
            &[
                (b".", b'5', 0o755, b""),
                (b"symbolic", b'2', 0o777, b"missing"),
                (b"hard-symbolic", b'1', 0o777, b"symbolic"),
            ],
            true,
            filtered,
            "tree",
        );
        assert_eq!(
            write_declared_artifacts(trial.path(), &[capture]).unwrap()[0]["status"],
            "ok"
        );
        let root = trial.path().join("artifacts/tree");
        let original = fs::symlink_metadata(root.join("symbolic")).unwrap();
        let alias = fs::symlink_metadata(root.join("hard-symbolic")).unwrap();
        assert!(original.is_symlink());
        assert!(alias.is_symlink());
        assert_eq!(
            fs::read_link(root.join("hard-symbolic")).unwrap(),
            Path::new("missing")
        );
        assert_eq!(original.ino() == alias.ino(), !filtered);
    }
}

#[test]
fn large_binary_member_materializes_from_disk_without_an_artifact_envelope() {
    let trial = tempfile::tempdir().unwrap();
    let mut spool = tempfile::NamedTempFile::new().unwrap();
    let block = [0xabu8; 64 * 1024];
    let mut hash = Sha256::new();
    for _ in 0..1024 {
        spool.write_all(&block).unwrap();
        hash.update(block);
    }
    spool.write_all(&[0xff]).unwrap();
    hash.update([0xff]);
    let length = 64 * 1024 * 1024 + 1u64;
    let payload = ArtifactPayload::fixture(
        Rc::new(spool),
        vec![crate::model::wire::task::protocol::TransferMember {
            path: "".into(),
            kind: crate::model::wire::task::protocol::MemberKind::File,
            mode: 0o600,
            length,
            sha256: hash.finalize().into(),
        }],
    );
    let capture = CollectedArtifact {
        declaration: ArtifactSpec::collected_for_service(
            "/large".into(),
            Some("large".into()),
            vec![],
            ComposeServiceName::main(),
        ),
        collection_kind: None,
        outcome: ArtifactOutcome::Collected {
            payload: std::sync::Arc::new(payload),
        },
    };
    assert_eq!(
        write_declared_artifacts(trial.path(), &[capture]).unwrap()[0]["status"],
        "ok"
    );
    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(trial.path().join("artifacts/large"))
        .unwrap();
    assert_eq!(file.metadata().unwrap().len(), length);
    let mut actual = [0; 64 * 1024];
    for _ in 0..1024 {
        file.read_exact(&mut actual).unwrap();
        assert_eq!(actual, block);
    }
    let mut last = [0];
    file.read_exact(&mut last).unwrap();
    assert_eq!(last, [0xff]);
}

#[test]
fn file_directory_conflicts_fail_and_same_source_recollection_replaces_only_owned_leaves() {
    for filtered in [false, true] {
        for (first, second) in [(b'0', b'5'), (b'5', b'0'), (b'5', b'2')] {
            let trial = tempfile::tempdir().unwrap();
            let capture = artifact(
                &[
                    (b".", b'5', 0o755, b""),
                    (
                        b"node",
                        first,
                        0o755,
                        if first == b'0' { b"old" } else { b"" },
                    ),
                    (
                        b"node",
                        second,
                        0o755,
                        if second == b'2' { b"missing" } else { b"" },
                    ),
                ],
                true,
                filtered,
                "tree",
            );
            assert_eq!(
                write_declared_artifacts(trial.path(), &[capture]).unwrap()[0]["status"],
                "failed"
            );
        }
        let trial = tempfile::tempdir().unwrap();
        let old = artifact(
            &[(b".", b'5', 0o755, b""), (b"file", b'0', 0o644, b"old")],
            true,
            filtered,
            "tree",
        );
        let new = artifact(
            &[(b".", b'5', 0o755, b""), (b"file", b'0', 0o644, b"new")],
            true,
            filtered,
            "tree",
        );
        let entries = write_declared_artifacts(trial.path(), &[old, new]).unwrap();
        assert!(entries.iter().all(|entry| entry["status"] == "ok"));
        assert_eq!(read(&trial.path().join("artifacts/tree/file")), b"new");
    }
}

#[test]
fn long_paths_use_component_handles_instead_of_host_path_limit() {
    let trial = tempfile::tempdir().unwrap();
    let long = format!("{}file", "nested/".repeat(700));
    assert!(long.len() > 4096);
    let capture = artifact(
        &[
            (b".", b'5', 0o755, b""),
            (long.as_bytes(), b'0', 0o644, b"deep"),
        ],
        true,
        false,
        "tree",
    );
    assert_eq!(
        write_declared_artifacts(trial.path(), &[capture]).unwrap()[0]["status"],
        "ok"
    );
    let mut directory = super::unix::Directory::open(&trial.path().join("artifacts/tree")).unwrap();
    for _ in 0..700 {
        directory = directory.child(OsStr::new("nested")).unwrap();
    }
    let mut file = directory.regular(OsStr::new("file"), false).unwrap();
    let mut bytes = [0; 4];
    file.read_exact(&mut bytes).unwrap();
    assert_eq!(&bytes, b"deep");
    drop(file);
    drop(directory);
    trial.close().unwrap();
}

#[test]
fn restrictive_copy_directory_modes_are_finalized_after_children_and_recollections() {
    use std::os::unix::fs::PermissionsExt;
    let trial = tempfile::tempdir().unwrap();
    let first = artifact(
        &[
            (b".", b'5', 0o755, b""),
            (b"locked", b'5', 0o000, b""),
            (b"locked/inner", b'5', 0o500, b""),
            (b"locked/inner/file", b'0', 0o600, b"first"),
        ],
        true,
        false,
        "tree",
    );
    let second = artifact(
        &[
            (b".", b'5', 0o755, b""),
            (b"locked/inner/file", b'0', 0o600, b"second"),
        ],
        true,
        false,
        "tree",
    );
    let entries = write_declared_artifacts(trial.path(), &[first, second]).unwrap();
    assert!(entries.iter().all(|entry| entry["status"] == "ok"));
    let locked = trial.path().join("artifacts/tree/locked");
    assert_eq!(fs::symlink_metadata(&locked).unwrap().mode() & 0o777, 0);
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o700)).unwrap();
    let inner = locked.join("inner");
    assert_eq!(fs::symlink_metadata(&inner).unwrap().mode() & 0o777, 0o500);
    assert_eq!(read(&inner.join("file")), b"second");
    fs::set_permissions(inner, fs::Permissions::from_mode(0o700)).unwrap();
}

#[test]
fn corruption_is_not_published_and_host_placement_never_escapes_the_private_tree() {
    for (destination, expected) in [
        ("manifest.json", "artifacts/manifest.json"),
        ("../outside", "artifacts/outside"),
    ] {
        let trial = tempfile::tempdir().unwrap();
        let capture = artifact(
            &[(b"file", b'0', 0o600, b"bytes")],
            false,
            false,
            destination,
        );
        assert_eq!(
            write_declared_artifacts(trial.path(), &[capture]).unwrap()[0]["status"],
            "ok"
        );
        assert!(trial.path().join(expected).is_file());
        assert!(!trial.path().join("outside").exists());
    }
    let trial = tempfile::tempdir().unwrap();
    let spool = Rc::new(tempfile::NamedTempFile::new().unwrap());
    let payload = ArtifactPayload::fixture(
        spool,
        vec![crate::model::wire::task::protocol::TransferMember {
            path: "".into(),
            kind: crate::model::wire::task::protocol::MemberKind::File,
            mode: 0o600,
            length: 1,
            sha256: [0; 32],
        }],
    );
    let capture = CollectedArtifact {
        declaration: ArtifactSpec::collected_for_service(
            "/source".into(),
            Some("bad".into()),
            vec![],
            ComposeServiceName::main(),
        ),
        collection_kind: None,
        outcome: ArtifactOutcome::Collected {
            payload: std::sync::Arc::new(payload),
        },
    };
    assert_eq!(
        write_declared_artifacts(trial.path(), &[capture]).unwrap()[0]["status"],
        "failed"
    );
    assert!(fs::symlink_metadata(trial.path().join("artifacts/bad")).is_err());
}

#[test]
fn manifest_side_effect_follows_contained_links_and_preserves_hardlink_aliases() {
    let trial = tempfile::tempdir().unwrap();
    let original = br#"[{"source":"/authored","destination":"artifacts/authored","type":"file","status":"ok","extra":true}]"#;
    let capture = artifact(
        &[
            (b".", b'5', 0o755, b""),
            (b"target", b'0', 0o640, original),
            (b"alias", b'1', 0o640, b"target"),
            (b"manifest.json", b'2', 0o777, b"target"),
        ],
        true,
        false,
        ".",
    );
    let annotations = write_declared_artifacts(trial.path(), &[capture]).unwrap();
    assert_eq!(annotations[0]["status"], "ok");
    let root = trial.path().join("artifacts");
    assert_eq!(
        fs::read_link(root.join("manifest.json")).unwrap(),
        Path::new("target")
    );
    assert_eq!(
        fs::metadata(root.join("target")).unwrap().ino(),
        fs::metadata(root.join("alias")).unwrap().ino()
    );
    let bytes = fs::read(root.join("target")).unwrap();
    assert_eq!(bytes, fs::read(root.join("alias")).unwrap());
    let entries: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(entries.as_array().unwrap().len(), 2);
    assert_eq!(entries[0]["exclude"], Value::Null);
    assert!(entries[0].get("extra").is_none());
    assert_eq!(entries[1]["destination"], "artifacts");
    assert!(!bytes.ends_with(b"\n"));
}

#[test]
fn manifest_outside_link_never_reads_or_truncates_host_target() {
    let outside = tempfile::tempdir().unwrap();
    let target = outside.path().join("canary");
    fs::write(&target, b"host unchanged").unwrap();
    let trial = tempfile::tempdir().unwrap();
    let capture = artifact(
        &[
            (b".", b'5', 0o755, b""),
            (b"manifest.json", b'2', 0o777, target.as_os_str().as_bytes()),
        ],
        true,
        false,
        ".",
    );
    let annotations = write_declared_artifacts(trial.path(), &[capture]).unwrap();
    assert_eq!(annotations[0]["status"], "ok");
    assert_eq!(annotations[0]["manifest_cause"], "host_authority_boundary");
    assert_eq!(fs::read(target).unwrap(), b"host unchanged");
}

#[test]
fn unrecorded_service_remains_inspectable_without_canonical_manifest_claim() {
    let trial = tempfile::tempdir().unwrap();
    let mut capture = artifact(&[(b"file", b'0', 0o640, b"retained")], false, false, "data");
    capture.declaration = capture.declaration.with_service_presence(None).unwrap();
    let annotations = write_declared_artifacts(trial.path(), &[capture]).unwrap();
    assert_eq!(
        annotations[0]["cause"],
        "declaration_provenance_unavailable"
    );
    assert_eq!(
        fs::read(trial.path().join("artifacts/data")).unwrap(),
        b"retained"
    );
    assert!(!trial.path().join("artifacts/manifest.json").exists());
}

#[test]
fn shared_writer_layouts_separate_verifier_authored_files_from_controller_evidence() {
    use crate::runs::trial::{HarborArtifactLayout, TrialRecord, write_harbor_trial_artifacts};

    for layout in [
        HarborArtifactLayout::Trial,
        HarborArtifactLayout::VerificationGeneration,
    ] {
        let directory = tempfile::tempdir().unwrap();
        let mut record = TrialRecord::failed_for_tests();
        record.verifier_output =
            Some((b"controller stdout".to_vec(), b"controller stderr".to_vec()));
        record.artifacts = vec![artifact(
            &[(b"agent", b'0', 0o640, b"original agent")],
            false,
            false,
            "agent",
        )];
        record.verifier_artifact = Some(artifact(
            &[
                (b".", b'5', 0o755, b""),
                (b"stdout.txt", b'0', 0o640, b"authored stdout"),
                (b"stderr.txt", b'0', 0o640, b"authored stderr"),
                (b"manifest.json", b'0', 0o640, b"authored manifest"),
                (b"raw-link", b'2', 0o777, b"/outside-target"),
            ],
            true,
            false,
            "unused-verifier-destination",
        ));
        write_harbor_trial_artifacts(directory.path(), &record, layout).unwrap();
        let transcripts = if layout == HarborArtifactLayout::Trial {
            directory.path().join("verifier")
        } else {
            directory.path().to_owned()
        };
        assert_eq!(
            fs::read(transcripts.join("stdout.txt")).unwrap(),
            b"controller stdout"
        );
        assert_eq!(
            fs::read(transcripts.join("stderr.txt")).unwrap(),
            b"controller stderr"
        );
        assert_eq!(
            fs::read(directory.path().join("verifier-files/stdout.txt")).unwrap(),
            b"authored stdout"
        );
        assert_eq!(
            fs::read(directory.path().join("verifier-files/stderr.txt")).unwrap(),
            b"authored stderr"
        );
        assert_eq!(
            fs::read(directory.path().join("verifier-files/manifest.json")).unwrap(),
            b"authored manifest"
        );
        assert_eq!(
            fs::read_link(directory.path().join("verifier-files/raw-link")).unwrap(),
            Path::new("/outside-target")
        );
        let manifest: Value = serde_json::from_slice(
            &fs::read(directory.path().join("verifier-files.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(manifest["status"], "ok");
        assert_eq!(manifest["trust"], "untrusted");
        assert!(
            directory
                .path()
                .join("verifier-inventory/000000.json")
                .is_file()
        );
        assert_eq!(
            directory.path().join("artifacts").exists(),
            layout == HarborArtifactLayout::Trial
        );
        assert!(!directory.path().join("verification-input").exists());
    }
}

#[test]
fn held_manifest_links_preserve_original_absolute_label_after_replacement() {
    let trial = tempfile::tempdir().unwrap();
    let label = trial.path().canonicalize().unwrap();
    let directory = aiperf_core::fsio::artifact_file::open_directory_no_follow(&label).unwrap();
    let relocation = tempfile::tempdir().unwrap();
    let held = relocation.path().join("original-trial");
    fs::rename(trial.path(), &held).unwrap();
    fs::create_dir(trial.path()).unwrap();
    let target = label.join("artifacts/target");
    let original = br#"[{"source":"/authored","destination":"artifacts/authored","type":"file","status":"ok","extra":true}]"#;
    let capture = artifact(
        &[
            (b".", b'5', 0o755, b""),
            (b"target", b'0', 0o640, original),
            (b"alias", b'1', 0o640, b"target"),
            (b"manifest.json", b'2', 0o777, target.as_os_str().as_bytes()),
        ],
        true,
        false,
        ".",
    );
    let annotations =
        crate::runs::trial::write_declared_artifacts_at(&directory, &label, &[capture]).unwrap();
    assert_eq!(annotations[0]["status"], "ok");
    let root = held.join("artifacts");
    assert_eq!(
        fs::read_link(root.join("manifest.json")).unwrap(),
        target.as_path()
    );
    assert_eq!(
        fs::metadata(root.join("target")).unwrap().ino(),
        fs::metadata(root.join("alias")).unwrap().ino()
    );
    let bytes = fs::read(root.join("target")).unwrap();
    assert_eq!(bytes, fs::read(root.join("alias")).unwrap());
    let entries: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(entries.as_array().unwrap().len(), 2);
    assert_eq!(entries[0]["exclude"], Value::Null);
    assert!(entries[0].get("extra").is_none());
    assert_eq!(entries[1]["destination"], "artifacts");
    assert!(!bytes.ends_with(b"\n"));
    assert_eq!(fs::read_dir(trial.path()).unwrap().count(), 0);
}

#[test]
fn held_manifest_outside_link_preserves_host_authority_boundary() {
    let outside = tempfile::tempdir().unwrap();
    let target = outside.path().join("canary");
    fs::write(&target, b"host unchanged").unwrap();
    let trial = tempfile::tempdir().unwrap();
    let label = trial.path().canonicalize().unwrap();
    let directory = aiperf_core::fsio::artifact_file::open_directory_no_follow(&label).unwrap();
    let relocation = tempfile::tempdir().unwrap();
    let held = relocation.path().join("original-trial");
    fs::rename(trial.path(), &held).unwrap();
    fs::create_dir(trial.path()).unwrap();
    let capture = artifact(
        &[
            (b".", b'5', 0o755, b""),
            (b"manifest.json", b'2', 0o777, target.as_os_str().as_bytes()),
        ],
        true,
        false,
        ".",
    );
    let annotations =
        crate::runs::trial::write_declared_artifacts_at(&directory, &label, &[capture]).unwrap();
    assert_eq!(annotations[0]["status"], "ok");
    assert_eq!(annotations[0]["manifest_cause"], "host_authority_boundary");
    assert_eq!(fs::read(target).unwrap(), b"host unchanged");
    assert!(
        held.join("artifacts/manifest.json")
            .symlink_metadata()
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert_eq!(fs::read_dir(trial.path()).unwrap().count(), 0);
}

#[test]
fn held_writer_layouts_preserve_verifier_files_after_root_replacement() {
    use crate::runs::trial::{HarborArtifactLayout, TrialRecord, write_harbor_trial_artifacts_at};

    for layout in [
        HarborArtifactLayout::Trial,
        HarborArtifactLayout::VerificationGeneration,
    ] {
        let directory = tempfile::tempdir().unwrap();
        let label = directory.path().canonicalize().unwrap();
        let custody = aiperf_core::fsio::artifact_file::open_directory_no_follow(&label).unwrap();
        let relocation = tempfile::tempdir().unwrap();
        let held = relocation.path().join("original-trial");
        fs::rename(directory.path(), &held).unwrap();
        fs::create_dir(directory.path()).unwrap();
        let mut record = TrialRecord::failed_for_tests();
        record.verifier_output =
            Some((b"controller stdout".to_vec(), b"controller stderr".to_vec()));
        record.artifacts = vec![artifact(
            &[(b"agent", b'0', 0o640, b"original agent")],
            false,
            false,
            "agent",
        )];
        record.verifier_artifact = Some(artifact(
            &[
                (b".", b'5', 0o755, b""),
                (b"stdout.txt", b'0', 0o640, b"authored stdout"),
                (b"stderr.txt", b'0', 0o640, b"authored stderr"),
                (b"manifest.json", b'0', 0o640, b"authored manifest"),
                (b"raw-link", b'2', 0o777, b"/outside-target"),
            ],
            true,
            false,
            "unused-verifier-destination",
        ));
        write_harbor_trial_artifacts_at(&custody, &label, &record, layout).unwrap();
        let transcripts = if layout == HarborArtifactLayout::Trial {
            held.as_path().join("verifier")
        } else {
            held.as_path().to_owned()
        };
        assert_eq!(
            fs::read(transcripts.join("stdout.txt")).unwrap(),
            b"controller stdout"
        );
        assert_eq!(
            fs::read(transcripts.join("stderr.txt")).unwrap(),
            b"controller stderr"
        );
        assert_eq!(
            fs::read(held.as_path().join("verifier-files/stdout.txt")).unwrap(),
            b"authored stdout"
        );
        assert_eq!(
            fs::read(held.as_path().join("verifier-files/stderr.txt")).unwrap(),
            b"authored stderr"
        );
        assert_eq!(
            fs::read(held.as_path().join("verifier-files/manifest.json")).unwrap(),
            b"authored manifest"
        );
        assert_eq!(
            fs::read_link(held.as_path().join("verifier-files/raw-link")).unwrap(),
            Path::new("/outside-target")
        );
        let manifest: Value =
            serde_json::from_slice(&fs::read(held.as_path().join("verifier-files.json")).unwrap())
                .unwrap();
        assert_eq!(manifest["status"], "ok");
        assert_eq!(manifest["trust"], "untrusted");
        assert!(
            held.as_path()
                .join("verifier-inventory/000000.json")
                .is_file()
        );
        assert_eq!(
            held.as_path().join("artifacts").exists(),
            layout == HarborArtifactLayout::Trial
        );
        assert!(!held.as_path().join("verification-input").exists());
        assert_eq!(fs::read_dir(directory.path()).unwrap().count(), 0);
    }
}
