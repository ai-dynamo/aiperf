// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Original anonymous native payload data, never runtime or root authority.

use std::{
    io::{Seek, SeekFrom, Write},
    os::unix::fs::{MetadataExt, PermissionsExt},
};

use crate::model::wire::task::protocol::{PrivateArchiveMember, TransferMember};

use super::*;

fn archive(entries: &[(&str, MemberKind, &[u8])]) -> PrivateRootArchive {
    let mut payload = tempfile::tempfile().unwrap();
    assert!(payload.metadata().unwrap().is_file());
    assert_eq!(payload.metadata().unwrap().nlink(), 0);
    // Match the actual anonymous capture producer before writing private bytes;
    // tempfile allocation alone does not establish private permissions.
    payload
        .set_permissions(std::fs::Permissions::from_mode(0o600))
        .unwrap();
    assert_eq!(
        payload.metadata().unwrap().permissions().mode() & 0o777,
        0o600
    );
    let mut members = Vec::new();
    for (path, kind, bytes) in entries {
        payload.write_all(bytes).unwrap();
        members.push(PrivateArchiveMember {
            member: TransferMember {
                path: (*path).into(),
                kind: *kind,
                mode: if *kind == MemberKind::Dir {
                    0o2750
                } else {
                    0o640
                },
                length: bytes.len() as u64,
                sha256: if *kind == MemberKind::Dir {
                    [0; 32]
                } else {
                    Sha256::digest(bytes).into()
                },
            },
            modified_seconds: -123_456_789,
            modified_nanoseconds: 987_654_321,
            uid: 13579,
            gid: 24680,
        });
    }
    payload.flush().unwrap();
    PrivateRootArchive::untrusted_data(members, payload, Vec::new(), Vec::new())
}

#[test]
fn positional_native_reads_preserve_metadata_raw_links_and_shared_cursor() {
    let snapshot = archive(&[
        ("history", MemberKind::Dir, b""),
        (
            "history/session.jsonl",
            MemberKind::File,
            b"original-private-session",
        ),
        ("history/link", MemberKind::Symlink, b"../../outside/\xff"),
    ]);
    let original = snapshot.members.clone();
    let mut cursor = snapshot.payload.try_clone().unwrap();
    cursor.seek(SeekFrom::Start(3)).unwrap();
    snapshot.validate_native_data().unwrap();
    let mut bytes = [0xa5; 64];
    let count = snapshot.read_member_at(1, 9, &mut bytes).unwrap();
    assert_eq!(&bytes[..count], b"private-session");
    assert!(bytes[count..].iter().all(|byte| *byte == 0xa5));
    let count = snapshot.read_member_at(2, 0, &mut bytes).unwrap();
    assert_eq!(&bytes[..count], b"../../outside/\xff");
    assert_eq!(snapshot.read_member_at(0, 0, &mut bytes), Ok(0));
    assert_eq!(snapshot.read_member_at(1, 24, &mut bytes), Ok(0));
    assert_eq!(
        snapshot.read_member_at(1, 25, &mut bytes),
        Err(TaskRuntimeError::Protocol)
    );
    assert_eq!(
        snapshot.read_member_at(3, 0, &mut bytes),
        Err(TaskRuntimeError::Protocol)
    );
    assert_eq!(snapshot.read_member_at(1, 0, &mut []), Ok(0));
    assert_eq!(cursor.stream_position().unwrap(), 3);
    assert_eq!(snapshot.members, original);
    snapshot.validate_native_data().unwrap();
    assert_eq!(cursor.stream_position().unwrap(), 3);
}

#[test]
fn native_validation_streams_beyond_frames_without_an_aggregate_inventory_cap() {
    let large = vec![0x5a; task_protocol::MAX_FRAME_BYTES * 3 + 17];
    let snapshot = archive(&[("session.jsonl", MemberKind::File, &large)]);
    snapshot.validate_native_data().unwrap();
    let mut bytes = [0; 32];
    assert_eq!(
        snapshot.read_member_at(0, large.len() as u64 - 5, &mut bytes),
        Ok(5)
    );
    assert_eq!(&bytes[..5], &[0x5a; 5]);

    let mut snapshot = archive(&[]);
    for ordinal in 0..=task_protocol::MAX_ITEMS {
        snapshot.members.push(PrivateArchiveMember {
            member: TransferMember {
                path: format!("history/{ordinal}.jsonl"),
                kind: MemberKind::File,
                mode: 0o600,
                length: 0,
                sha256: Sha256::digest([]).into(),
            },
            modified_seconds: i64::MIN,
            modified_nanoseconds: 999_999_999,
            uid: u32::MAX,
            gid: u32::MAX,
        });
    }
    snapshot.validate_native_data().unwrap();
    assert_eq!(
        snapshot.read_member_at(task_protocol::MAX_ITEMS, 0, &mut bytes),
        Ok(0)
    );
    assert_eq!(snapshot.members.last().unwrap().modified_seconds, i64::MIN);
}

#[test]
fn native_validation_rejects_changed_bytes_lengths_inventory_and_timestamps() {
    for defect in [
        "digest",
        "changed-bytes",
        "truncated",
        "trailing",
        "duplicate",
        "timestamp",
        "directory",
        "overflow",
    ] {
        let mut snapshot = archive(&[("session.jsonl", MemberKind::File, b"abc")]);
        match defect {
            "digest" => snapshot.members[0].member.sha256 = [0; 32],
            "changed-bytes" => {
                let mut writer = snapshot.payload.try_clone().unwrap();
                writer.seek(SeekFrom::Start(0)).unwrap();
                writer.write_all(b"xyz").unwrap();
            }
            "truncated" => snapshot.payload.set_len(2).unwrap(),
            "trailing" => snapshot.payload.set_len(4).unwrap(),
            "duplicate" => snapshot.members.push(snapshot.members[0].clone()),
            "timestamp" => snapshot.members[0].modified_nanoseconds = 1_000_000_000,
            "directory" => snapshot.members[0].member.kind = MemberKind::Dir,
            "overflow" => {
                snapshot.members[0].member.length = u64::MAX;
                let mut next = snapshot.members[0].clone();
                next.member.path = "next.jsonl".into();
                next.member.length = 1;
                snapshot.members.push(next);
            }
            _ => unreachable!(),
        }
        assert_eq!(
            snapshot.validate_native_data(),
            Err(TaskRuntimeError::Protocol),
            "{defect}"
        );
    }
}

#[test]
fn native_data_requires_original_anonymous_private_file_not_a_named_projection() {
    let named = tempfile::NamedTempFile::new().unwrap();
    let snapshot = PrivateRootArchive::untrusted_data(
        Vec::new(),
        named.as_file().try_clone().unwrap(),
        Vec::new(),
        Vec::new(),
    );
    assert!(snapshot.payload.metadata().unwrap().nlink() > 0);
    assert_eq!(
        snapshot.validate_native_data(),
        Err(TaskRuntimeError::Admission)
    );

    let snapshot = archive(&[("session.jsonl", MemberKind::File, b"abc")]);
    snapshot
        .payload
        .set_permissions(std::fs::Permissions::from_mode(0o644))
        .unwrap();
    assert_eq!(
        snapshot.validate_native_data(),
        Err(TaskRuntimeError::Admission)
    );
}

#[test]
fn checked_sequential_payload_ranges_preserve_member_bytes_cursor_and_private_length() {
    let names: Vec<_> = (0..2048).map(|index| format!("small-{index}")).collect();
    let large = vec![b'L'; task_protocol::MAX_FRAME_BYTES * 2 + 3];
    let mut entries: Vec<(&str, MemberKind, &[u8])> = names
        .iter()
        .map(|name| (name.as_str(), MemberKind::File, &b"x"[..]))
        .collect();
    entries.push(("large", MemberKind::File, &large));
    entries.push(("link", MemberKind::Symlink, b"../raw-\xff"));
    let snapshot = archive(&entries);
    snapshot.validate_native_data().unwrap();
    let total = snapshot.payload.metadata().unwrap().len();
    let mut cursor = snapshot.payload.try_clone().unwrap();
    cursor.seek(SeekFrom::Start(2)).unwrap();
    let mut absolute = 0u64;
    let mut buffer = vec![0; task_protocol::MAX_FRAME_BYTES];
    for metadata in &snapshot.members {
        let mut remaining = metadata.member.length;
        let mut digest = Sha256::new();
        while remaining != 0 {
            let length = remaining.min(buffer.len() as u64) as usize;
            let count = snapshot
                .read_checked_payload_at(total, absolute, &mut buffer[..length])
                .unwrap();
            assert!(count > 0 && count <= length);
            digest.update(&buffer[..count]);
            absolute = absolute.checked_add(count as u64).unwrap();
            remaining -= count as u64;
        }
        assert_eq!(<[u8; 32]>::from(digest.finalize()), metadata.member.sha256);
    }
    assert_eq!(absolute, total);
    assert_eq!(cursor.stream_position().unwrap(), 2);
    assert_eq!(
        snapshot.read_checked_payload_at(total, absolute, &mut []),
        Ok(0)
    );
    assert_eq!(
        snapshot.read_checked_payload_at(total, u64::MAX, &mut [0]),
        Err(TaskRuntimeError::Protocol)
    );
    snapshot.payload.set_len(total + 1).unwrap();
    assert_eq!(
        snapshot.read_checked_payload_at(total, 0, &mut [0]),
        Err(TaskRuntimeError::Protocol)
    );
    snapshot.payload.set_len(total).unwrap();
    snapshot
        .payload
        .set_permissions(std::fs::Permissions::from_mode(0o644))
        .unwrap();
    assert_eq!(
        snapshot.read_checked_payload_at(total, absolute, &mut []),
        Err(TaskRuntimeError::Admission)
    );
}

#[test]
fn empty_native_data_keeps_actual_absence_and_omission_labels() {
    let mut snapshot = archive(&[]);
    snapshot.missing_paths.push("codex/sessions".into());
    snapshot.omitted_paths.push("codex/socket".into());
    snapshot.validate_native_data().unwrap();
    assert_eq!(snapshot.missing_paths, ["codex/sessions"]);
    assert_eq!(snapshot.omitted_paths, ["codex/socket"]);
    assert!(snapshot.members.is_empty());
}
