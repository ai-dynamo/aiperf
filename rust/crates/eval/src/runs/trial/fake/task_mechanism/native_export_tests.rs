// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Modeled helper byte export; this data fixture grants no runtime or root authority.

use super::super::FakeScript;
use super::*;
use crate::model::wire::task::protocol::{ExportRequest, MemberKind};
use sha2::{Digest, Sha256};

#[test]
fn direct_and_descendant_binary_exports_keep_exact_bytes_digests_order_and_exclusions() {
    let state = FakeContainerState::new(FakeScript::default());
    let target = OwnedTaskIdentity {
        task_id: "session".into(),
        backend: "docker".into(),
        site: "fake".into(),
        resource: "resource".into(),
        generation: "session".into(),
        container_generation: None,
        container: "main".into(),
        image: "image".into(),
    };
    let direct = vec![0xff, 0, 1];
    let descendant = vec![0, 0xfe, 2];
    let mut container = FakeContainer {
        task: "task".into(),
        ..Default::default()
    };
    container
        .files
        .insert("/original/direct.bin".into(), "stale text".into());
    container.files.insert(
        "/original/nested/data.bin".into(),
        "stale descendant".into(),
    );
    container
        .files
        .insert("/original/nested/text".into(), "text".into());
    container
        .binary_files
        .insert("/original/direct.bin".into(), direct.clone());
    container
        .binary_files
        .insert("/original/nested/data.bin".into(), descendant.clone());
    container
        .binary_files
        .insert("/original/nested/skip.bin".into(), vec![9, 8]);
    state
        .lock()
        .containers
        .insert(target.resource.clone(), container);
    let request = ExportRequest {
        root: "/original".into(),
        paths: vec!["nested".into(), "direct.bin".into()],
        max_bytes: u64::MAX,
        exclude: vec!["nested/skip.bin".into()],
    };
    let (members, payload) = export(&state, &target, &request).unwrap();
    assert_eq!(
        members
            .iter()
            .map(|member| member.path.as_str())
            .collect::<Vec<_>>(),
        ["direct.bin", "nested", "nested/data.bin", "nested/text"]
    );
    assert_eq!(payload, [direct, descendant, b"text".to_vec()].concat());
    let mut offset = 0;
    for member in &members {
        if member.kind == MemberKind::Dir {
            continue;
        }
        let end = offset + member.length as usize;
        assert_eq!(
            member.sha256,
            <[u8; 32]>::from(Sha256::digest(&payload[offset..end]))
        );
        offset = end;
    }
    assert_eq!(offset, payload.len());
}
