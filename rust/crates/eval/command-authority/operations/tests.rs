// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Real filesystem and raw frame regression tests; standalone rustc needs no crates.

use super::*;
use std::{io::Cursor, os::unix::fs::symlink, path::PathBuf};

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "aiperf-operations-test-{}-{}",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn path(&self) -> String {
        self.0.to_str().unwrap().to_owned()
    }
    fn request(&self, members: Vec<TransferMember>) -> InstallRequest {
        let owner = fs::metadata(&self.0).unwrap();
        InstallRequest {
            replace_directories: Vec::new(),
            root: self.path(),
            uid: owner.uid(),
            gid: owner.gid(),
            members,
        }
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}
fn member(path: &str, data: &[u8]) -> TransferMember {
    let mut hash = Sha256::new();
    hash.update(data);
    TransferMember {
        path: path.to_owned(),
        kind: MemberKind::File,
        mode: 0o751,
        length: data.len() as u64,
        sha256: hash.finish(),
    }
}
fn input(data: &[u8], end: bool) -> Cursor<Vec<u8>> {
    let mut wire = Vec::new();
    for bytes in data.chunks(129) {
        task_protocol::write_frame(&mut wire, FrameKind::TransferData, bytes).unwrap();
    }
    if end {
        task_protocol::write_frame(&mut wire, FrameKind::TransferComplete, &[]).unwrap();
    }
    Cursor::new(wire)
}
fn frames(bytes: Vec<u8>) -> Vec<task_protocol::Frame> {
    let mut input = Cursor::new(bytes);
    let mut frames = Vec::new();
    while input.position() < input.get_ref().len() as u64 {
        frames.push(task_protocol::read_frame(&mut input).unwrap());
    }
    frames
}

fn exported(request: ExportRequest) -> (Vec<TransferMember>, Vec<u8>) {
    let mut output = Vec::new();
    export(request, &mut output).unwrap();
    let mut validator = task_protocol::SessionValidator::export();
    let mut members = Vec::new();
    let mut data = Vec::new();
    for frame in frames(output) {
        match validator.accept(frame).unwrap() {
            task_protocol::SessionEvent::Members(next) => members.extend(next),
            task_protocol::SessionEvent::TransferData(next) => data.extend(next),
            task_protocol::SessionEvent::TransferComplete => {}
            _ => panic!("unexpected export event"),
        }
    }
    assert!(validator.is_terminal());
    (members, data)
}

#[test]
fn private_install_is_fresh_owned_private_and_ordinary_install_still_reuses() {
    let scratch = Scratch::new();
    let mut request = scratch.request(vec![member("credential", b"secret")]);
    request.root.push_str("/new-root");
    prepare_private_root(request.clone(), &mut input(b"secret", true)).unwrap();
    let actual = fs::metadata(&request.root).unwrap();
    assert_eq!((actual.uid(), actual.gid()), (request.uid, request.gid));
    assert_eq!(actual.mode() & 0o7777, 0o700);
    assert_eq!(
        fs::read(format!("{}/credential", request.root)).unwrap(),
        b"secret"
    );
    let mut duplicate = input(b"secret", true);
    assert!(prepare_private_root(request.clone(), &mut duplicate).is_err());
    assert_eq!(duplicate.position(), 0);
    // Ordinary install can still reuse the root and preserve unrelated data.
    fs::write(format!("{}/unrelated", request.root), b"keep").unwrap();
    install(request.clone(), &mut input(b"secret", true)).unwrap();
    assert_eq!(
        fs::read(format!("{}/unrelated", request.root)).unwrap(),
        b"keep"
    );
}

#[test]
fn private_install_rejects_existing_files_symlink_leaves_and_symlink_parents() {
    let scratch = Scratch::new();
    fs::write(scratch.0.join("existing"), b"keep").unwrap();
    symlink("missing", scratch.0.join("link")).unwrap();
    symlink(&scratch.0, scratch.0.join("parent-link")).unwrap();
    for leaf in ["existing", "link", "parent-link/new", "absent-parent/new"] {
        let mut request = scratch.request(Vec::new());
        request.root.push_str(&format!("/{leaf}"));
        assert!(prepare_private_root(request, &mut input(b"", true)).is_err());
    }
    assert_eq!(fs::read(scratch.0.join("existing")).unwrap(), b"keep");
    assert!(!scratch.0.join("new").exists());
}

#[test]
fn private_install_partial_input_never_publishes_or_clears_target() {
    let scratch = Scratch::new();
    let mut request = scratch.request(vec![member("credential", b"secret")]);
    request.root.push_str("/new-root");
    assert!(prepare_private_root(request.clone(), &mut input(b"wrong!", true)).is_err());
    assert!(!Path::new(&request.root).exists());
    let retained: Vec<_> = fs::read_dir(&scratch.0)
        .unwrap()
        .map(Result::unwrap)
        .collect();
    assert_eq!(retained.len(), 1);
    assert_eq!(retained[0].metadata().unwrap().mode() & 0o7777, 0o700);
    assert!(fs::read_dir(retained[0].path()).unwrap().next().is_none());
    // Failure retains only private helper state, never an accepted/reused root.
    prepare_private_root(request, &mut input(b"secret", true)).unwrap();
}

fn native_member(path: &str, kind: MemberKind, data: &[u8]) -> task_protocol::PrivateArchiveMember {
    let mut value = member(path, data);
    value.kind = kind;
    value.mode = if kind == MemberKind::Symlink {
        0o777
    } else {
        0o750
    };
    if kind == MemberKind::Dir {
        value.sha256 = [0; 32];
    }
    task_protocol::PrivateArchiveMember {
        member: value,
        modified_seconds: -5,
        modified_nanoseconds: 123_456_789,
        // SAFETY: these identity getters take no arguments and cannot fail.
        uid: unsafe { geteuid() },
        gid: unsafe { getegid() },
    }
}

fn native_input(input: &mut Vec<u8>, metadata: &task_protocol::PrivateArchiveMember, bytes: &[u8]) {
    task_protocol::write_frame(
        &mut *input,
        FrameKind::PrivateArchiveManifest,
        &task_protocol::encode_private_archive_members(std::slice::from_ref(metadata)).unwrap(),
    )
    .unwrap();
    if !bytes.is_empty() {
        task_protocol::write_frame(input, FrameKind::TransferData, bytes).unwrap();
    }
}

#[test]
fn original_private_root_restores_native_bytes_links_times_then_archives_and_retires() {
    let scratch = Scratch::new();
    let mut request = scratch.request(vec![
        member("secret/auth", b"private-credential"),
        TransferMember {
            path: "sessions".into(),
            kind: MemberKind::Dir,
            mode: 0o755,
            length: 0,
            sha256: [0; 32],
        },
    ]);
    request.root.push_str("/private");
    let mut input = input(b"private-credential", true);
    task_protocol::write_frame(input.get_mut(), FrameKind::RestorePrivateRoot, &[]).unwrap();
    let expected = [
        native_member("sessions", MemberKind::Dir, b""),
        native_member(
            "sessions/history.jsonl",
            MemberKind::File,
            b"native-history",
        ),
        native_member("sessions/link", MemberKind::Symlink, b"../secret/auth-\xff"),
    ];
    native_input(input.get_mut(), &expected[0], b"");
    native_input(input.get_mut(), &expected[1], b"native-history");
    native_input(input.get_mut(), &expected[2], b"../secret/auth-\xff");
    task_protocol::write_frame(input.get_mut(), FrameKind::TransferComplete, &[]).unwrap();
    let export = ExportRequest {
        root: request.root.clone(),
        paths: vec!["sessions".into()],
        max_bytes: u64::MAX,
        exclude: vec![],
    };
    task_protocol::write_frame(
        input.get_mut(),
        FrameKind::Export,
        &export.encode().unwrap(),
    )
    .unwrap();
    task_protocol::write_frame(input.get_mut(), FrameKind::RetirePrivateRoot, &[]).unwrap();
    let mut output = Vec::new();
    private_root_session(request.clone(), &mut input, &mut output).unwrap();
    assert!(!Path::new(&request.root).exists());
    let output = frames(output);
    assert_eq!(output[0].kind, FrameKind::PrivateRootReady);
    assert_eq!(output[1].kind, FrameKind::TransferComplete);
    let actual: Vec<_> = output
        .iter()
        .filter(|frame| frame.kind == FrameKind::PrivateArchiveManifest)
        .flat_map(|frame| task_protocol::decode_private_archive_members(&frame.payload).unwrap())
        .collect();
    assert_eq!(actual.len(), expected.len());
    for (actual, original) in actual.iter().zip(expected) {
        assert_eq!(actual.member, original.member);
        assert_eq!(
            (actual.modified_seconds, actual.modified_nanoseconds),
            (-5, 123_456_789)
        );
        assert_eq!((actual.uid, actual.gid), (request.uid, request.gid));
    }
    let bytes: Vec<_> = output
        .into_iter()
        .filter(|frame| frame.kind == FrameKind::TransferData)
        .flat_map(|frame| frame.payload)
        .collect();
    assert_eq!(bytes, b"native-history../secret/auth-\xff");
}

#[test]
fn native_restore_stop_aborts_staged_payload_and_keeps_original_retirement() {
    let scratch = Scratch::new();
    let mut request = scratch.request(vec![]);
    request.root.push_str("/private");
    let mut input = input(b"", true);
    task_protocol::write_frame(input.get_mut(), FrameKind::RestorePrivateRoot, &[]).unwrap();
    let metadata = native_member("sessions/file", MemberKind::File, b"abcdef");
    native_input(input.get_mut(), &metadata, b"abc");
    task_protocol::write_frame(input.get_mut(), FrameKind::Stop, &[]).unwrap();
    task_protocol::write_frame(input.get_mut(), FrameKind::RetirePrivateRoot, &[]).unwrap();
    let mut output = Vec::new();
    private_root_session(request.clone(), &mut input, &mut output).unwrap();
    let kinds: Vec<_> = frames(output).into_iter().map(|frame| frame.kind).collect();
    assert_eq!(
        kinds,
        [
            FrameKind::PrivateRootReady,
            FrameKind::Failed,
            FrameKind::TransferComplete
        ]
    );
    assert!(!Path::new(&request.root).exists());
}

#[test]
#[ignore = "requires root to exercise distinct original native member owners"]
fn native_restore_preserves_mixed_member_owners_without_changing_private_root_owner() {
    // SAFETY: this no-argument identity getter cannot fail.
    assert_eq!(unsafe { geteuid() }, 0);
    let scratch = Scratch::new();
    let mut request = scratch.request(vec![]);
    request.root.push_str("/private");
    let private = prepare_private_root(request.clone(), &mut input(b"", true)).unwrap();
    let mut directory = native_member("sessions", MemberKind::Dir, b"");
    directory.uid = 13579;
    directory.gid = 24680;
    directory.member.mode = 0o2750;
    let mut file = native_member("sessions/native", MemberKind::File, b"original");
    file.uid = 24681;
    file.gid = 13580;
    file.member.mode = 0o6750;
    let mut wire = Vec::new();
    native_input(&mut wire, &directory, b"");
    native_input(&mut wire, &file, b"original");
    task_protocol::write_frame(&mut wire, FrameKind::TransferComplete, &[]).unwrap();
    assert!(
        restore_native_stream(
            &private.file,
            request.uid,
            request.gid,
            &mut Cursor::new(wire)
        )
        .unwrap()
    );
    private.check(&private.target).unwrap();
    let root = private.file.metadata().unwrap();
    assert_eq!(
        (root.uid(), root.gid(), root.mode() & 0o7777),
        (request.uid, request.gid, 0o700)
    );
    for original in [&directory, &file] {
        let actual =
            fs::symlink_metadata(Path::new(&request.root).join(&original.member.path)).unwrap();
        assert_eq!(
            (actual.uid(), actual.gid(), actual.mode() & 0o7777),
            (original.uid, original.gid, original.member.mode)
        );
        assert_eq!(
            (actual.mtime(), actual.mtime_nsec()),
            (
                original.modified_seconds,
                i64::from(original.modified_nanoseconds)
            )
        );
    }
    assert_eq!(
        fs::read(Path::new(&request.root).join("sessions/native")).unwrap(),
        b"original"
    );
    retire_private_tree(&private.file, mount_id(&private.file).unwrap()).unwrap();
    assert!(entries(&private.file).unwrap().is_empty());
}

#[test]
fn native_restore_refusal_drains_without_overwrite_and_keeps_original_retirement() {
    let scratch = Scratch::new();
    let mut request = scratch.request(vec![member("sessions/history.jsonl", b"keep")]);
    request.root.push_str("/private");
    let mut input = input(b"keep", true);
    task_protocol::write_frame(input.get_mut(), FrameKind::RestorePrivateRoot, &[]).unwrap();
    native_input(
        input.get_mut(),
        &native_member("sessions/history.jsonl", MemberKind::File, b"replace"),
        b"replace",
    );
    task_protocol::write_frame(input.get_mut(), FrameKind::TransferComplete, &[]).unwrap();
    let export = ExportRequest {
        root: request.root.clone(),
        paths: vec!["sessions/history.jsonl".into()],
        max_bytes: u64::MAX,
        exclude: vec![],
    };
    task_protocol::write_frame(
        input.get_mut(),
        FrameKind::Export,
        &export.encode().unwrap(),
    )
    .unwrap();
    task_protocol::write_frame(input.get_mut(), FrameKind::RetirePrivateRoot, &[]).unwrap();
    let mut output = Vec::new();
    private_root_session(request.clone(), &mut input, &mut output).unwrap();
    let output = frames(output);
    assert_eq!(output[1].kind, FrameKind::Failed);
    let bytes: Vec<_> = output
        .into_iter()
        .filter(|frame| frame.kind == FrameKind::TransferData)
        .flat_map(|frame| frame.payload)
        .collect();
    assert_eq!(bytes, b"keep");
    assert!(!Path::new(&request.root).exists());
}

#[test]
fn incomplete_native_restore_never_acknowledges_or_claims_retirement() {
    let scratch = Scratch::new();
    let mut request = scratch.request(vec![]);
    request.root.push_str("/private");
    let mut input = input(b"", true);
    task_protocol::write_frame(input.get_mut(), FrameKind::RestorePrivateRoot, &[]).unwrap();
    let metadata = native_member("sessions/file", MemberKind::File, b"abc");
    task_protocol::write_frame(
        input.get_mut(),
        FrameKind::PrivateArchiveManifest,
        &task_protocol::encode_private_archive_members(&[metadata]).unwrap(),
    )
    .unwrap();
    task_protocol::write_frame(input.get_mut(), FrameKind::TransferComplete, &[]).unwrap();
    task_protocol::write_frame(input.get_mut(), FrameKind::RetirePrivateRoot, &[]).unwrap();
    let mut output = Vec::new();
    assert!(private_root_session(request.clone(), &mut input, &mut output).is_err());
    let output = frames(output);
    assert_eq!(output.len(), 1);
    assert_eq!(output[0].kind, FrameKind::PrivateRootReady);
    assert!(Path::new(&request.root).exists());
    assert!(!Path::new(&request.root).join("sessions/file").exists());
}

#[test]
fn original_private_stream_archives_native_tree_before_full_retirement() {
    let scratch = Scratch::new();
    let mut request = scratch.request(vec![
        member("secrets/auth.json", b"credential"),
        member("sessions/2026/rollout.jsonl", b"native-history"),
    ]);
    request.root.push_str("/private");
    let selected = ExportRequest {
        root: request.root.clone(),
        paths: vec!["sessions".into(), "missing".into()],
        max_bytes: u64::MAX,
        exclude: Vec::new(),
    };
    let mut input = input(b"credentialnative-history", true);
    task_protocol::write_frame(
        input.get_mut(),
        FrameKind::Export,
        &selected.encode().unwrap(),
    )
    .unwrap();
    task_protocol::write_frame(input.get_mut(), FrameKind::RetirePrivateRoot, &[]).unwrap();
    let mut output = Vec::new();
    private_root_session(request.clone(), &mut input, &mut output).unwrap();
    assert!(!Path::new(&request.root).exists());
    let mut output = frames(output).into_iter();
    assert_eq!(output.next().unwrap().kind, FrameKind::PrivateRootReady);
    let omissions = output.next().unwrap();
    assert_eq!(omissions.kind, FrameKind::PrivateArchiveOmissions);
    assert!(
        task_protocol::decode_private_archive_omissions(&omissions.payload)
            .unwrap()
            .is_empty()
    );
    let manifest = output.next().unwrap();
    assert_eq!(manifest.kind, FrameKind::PrivateArchiveManifest);
    let members = task_protocol::decode_private_archive_members(&manifest.payload).unwrap();
    assert!(
        members
            .iter()
            .all(|item| item.member.path.starts_with("sessions"))
    );
    assert_eq!(
        members.last().unwrap().member.path,
        "sessions/2026/rollout.jsonl"
    );
    assert_eq!(members.last().unwrap().member.mode, 0o751);
    assert_eq!(members.last().unwrap().uid, request.uid);
    let mut native = Vec::new();
    for frame in output {
        match frame.kind {
            FrameKind::TransferData => native.extend(frame.payload),
            FrameKind::TransferComplete => {}
            _ => panic!("unexpected private archive frame"),
        }
    }
    assert_eq!(native, b"native-history");
}

#[test]
fn private_archive_preserves_raw_links_without_traversing_credential_home() {
    let scratch = Scratch::new();
    let mut request = scratch.request(vec![member("secrets/auth.json", b"credential")]);
    request.root.push_str("/private");
    let private = prepare_private_root(request.clone(), &mut input(b"credential", true)).unwrap();
    symlink("secrets", Path::new(&request.root).join("sessions")).unwrap();
    let mut output = Vec::new();
    export_held(
        &private.file,
        ExportRequest {
            root: request.root,
            paths: vec!["sessions".into()],
            max_bytes: u64::MAX,
            exclude: Vec::new(),
        },
        &mut output,
        true,
    )
    .unwrap();
    let output = frames(output);
    assert_eq!(output[0].kind, FrameKind::PrivateArchiveOmissions);
    let inventory = task_protocol::decode_private_archive_members(&output[1].payload).unwrap();
    assert_eq!(inventory.len(), 1);
    assert_eq!(inventory[0].member.kind, MemberKind::Symlink);
    assert_eq!(output[2].payload, b"secrets");
    assert!(!output.iter().any(|frame| {
        frame
            .payload
            .windows(b"credential".len())
            .any(|bytes| bytes == b"credential")
    }));
}

#[test]
fn private_archive_omits_fifo_without_losing_native_files_or_retirement() {
    unsafe extern "C" {
        fn mkfifo(path: *const c_char, mode: u32) -> c_int;
    }
    struct InjectFifo {
        input: Cursor<Vec<u8>>,
        path: CString,
        native: PathBuf,
        installed: bool,
    }
    impl Read for InjectFifo {
        fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
            // Empty installation completes after its one frame. Inject only
            // after original publication, before the first archive control read.
            if !self.installed && self.input.position() == task_protocol::HEADER_BYTES as u64 {
                assert_eq!(unsafe { mkfifo(self.path.as_ptr(), 0o600) }, 0);
                fs::write(&self.native, b"native-history").unwrap();
                self.installed = true;
            }
            self.input.read(output)
        }
    }
    let scratch = Scratch::new();
    let mut request = scratch.request(vec![]);
    request.root.push_str("/private");
    let selection = ExportRequest {
        root: request.root.clone(),
        paths: vec!["sentinel".into(), "native.jsonl".into()],
        max_bytes: u64::MAX,
        exclude: Vec::new(),
    };
    let mut source = input(b"", true);
    task_protocol::write_frame(
        source.get_mut(),
        FrameKind::Export,
        &selection.encode().unwrap(),
    )
    .unwrap();
    task_protocol::write_frame(source.get_mut(), FrameKind::RetirePrivateRoot, &[]).unwrap();
    let mut source = InjectFifo {
        input: source,
        path: name(&format!("{}/sentinel", request.root)).unwrap(),
        native: Path::new(&request.root).join("native.jsonl"),
        installed: false,
    };
    let mut output = Vec::new();
    private_root_session(request.clone(), &mut source, &mut output).unwrap();
    assert!(!Path::new(&request.root).exists());
    let output = frames(output);
    assert_eq!(output[0].kind, FrameKind::PrivateRootReady);
    assert_eq!(
        task_protocol::decode_private_archive_omissions(&output[1].payload).unwrap(),
        ["sentinel"]
    );
    let members = task_protocol::decode_private_archive_members(&output[2].payload).unwrap();
    assert_eq!(members.len(), 1);
    assert_eq!(members[0].member.path, "native.jsonl");
    assert_eq!(output[3].kind, FrameKind::TransferData);
    assert_eq!(output[3].payload, b"native-history");
    assert_eq!(output[4].kind, FrameKind::TransferComplete);
}

#[test]
fn failed_private_archive_does_not_destroy_original_retirement_control() {
    let scratch = Scratch::new();
    let mut request = scratch.request(vec![]);
    request.root.push_str("/private");
    let selection = ExportRequest {
        root: request.root.clone(),
        paths: vec!["missing/child".into()],
        max_bytes: u64::MAX,
        exclude: Vec::new(),
    };
    let mut source = input(b"", true);
    task_protocol::write_frame(
        source.get_mut(),
        FrameKind::Export,
        &selection.encode().unwrap(),
    )
    .unwrap();
    // A selected missing parent is an explicit absent selection, so force an
    // unsupported authority path instead; the subsequent retirement must remain.
    let forbidden = ExportRequest {
        paths: vec![".aiperf-command-authority-source".into()],
        ..selection
    };
    task_protocol::write_frame(
        source.get_mut(),
        FrameKind::Export,
        &forbidden.encode().unwrap(),
    )
    .unwrap();
    task_protocol::write_frame(source.get_mut(), FrameKind::RetirePrivateRoot, &[]).unwrap();
    let mut output = Vec::new();
    private_root_session(request.clone(), &mut source, &mut output).unwrap();
    assert!(!Path::new(&request.root).exists());
    assert!(
        frames(output)
            .iter()
            .any(|frame| frame.kind == FrameKind::Failed)
    );
}

#[test]
fn private_root_publication_refuses_collision_and_replaced_stage_or_parent() {
    for replacement in ["target", "stage", "parent"] {
        let scratch = Scratch::new();
        fs::create_dir(scratch.0.join("parent")).unwrap();
        let mut request = scratch.request(Vec::new());
        request.root.push_str("/parent/new-root");
        let private = PrivateRoot::create(&request).unwrap();
        let staging = scratch.0.join("parent").join(&private.temporary);
        match replacement {
            "target" => {
                fs::create_dir(&request.root).unwrap();
                fs::write(format!("{}/unrelated", request.root), b"keep").unwrap();
            }
            "stage" => {
                fs::rename(&staging, scratch.0.join("original-stage")).unwrap();
                fs::create_dir(&staging).unwrap();
                fs::set_permissions(&staging, fs::Permissions::from_mode(0o700)).unwrap();
            }
            "parent" => {
                fs::rename(scratch.0.join("parent"), scratch.0.join("original-parent")).unwrap();
                fs::create_dir(scratch.0.join("parent")).unwrap();
            }
            _ => panic!("unexpected test case"),
        }
        assert!(private.publish(request.uid, request.gid).is_err());
        if replacement == "target" {
            assert_eq!(
                fs::read(format!("{}/unrelated", request.root)).unwrap(),
                b"keep"
            );
        } else {
            assert!(!Path::new(&request.root).exists());
        }
    }
}

#[test]
fn selected_directory_links_expand_but_inner_links_remain_raw_members() {
    let source = Scratch::new();
    fs::create_dir(source.0.join("real")).unwrap();
    fs::create_dir(source.0.join("real/empty")).unwrap();
    fs::write(source.0.join("real/data"), b"payload").unwrap();
    symlink("missing", source.0.join("real/dangling")).unwrap();
    symlink("..", source.0.join("real/up")).unwrap();
    symlink("real", source.0.join("selected")).unwrap();
    let (members, data) = exported(ExportRequest {
        root: source.path(),
        paths: vec!["selected".into()],
        max_bytes: 100,
        exclude: Vec::new(),
    });
    assert_eq!(members.len(), 5);
    assert_eq!(members[0].path, "selected");
    assert_eq!(members[0].kind, MemberKind::Dir);
    let kinds: BTreeMap<_, _> = members
        .iter()
        .map(|member| (member.path.as_str(), member.kind))
        .collect();
    assert_eq!(kinds["selected/empty"], MemberKind::Dir);
    assert_eq!(kinds["selected/dangling"], MemberKind::Symlink);
    assert_eq!(kinds["selected/up"], MemberKind::Symlink);
    let mut offset = 0;
    for member in &members {
        let end = offset + member.length as usize;
        if member.kind != MemberKind::Dir {
            assert_eq!(
                member.sha256,
                self::member("unused", &data[offset..end]).sha256
            );
        }
        offset = end;
    }
    assert_eq!(offset, data.len());
    assert_eq!(data, b"missingpayload..");
    let (all, _) = exported(ExportRequest {
        root: source.path(),
        paths: vec![],
        max_bytes: 100,
        exclude: Vec::new(),
    });
    assert_eq!(
        all.iter()
            .find(|member| member.path == "selected")
            .unwrap()
            .kind,
        MemberKind::Symlink
    );
    assert!(
        !all.iter()
            .any(|member| member.path.starts_with("selected/"))
    );
}

#[test]
fn selected_dangling_link_exports_raw_target_bytes() {
    let source = Scratch::new();
    symlink("missing", source.0.join("dangling")).unwrap();
    // Harbor copies a selected dangling link as the link itself (docker cp
    // without -L preserves the raw symlink), so the export must fall back to
    // the raw member instead of failing on the unresolved target.
    let (members, data) = exported(ExportRequest {
        root: source.path(),
        paths: vec!["dangling".into()],
        max_bytes: 100,
        exclude: Vec::new(),
    });
    assert_eq!(members.len(), 1);
    assert_eq!(members[0].path, "dangling");
    assert_eq!(members[0].kind, MemberKind::Symlink);
    assert_eq!(data, b"missing");
    assert_eq!(members[0].sha256, member("unused", b"missing").sha256);
}

#[test]
fn selected_file_link_exports_raw_link_not_file_content() {
    let source = Scratch::new();
    fs::write(source.0.join("real"), b"payload").unwrap();
    symlink("real", source.0.join("filelink")).unwrap();
    // A selected link to a regular file is not a directory under test -d, so
    // the export keeps the raw link member rather than expanding the target.
    let (members, data) = exported(ExportRequest {
        root: source.path(),
        paths: vec!["filelink".into()],
        max_bytes: 100,
        exclude: Vec::new(),
    });
    assert_eq!(members.len(), 1);
    assert_eq!(members[0].path, "filelink");
    assert_eq!(members[0].kind, MemberKind::Symlink);
    assert_eq!(data, b"real");
    assert_eq!(members[0].sha256, member("unused", b"real").sha256);
}

#[test]
fn export_follows_task_ancestors_absolute_targets_and_dotdot_not_source_root_confinement() {
    let source = Scratch::new();
    fs::create_dir_all(source.0.join("actual/nested")).unwrap();
    fs::create_dir(source.0.join("links")).unwrap();
    fs::write(source.0.join("actual/nested/data"), b"task-data").unwrap();
    symlink("actual", source.0.join("relative")).unwrap();
    symlink(source.0.join("actual"), source.0.join("absolute")).unwrap();
    symlink("../actual/nested", source.0.join("links/up")).unwrap();
    for request in [
        ExportRequest {
            root: format!("{}/relative/nested", source.path()),
            paths: vec!["data".into()],
            max_bytes: 100,
            exclude: Vec::new(),
        },
        ExportRequest {
            root: format!("{}/absolute/nested", source.path()),
            paths: vec!["data".into()],
            max_bytes: 100,
            exclude: Vec::new(),
        },
        ExportRequest {
            root: format!("{}/links", source.path()),
            paths: vec!["up/data".into()],
            max_bytes: 100,
            exclude: Vec::new(),
        },
        ExportRequest {
            root: source.path(),
            paths: vec!["relative/nested/data".into()],
            max_bytes: 100,
            exclude: Vec::new(),
        },
    ] {
        let (members, data) = exported(request);
        assert_eq!(members.len(), 1);
        assert_eq!(members[0].kind, MemberKind::File);
        assert_eq!(data, b"task-data");
    }
    assert!(
        install(
            source.request(vec![member("relative/nested/data", b"replacement")]),
            &mut input(b"replacement", true)
        )
        .is_err(),
        "install ancestry stays strictly no-follow"
    );
    assert_eq!(
        fs::read(source.0.join("actual/nested/data")).unwrap(),
        b"task-data"
    );
}

#[test]
fn ancestor_targets_preserve_raw_non_utf8_components_and_trailing_dot_directory_checks() {
    let source = Scratch::new();
    let raw = source.0.join(OsStr::from_bytes(b"raw-\xff"));
    fs::create_dir(&raw).unwrap();
    fs::write(raw.join("data"), b"raw-name").unwrap();
    symlink(OsStr::from_bytes(b"raw-\xff"), source.0.join("alias")).unwrap();
    let (_, data) = exported(ExportRequest {
        root: format!("{}/alias", source.path()),
        paths: vec!["data".into()],
        max_bytes: 100,
        exclude: Vec::new(),
    });
    assert_eq!(data, b"raw-name");
    symlink("alias/data/.", source.0.join("not-a-directory")).unwrap();
    let (members, target) = exported(ExportRequest {
        root: source.path(),
        paths: vec!["not-a-directory".into()],
        max_bytes: 100,
        exclude: Vec::new(),
    });
    assert_eq!(members[0].kind, MemberKind::Symlink);
    assert_eq!(target, b"alias/data/.");
    assert!(
        export(
            ExportRequest {
                root: source.path(),
                paths: vec!["not-a-directory/child".into()],
                max_bytes: 100,
                exclude: Vec::new(),
            },
            &mut Vec::new()
        )
        .is_err()
    );
}

#[test]
fn ancestor_resolution_uses_linux_link_limit_without_rejecting_a_raw_cycle_member() {
    let source = Scratch::new();
    fs::create_dir(source.0.join("actual")).unwrap();
    fs::write(source.0.join("actual/data"), b"x").unwrap();
    for (prefix, count) in [("valid", 40), ("overflow", 41)] {
        for index in 0..count {
            let target = if index + 1 == count {
                "actual".into()
            } else {
                format!("{prefix}{}", index + 1)
            };
            symlink(target, source.0.join(format!("{prefix}{index}"))).unwrap();
        }
    }
    let (_, data) = exported(ExportRequest {
        root: source.path(),
        paths: vec!["valid0/data".into()],
        max_bytes: 100,
        exclude: Vec::new(),
    });
    assert_eq!(data, b"x");
    let error = export(
        ExportRequest {
            root: source.path(),
            paths: vec!["overflow0/data".into()],
            max_bytes: 100,
            exclude: Vec::new(),
        },
        &mut Vec::new(),
    )
    .unwrap_err();
    assert_eq!(error.raw_os_error(), Some(40));
    symlink("cycle", source.0.join("cycle")).unwrap();
    let (members, data) = exported(ExportRequest {
        root: source.path(),
        paths: vec!["cycle".into()],
        max_bytes: 100,
        exclude: Vec::new(),
    });
    assert_eq!(members[0].kind, MemberKind::Symlink);
    assert_eq!(data, b"cycle");
}

#[test]
fn resolved_authority_and_proc_magic_ancestors_never_export_control_content() {
    let source = Scratch::new();
    let authority = source.0.join(".aiperf-command-authority-source");
    fs::create_dir(&authority).unwrap();
    fs::write(authority.join("key"), b"control-secret").unwrap();
    symlink(".aiperf-command-authority-source", source.0.join("alias")).unwrap();
    let held = File::open(&authority).unwrap();
    for request in [
        ExportRequest {
            root: source.path(),
            paths: vec!["alias".into()],
            max_bytes: 100,
            exclude: Vec::new(),
        },
        ExportRequest {
            root: source.path(),
            paths: vec!["alias/key".into()],
            max_bytes: 100,
            exclude: Vec::new(),
        },
        ExportRequest {
            root: format!("{}/alias", source.path()),
            paths: vec!["key".into()],
            max_bytes: 100,
            exclude: Vec::new(),
        },
        ExportRequest {
            root: "/proc/self/fd".into(),
            paths: vec![format!("{}/key", held.as_raw_fd())],
            max_bytes: 100,
            exclude: Vec::new(),
        },
    ] {
        let mut output = Vec::new();
        assert!(export(request, &mut output).is_err());
        assert!(output.is_empty());
    }
    assert!(export_authority(&File::open("/proc/self/exe").unwrap()).is_err());
    let (members, data) = exported(ExportRequest {
        root: source.path(),
        paths: vec![],
        max_bytes: 100,
        exclude: Vec::new(),
    });
    assert_eq!(members.len(), 1);
    assert_eq!(members[0].path, "alias");
    assert_eq!(members[0].kind, MemberKind::Symlink);
    assert_eq!(data, b".aiperf-command-authority-source");
}

#[test]
fn export_streams_large_inventories_across_bounded_manifests() {
    let source = Scratch::new();
    fs::create_dir(source.0.join("tree")).unwrap();
    for index in 0..4100 {
        fs::write(
            source
                .0
                .join("tree")
                .join(format!("{index:04}-{}", "x".repeat(230))),
            [],
        )
        .unwrap();
    }
    let mut output = Vec::new();
    export(
        ExportRequest {
            root: source.path(),
            paths: vec!["tree".into()],
            max_bytes: 0,
            exclude: Vec::new(),
        },
        &mut output,
    )
    .unwrap();
    assert!(output.len() > task_protocol::MAX_REQUEST_BYTES);
    let mut validator = task_protocol::SessionValidator::export();
    let mut count = 0;
    let mut manifests = 0;
    for frame in frames(output) {
        assert!(frame.payload.len() <= task_protocol::MAX_FRAME_BYTES);
        if let task_protocol::SessionEvent::Members(members) = validator.accept(frame).unwrap() {
            manifests += 1;
            count += members.len();
        }
    }
    assert_eq!(count, 4101);
    assert!(manifests > 1);
    assert!(validator.is_terminal());
}

#[test]
fn raw_roundtrip_checks_modes_ownership_counts_and_bytes() {
    let source = Scratch::new();
    let destination = Scratch::new();
    let data: Vec<_> = (0..150_000).map(|index| (index % 256) as u8).collect();
    let members = vec![
        TransferMember {
            path: "nested".into(),
            kind: MemberKind::Dir,
            mode: 0o750,
            length: 0,
            sha256: [0; 32],
        },
        member("nested/raw", &data),
        member("empty", &[]),
    ];
    install(source.request(members.clone()), &mut input(&data, true)).unwrap();
    let metadata = fs::metadata(source.0.join("nested/raw")).unwrap();
    assert_eq!(metadata.mode() & 0o7777, 0o751);
    let owner = fs::metadata(&source.0).unwrap();
    assert_eq!((metadata.uid(), metadata.gid()), (owner.uid(), owner.gid()));
    assert_eq!(
        fs::metadata(source.0.join("nested")).unwrap().mode() & 0o7777,
        0o750
    );
    let mut output = Vec::new();
    export(
        ExportRequest {
            exclude: Vec::new(),
            root: source.path(),
            paths: vec![],
            max_bytes: data.len() as u64,
        },
        &mut output,
    )
    .unwrap();
    let mut validator = task_protocol::SessionValidator::export();
    let mut received = Vec::new();
    let mut declared = Vec::new();
    for frame in frames(output) {
        match validator.accept(frame).unwrap() {
            task_protocol::SessionEvent::Members(members) => declared.extend(members),
            task_protocol::SessionEvent::TransferData(bytes) => received.extend(bytes),
            task_protocol::SessionEvent::TransferComplete => {}
            _ => panic!("unexpected response"),
        }
    }
    assert!(validator.is_terminal());
    assert_eq!(declared.len(), 3);
    assert_eq!(received, data);
    install(destination.request(declared), &mut input(&received, true)).unwrap();
    assert_eq!(fs::read(destination.0.join("nested/raw")).unwrap(), data);
}

#[test]
fn selected_root_roundtrips_and_upload_parent_mode_is_explicit() {
    let source = Scratch::new();
    let target = Scratch::new();
    fs::create_dir(source.0.join("nested")).unwrap();
    fs::write(source.0.join("nested/output"), b"root bytes").unwrap();
    fs::write(source.0.join("excluded.tmp"), b"excluded").unwrap();
    fs::write(target.0.join("stale"), b"stale").unwrap();
    let mut output = Vec::new();
    export(
        ExportRequest {
            root: source.path(),
            paths: vec![".".into()],
            max_bytes: 10,
            exclude: vec!["*.tmp".into()],
        },
        &mut output,
    )
    .unwrap();
    let mut members = Vec::new();
    let mut payload = Vec::new();
    let mut validator = task_protocol::SessionValidator::export();
    for frame in frames(output) {
        match validator.accept(frame).unwrap() {
            task_protocol::SessionEvent::Members(chunk) => members.extend(chunk),
            task_protocol::SessionEvent::TransferData(bytes) => payload.extend(bytes),
            _ => {}
        }
    }
    assert!(validator.is_terminal());
    assert_eq!(members[0].path, ".");
    assert_eq!(members[0].kind, MemberKind::Dir);
    assert_eq!(payload, b"root bytes");
    members[0].mode = 0o777;
    let mut request = target.request(members);
    request.replace_directories = vec![".".into()];
    install(request, &mut input(&payload, true)).unwrap();
    assert!(!target.0.join("stale").exists());
    assert!(!target.0.join("excluded.tmp").exists());
    assert_eq!(
        fs::read(target.0.join("nested/output")).unwrap(),
        b"root bytes"
    );
    assert_eq!(fs::metadata(&target.0).unwrap().mode() & 0o7777, 0o777);
}

#[test]
fn artifact_directory_excludes_before_open_and_replaces_stale_grader_contents() {
    let source = Scratch::new();
    let target = Scratch::new();
    fs::create_dir_all(source.0.join("result/nested/empty")).unwrap();
    fs::write(
        source.0.join("result/nested/kept.bin"),
        vec![0x9a; 2 * 1024 * 1024 + 3],
    )
    .unwrap();
    fs::write(source.0.join("result/nested/omit.tmp"), b"excluded").unwrap();
    symlink(
        "/missing/not-readable",
        source.0.join("result/nested/skip.link"),
    )
    .unwrap();
    let metadata = fs::metadata(source.0.join("result/nested/kept.bin")).unwrap();
    fs::set_permissions(
        source.0.join("result/nested/kept.bin"),
        fs::Permissions::from_mode((metadata.mode() & 0o7777) | 0o100),
    )
    .unwrap();
    let mut output = Vec::new();
    export(
        ExportRequest {
            root: source.path(),
            paths: vec!["result".into()],
            max_bytes: u64::MAX,
            exclude: vec!["*.tmp".into(), "*.link".into()],
        },
        &mut output,
    )
    .unwrap();
    let mut inventory = Vec::new();
    let mut payload = Vec::new();
    for frame in frames(output) {
        match frame.kind {
            FrameKind::TransferManifest => {
                inventory.extend(task_protocol::decode_members(&frame.payload).unwrap())
            }
            FrameKind::TransferData => payload.extend(frame.payload),
            FrameKind::TransferComplete => {}
            _ => panic!("unexpected frame"),
        }
    }
    assert!(
        inventory
            .iter()
            .any(|member| member.path == "result/nested/empty" && member.kind == MemberKind::Dir)
    );
    assert!(
        !inventory
            .iter()
            .any(|member| member.path.ends_with(".tmp") || member.path.ends_with(".link"))
    );
    fs::create_dir_all(target.0.join("result/nested")).unwrap();
    fs::write(target.0.join("result/nested/stale.txt"), b"stale").unwrap();
    fs::write(
        target.0.join("result/nested/omit.tmp"),
        b"old excluded file",
    )
    .unwrap();
    fs::write(target.0.join("sibling"), b"preserved").unwrap();
    let mut request = target.request(inventory);
    request.replace_directories = vec!["result".into()];
    install(request, &mut input(&payload, true)).unwrap();
    assert_eq!(
        fs::read(target.0.join("result/nested/kept.bin")).unwrap(),
        payload
    );
    assert!(!target.0.join("result/nested/stale.txt").exists());
    assert!(!target.0.join("result/nested/omit.tmp").exists());
    assert!(target.0.join("result/nested/empty").is_dir());
    assert_eq!(fs::read(target.0.join("sibling")).unwrap(), b"preserved");
    assert_ne!(
        fs::metadata(target.0.join("result/nested/kept.bin"))
            .unwrap()
            .mode()
            & 0o100,
        0
    );
}

#[test]
fn replacing_directory_cannot_follow_destination_or_parent_symlink() {
    let target = Scratch::new();
    let outside = Scratch::new();
    fs::write(outside.0.join("sentinel"), b"untouched").unwrap();
    symlink(&outside.0, target.0.join("linked")).unwrap();
    let directory = |path: &str| TransferMember {
        path: path.into(),
        kind: MemberKind::Dir,
        mode: 0o755,
        length: 0,
        sha256: [0; 32],
    };
    for path in ["linked", "linked/nested"] {
        let mut request = target.request(vec![directory(path)]);
        request.replace_directories = vec![path.into()];
        assert!(install(request, &mut input(&[], true)).is_err());
        assert_eq!(fs::read(outside.0.join("sentinel")).unwrap(), b"untouched");
    }
}

#[test]
fn artifact_export_streams_beyond_the_unrelated_64mib_blob_envelope() {
    let source = Scratch::new();
    let spool = Scratch::new();
    let size = 65 * 1024 * 1024 + 1;
    File::create(source.0.join("large"))
        .unwrap()
        .set_len(size)
        .unwrap();
    let mut output = File::create(spool.0.join("wire")).unwrap();
    export(
        ExportRequest {
            root: source.path(),
            paths: vec!["large".into()],
            max_bytes: u64::MAX,
            exclude: Vec::new(),
        },
        &mut output,
    )
    .unwrap();
    drop(output);
    let mut input = File::open(spool.0.join("wire")).unwrap();
    let mut bytes = 0u64;
    loop {
        let frame = task_protocol::read_frame(&mut input).unwrap();
        match frame.kind {
            FrameKind::TransferData => {
                assert!(frame.payload.len() <= task_protocol::MAX_FRAME_BYTES);
                bytes += frame.payload.len() as u64;
            }
            FrameKind::TransferComplete => break,
            FrameKind::TransferManifest => assert_eq!(
                task_protocol::decode_members(&frame.payload).unwrap()[0].length,
                size
            ),
            _ => panic!("unexpected frame"),
        }
    }
    assert_eq!(bytes, size);
}

#[test]
fn symlink_export_payloads_never_grant_install_authority() {
    let source = Scratch::new();
    let target = Scratch::new();
    fs::create_dir(source.0.join("tree")).unwrap();
    fs::write(source.0.join("tree/data"), b"contents").unwrap();
    symlink("data", source.0.join("tree/link")).unwrap();
    symlink("missing", source.0.join("tree/dangling")).unwrap();
    let mut output = Vec::new();
    export(
        ExportRequest {
            root: source.path(),
            paths: vec!["tree".into()],
            max_bytes: 1024,
            exclude: vec![],
        },
        &mut output,
    )
    .unwrap();
    let mut members = Vec::new();
    let mut payload = Vec::new();
    let mut validator = task_protocol::SessionValidator::export();
    for frame in frames(output) {
        match validator.accept(frame).unwrap() {
            task_protocol::SessionEvent::Members(chunk) => members.extend(chunk),
            task_protocol::SessionEvent::TransferData(bytes) => payload.extend(bytes),
            _ => {}
        }
    }
    assert!(validator.is_terminal());
    assert_eq!(
        members
            .iter()
            .filter(|member| member.kind == MemberKind::Symlink)
            .count(),
        2
    );
    assert!(install(target.request(members), &mut input(&payload, true)).is_err());
    assert_eq!(fs::read_dir(&target.0).unwrap().count(), 0);
    assert_eq!(
        fs::read_link(source.0.join("tree/link")).unwrap(),
        Path::new("data")
    );
    assert_eq!(
        fs::read_link(source.0.join("tree/dangling")).unwrap(),
        Path::new("missing")
    );
    assert_eq!(fs::read(source.0.join("tree/data")).unwrap(), b"contents");
}

#[test]
fn bad_digest_truncation_extra_bytes_or_missing_end_never_replace_file() {
    let scratch = Scratch::new();
    fs::write(scratch.0.join("file"), b"original").unwrap();
    let request = scratch.request(vec![member("file", b"new")]);
    for mut bytes in [
        input(b"bad", true),
        input(b"ne", true),
        input(b"new-extra", true),
        input(b"new", false),
    ] {
        assert!(install(request.clone(), &mut bytes).is_err());
        assert_eq!(fs::read(scratch.0.join("file")).unwrap(), b"original");
        assert_eq!(fs::read_dir(&scratch.0).unwrap().count(), 1);
    }
}

#[test]
fn missing_selection_is_empty_links_export_but_install_and_special_files_fail() {
    let scratch = Scratch::new();
    let mut output = Vec::new();
    export(
        ExportRequest {
            exclude: Vec::new(),
            root: scratch.path(),
            paths: vec!["missing/deep".into()],
            max_bytes: 10,
        },
        &mut output,
    )
    .unwrap();
    let response = frames(output);
    assert_eq!(response.len(), 2);
    assert_eq!(
        task_protocol::decode_members(&response[0].payload).unwrap(),
        vec![]
    );
    assert_eq!(response[1].kind, FrameKind::TransferComplete);
    symlink("/etc/passwd", scratch.0.join("link")).unwrap();
    let mut output = Vec::new();
    export(
        ExportRequest {
            root: scratch.path(),
            paths: vec!["link".into()],
            max_bytes: 100_000,
            exclude: Vec::new(),
        },
        &mut output,
    )
    .unwrap();
    let response = frames(output);
    let links = task_protocol::decode_members(&response[0].payload).unwrap();
    assert_eq!(links.len(), 1);
    assert_eq!(links[0].kind, MemberKind::Symlink);
    assert_eq!(links[0].length, b"/etc/passwd".len() as u64);
    assert_eq!(links[0].sha256, member("link", b"/etc/passwd").sha256);
    assert_eq!(response[1].payload, b"/etc/passwd");
    assert_eq!(response[2].kind, FrameKind::TransferComplete);
    assert!(install(scratch.request(links), &mut input(b"/etc/passwd", true)).is_err());
    assert!(
        install(
            scratch.request(vec![member("link", b"no")]),
            &mut input(b"no", true)
        )
        .is_err()
    );
    symlink("/tmp", scratch.0.join("parent")).unwrap();
    assert!(
        install(
            scratch.request(vec![member("parent/escape", b"no")]),
            &mut input(b"no", true)
        )
        .is_err()
    );
    assert!(
        export(
            ExportRequest {
                exclude: Vec::new(),
                root: "/dev".into(),
                paths: vec!["null".into()],
                max_bytes: 100
            },
            &mut Vec::new()
        )
        .is_err()
    );
}

#[test]
fn tree_exports_preserve_dangling_non_utf8_and_directory_links_without_following() {
    use std::os::unix::ffi::OsStrExt;
    let scratch = Scratch::new();
    fs::create_dir(scratch.0.join("tree")).unwrap();
    let targets: &[(&str, &[u8])] = &[
        ("absolute", b"/etc/passwd"),
        ("dangling", b"missing"),
        ("directory", b".."),
        ("non-utf8", b"raw-\xff"),
    ];
    let total: u64 = targets.iter().map(|(_, target)| target.len() as u64).sum();
    for (path, target) in targets {
        symlink(
            std::ffi::OsStr::from_bytes(target),
            scratch.0.join("tree").join(path),
        )
        .unwrap();
    }
    let request = ExportRequest {
        root: scratch.path(),
        paths: vec!["tree".into()],
        max_bytes: total,
        exclude: Vec::new(),
    };
    let mut output = Vec::new();
    export(request.clone(), &mut output).unwrap();
    let mut validator = task_protocol::SessionValidator::export();
    let mut declared = Vec::new();
    let mut data = Vec::new();
    for frame in frames(output) {
        match validator.accept(frame).unwrap() {
            task_protocol::SessionEvent::Members(members) => declared.extend(members),
            task_protocol::SessionEvent::TransferData(bytes) => data.extend(bytes),
            task_protocol::SessionEvent::TransferComplete => {}
            _ => panic!("unexpected response"),
        }
    }
    assert!(validator.is_terminal());
    assert_eq!(declared.len(), targets.len() + 1);
    assert_eq!(declared[0].kind, MemberKind::Dir);
    let mut offset = 0;
    for (item, (path, target)) in declared[1..].iter().zip(targets) {
        assert_eq!(item.path, format!("tree/{path}"));
        assert_eq!(item.kind, MemberKind::Symlink);
        assert_eq!(item.sha256, member(path, target).sha256);
        assert_eq!(item.length, target.len() as u64);
        assert_eq!(&data[offset..offset + target.len()], *target);
        offset += target.len();
    }
    assert_eq!(offset, data.len());
    let mut output = Vec::new();
    assert!(
        export(
            ExportRequest {
                max_bytes: total - 1,
                ..request
            },
            &mut output
        )
        .is_err()
    );
    assert!(output.is_empty());
}

#[test]
fn link_install_refuses_before_creating_root_or_publishing_other_members() {
    let scratch = Scratch::new();
    let mut link = member("link", b"../outside");
    link.kind = MemberKind::Symlink;
    let mut request = scratch.request(vec![member("regular", b"ok"), link]);
    request.root.push_str("/not-created");
    assert!(install(request, &mut input(b"ok../outside", true)).is_err());
    assert!(!scratch.0.join("not-created").exists());
}

#[test]
fn authority_subtrees_are_excluded_but_similarly_named_task_paths_are_preserved() {
    let scratch = Scratch::new();
    fs::create_dir(scratch.0.join(".aiperf-command-authority-source")).unwrap();
    fs::write(
        scratch.0.join(".aiperf-command-authority-source/key"),
        b"private",
    )
    .unwrap();
    fs::write(
        scratch.0.join(".aiperf-command-authority-source-task"),
        b"task",
    )
    .unwrap();
    let mut output = Vec::new();
    export(
        ExportRequest {
            root: scratch.path(),
            paths: vec![],
            max_bytes: 4,
            exclude: Vec::new(),
        },
        &mut output,
    )
    .unwrap();
    let response = frames(output);
    let declared = task_protocol::decode_members(&response[0].payload).unwrap();
    assert_eq!(declared.len(), 1);
    assert_eq!(declared[0].path, ".aiperf-command-authority-source-task");
    assert_eq!(response[1].payload, b"task");
    assert!(
        export(
            ExportRequest {
                root: scratch.path(),
                paths: vec![".aiperf-command-authority-source/key".into()],
                max_bytes: 100,
                exclude: Vec::new(),
            },
            &mut Vec::new()
        )
        .is_err()
    );
    for root in ["/aiperf-command-authority", "/__aiperf_helper"] {
        assert!(reserved_export_path(root, "key"));
        assert!(reserved_export_path("/", &format!("{}/key", &root[1..])));
        assert!(!reserved_export_path(&format!("{root}-task"), "key"));
    }
}

#[test]
fn export_pages_a_directory_larger_than_the_manifest_item_bound() {
    let scratch = Scratch::new();
    fs::create_dir(scratch.0.join("tree")).unwrap();
    let count = task_protocol::MAX_ITEMS + 17;
    for index in 0..count {
        fs::write(scratch.0.join(format!("tree/entry-{index:05}")), b"x").unwrap();
    }
    let wire = scratch.0.join("wire");
    // Keep output outside the selected tree so it never joins its own inventory.
    export(
        ExportRequest {
            root: scratch.path(),
            paths: vec!["tree".into()],
            max_bytes: count as u64,
            exclude: Vec::new(),
        },
        &mut File::create(&wire).unwrap(),
    )
    .unwrap();
    let mut framed = File::open(&wire).unwrap();
    let mut validator = task_protocol::SessionValidator::export();
    let mut manifests = 0;
    let mut members = 0;
    let mut bytes = 0;
    loop {
        let frame = task_protocol::read_frame(&mut framed).unwrap();
        assert!(frame.payload.len() <= task_protocol::MAX_FRAME_BYTES);
        match validator.accept(frame).unwrap() {
            task_protocol::SessionEvent::Members(page) => {
                manifests += 1;
                members += page.len();
            }
            task_protocol::SessionEvent::TransferData(payload) => {
                assert!(payload.iter().all(|byte| *byte == b'x'));
                bytes += payload.len();
            }
            task_protocol::SessionEvent::TransferComplete => break,
            _ => panic!("unexpected export event"),
        }
    }
    assert!(validator.is_terminal());
    assert!(manifests > 1);
    assert_eq!(members, count + 1);
    assert_eq!(bytes, count);
    assert!(
        install(
            scratch.request(
                (0..count)
                    .map(|index| member(&format!("file-{index}"), b"x"))
                    .collect()
            ),
            &mut input(b"", true)
        )
        .is_err(),
        "install request bounds stay independent of export paging"
    );
}

#[test]
fn max_bytes_and_invalid_inventory_fail_before_output_or_mutation() {
    let scratch = Scratch::new();
    fs::write(scratch.0.join("file"), b"12345").unwrap();
    let mut output = Vec::new();
    assert!(
        export(
            ExportRequest {
                exclude: Vec::new(),
                root: scratch.path(),
                paths: vec![],
                max_bytes: 4
            },
            &mut output
        )
        .is_err()
    );
    assert!(output.is_empty());
    for paths in [
        vec![member("../escape", b"x")],
        vec![member("file", b"x"), member("file", b"x")],
        vec![member("file", b"x"), member("file/child", b"x")],
    ] {
        assert!(install(scratch.request(paths), &mut input(b"xx", true)).is_err());
    }
    assert_eq!(fs::read(scratch.0.join("file")).unwrap(), b"12345");
}

/// A deep empty bootstrap tree must fit a fixed descriptor budget, not depth.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "descriptor-bounded skeleton subprocess fixture"]
fn deep_native_skeleton_low_nofile_fixture() {
    let scratch = Scratch::new();
    let mut request = scratch.request(vec![]);
    request.root.push_str("/private");
    let private = prepare_private_root(request.clone(), &mut input(b"", true)).unwrap();
    let mut deepest = PathBuf::from(&request.root).join("sessions");
    for _ in 0..600 {
        deepest.push("d");
    }
    fs::create_dir_all(&deepest).unwrap();
    let mut original = Rlimit { cur: 0, max: 0 };
    // SAFETY: original is a live limit pair; only this isolated child changes it.
    assert_eq!(unsafe { getrlimit(RLIMIT_NOFILE, &mut original) }, 0);
    assert!(original.max >= 96);
    let constrained = Rlimit {
        cur: 96,
        max: original.max,
    };
    // SAFETY: preserve the hard limit; the source harness runs this in a child.
    assert_eq!(unsafe { setrlimit(RLIMIT_NOFILE, &constrained) }, 0);
    let metadata = native_member("sessions", MemberKind::Dir, b"");
    let mut wire = Vec::new();
    native_input(&mut wire, &metadata, b"");
    task_protocol::write_frame(&mut wire, FrameKind::TransferComplete, &[]).unwrap();
    assert!(
        restore_native_stream(
            &private.file,
            request.uid,
            request.gid,
            &mut Cursor::new(wire)
        )
        .unwrap()
    );
    private.check(&private.target).unwrap();
    let mut after = Rlimit { cur: 0, max: 0 };
    // SAFETY: after is writable; observation does not change any limit.
    assert_eq!(unsafe { getrlimit(RLIMIT_NOFILE, &mut after) }, 0);
    assert_eq!(
        after.cur, 96,
        "depth must not be hidden by raising the soft limit"
    );
    assert!(deepest.is_dir());
    // SAFETY: restore the original soft limit before ordinary fixture cleanup.
    assert_eq!(unsafe { setrlimit(RLIMIT_NOFILE, &original) }, 0);
}

#[cfg(target_os = "linux")]
#[test]
fn deep_native_skeleton_walk_is_descriptor_bounded() {
    let thread = std::thread::current();
    let namespace = thread
        .name()
        .unwrap()
        .strip_suffix("deep_native_skeleton_walk_is_descriptor_bounded")
        .unwrap();
    let fixture = format!("{namespace}deep_native_skeleton_low_nofile_fixture");
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &fixture, "--ignored", "--nocapture"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("1 passed; 0 failed;"),
        "{output:?}"
    );
}

/// Low-soft-limit subprocess fixture for the bounded descriptor raise:
/// a 3-member export raises the soft ceiling only to its actual inventory
/// need (64 base + 3 retained), so small transfers run under small hard
/// limits; a 48-file install stages two descriptors per file plus the base
/// set — past a soft 64 — so it completes only when install raises within
/// the hard ceiling, stopping at the declared need; and a hard ceiling below
/// an install's declared need refuses the transfer up front.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "low-soft-limit subprocess fixture"]
fn low_soft_nofile_install_fixture() {
    let mut limit = Rlimit { cur: 0, max: 0 };
    // SAFETY: limit is a live Rlimit; getrlimit only writes it.
    assert_eq!(unsafe { getrlimit(RLIMIT_NOFILE, &mut limit) }, 0);
    assert!(limit.max > 256, "host hard nofile must discriminate");
    let lowered = Rlimit {
        cur: 64,
        max: limit.max,
    };
    // SAFETY: lowered is a live Rlimit within the current hard ceiling.
    assert_eq!(unsafe { setrlimit(RLIMIT_NOFILE, &lowered) }, 0);
    // Small export: the incremental raise stops at the actual retained count.
    let exported = Scratch::new();
    for index in 0..3u8 {
        fs::write(exported.0.join(format!("e{index}")), [index]).unwrap();
    }
    let mut out = Vec::new();
    export(
        ExportRequest {
            exclude: Vec::new(),
            root: exported.path(),
            paths: vec![],
            max_bytes: 64,
        },
        &mut out,
    )
    .unwrap();
    let mut after = Rlimit { cur: 0, max: 0 };
    // SAFETY: after is a live Rlimit; getrlimit only writes it.
    assert_eq!(unsafe { getrlimit(RLIMIT_NOFILE, &mut after) }, 0);
    assert_eq!(
        (after.cur, after.max),
        (67, limit.max),
        "export raise must stop at the actual inventory need: soft={} hard={}",
        after.cur,
        after.max
    );
    // Declared install: two descriptors per staged file plus the base set.
    let scratch = Scratch::new();
    let data: Vec<u8> = (0..48u8).collect();
    let members: Vec<_> = (0..48usize)
        .map(|index| member(&format!("f{index:02}"), &data[index..index + 1]))
        .collect();
    let request = scratch.request(members);
    let needed = install_descriptors(&request);
    assert!(
        needed > 67 && needed <= 256,
        "fixture bound must discriminate: {needed}"
    );
    install(request, &mut input(&data, true)).unwrap();
    // SAFETY: after is a live Rlimit; getrlimit only writes it.
    assert_eq!(unsafe { getrlimit(RLIMIT_NOFILE, &mut after) }, 0);
    assert_eq!(
        (after.cur, after.max),
        (needed, limit.max),
        "soft raise must stop at the bounded need within the hard ceiling"
    );
    for (index, byte) in data.iter().enumerate() {
        assert_eq!(
            fs::read(scratch.0.join(format!("f{index:02}"))).unwrap(),
            [*byte]
        );
    }
    // A hard ceiling below a declared need refuses up front (the kernel clamps
    // the soft limit when the hard limit is lowered past it).
    let capped = Rlimit { cur: 100, max: 100 };
    // SAFETY: capped is a live Rlimit; lowering the hard ceiling is allowed.
    assert_eq!(unsafe { setrlimit(RLIMIT_NOFILE, &capped) }, 0);
    let oversized: Vec<_> = (0..100usize)
        .map(|index| member(&format!("g{index:03}"), b"x"))
        .collect();
    assert!(install(scratch.request(oversized), &mut input(b"x", true)).is_err());
}

/// The bounded raise runs in a child so a regression can neither strand this
/// multithreaded harness at a low soft limit nor hide behind a high default.
#[cfg(target_os = "linux")]
#[test]
fn low_soft_nofile_install_raises_within_hard_ceiling() {
    // Standalone helper and runtime harnesses include this test under different modules.
    let thread = std::thread::current();
    let namespace = thread
        .name()
        .unwrap()
        .strip_suffix("low_soft_nofile_install_raises_within_hard_ceiling")
        .unwrap();
    let fixture = format!("{namespace}low_soft_nofile_install_fixture");
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &fixture, "--ignored", "--nocapture"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("1 passed; 0 failed;"),
        "the exact low-limit fixture must execute: {output:?}"
    );
}

#[test]
fn install_applies_explicit_owner_to_new_roots_directories_and_files() {
    let scratch = Scratch::new();
    let original = fs::metadata(&scratch.0).unwrap();
    let mut request = scratch.request(vec![
        member("implicit/file", b"data"),
        TransferMember {
            path: "explicit".into(),
            kind: MemberKind::Dir,
            mode: 0o2750,
            length: 0,
            sha256: [0; 32],
        },
    ]);
    request.root = format!("{}/new-root", scratch.path());
    request.uid = if original.uid() == 0 { 12345 } else { 0 };
    request.gid = if original.uid() == 0 { 23456 } else { 0 };
    let result = install(request.clone(), &mut input(b"data", true));
    if original.uid() != 0 {
        assert!(
            result.is_err(),
            "unprivileged owner change must not silently succeed"
        );
        return;
    }
    result.unwrap();
    for relative in [
        "new-root",
        "new-root/implicit",
        "new-root/implicit/file",
        "new-root/explicit",
    ] {
        let actual = fs::metadata(scratch.0.join(relative)).unwrap();
        assert_eq!((actual.uid(), actual.gid()), (request.uid, request.gid));
    }
    assert_eq!(
        fs::metadata(scratch.0.join("new-root/explicit"))
            .unwrap()
            .mode()
            & 0o7777,
        0o2750
    );
    let untouched = fs::metadata(&scratch.0).unwrap();
    assert_eq!(
        (untouched.uid(), untouched.gid(), untouched.mode()),
        (original.uid(), original.gid(), original.mode())
    );
}

#[test]
fn named_and_numeric_users_resolve_actual_groups_without_root_fallback() {
    let passwd = "root:x:0:0::/root:/bin/sh\nagent:x:123:456::/home/agent:/bin/bash\n";
    let group = "root:x:0:\nprimary:x:456:agent\nextra:x:789:agent\nother:x:987:else\n";
    // Implicit group: include membership (Docker Sgids) and the daemon's
    // primary-gid prepend, deduplicated by the canonical wire set.
    for spec in ["agent", "123"] {
        let user = resolve_databases(spec, passwd, group).unwrap();
        assert_eq!((user.uid, user.gid), (123, 456));
        assert_eq!(user.groups, vec![456, 789]);
        assert_eq!(user.home, "/home/agent");
    }
    // Explicit user:group: Docker grants no membership-derived supplementary
    // groups; the set is exactly the resolved primary gid.
    for spec in ["agent:primary", "123:456"] {
        let user = resolve_databases(spec, passwd, group).unwrap();
        assert_eq!((user.uid, user.gid), (123, 456));
        assert_eq!(user.groups, vec![456]);
    }
    let user = resolve_databases("agent:extra", passwd, group).unwrap();
    assert_eq!(user.gid, 789);
    assert_eq!(user.groups, vec![789]);
    for spec in ["missing", "agent:missing", "agent:", "agent:1:2"] {
        assert!(resolve_databases(spec, passwd, group).is_err());
    }
    // A numeric spec outside Docker's accepted range refuses, never resolves.
    assert!(resolve_databases("3000000000", passwd, group).is_err());
    assert!(resolve_databases("agent", "agent:x:123:456::relative:/bin/sh", group).is_err());
    assert!(resolve_databases("agent", passwd, "bad entry").is_err());
}

/// Docker's default identity for a numeric USER with no passwd row (moby
/// GetExecUser with nil defaults, plus the daemon's AdditionalGids primary
/// prepend): the numeric uid, gid 0, the primary gid as the only
/// supplementary group, and the Linux default home/shell. Same-uid aliases
/// resolve by exact name or by first row in file order, never ambiguous.
#[test]
fn numeric_user_without_passwd_row_uses_docker_defaults() {
    let passwd = "root:x:0:0::/root:/bin/sh\ntoor:x:0:0::/root:/bin/bash\nblank:x:60:61:::\n";
    let group = "root:x:0:\nextra:x:789:toor\n";
    // No row at all: uid from the spec, gid 0, no membership scan; the
    // supplementary set is exactly the primary gid 0.
    for (spec, uid) in [("999", 999), ("424242", 424242)] {
        let user = resolve_databases(spec, passwd, group).unwrap();
        assert_eq!((user.uid, user.gid), (uid, 0));
        assert_eq!(user.groups, vec![0]);
    }
    let user = resolve_databases("999", passwd, group).unwrap();
    assert_eq!(user.uid, 999);
    assert_eq!(user.gid, 0);
    assert_eq!(user.groups, vec![0]);
    assert_eq!((user.home.as_str(), user.shell.as_str()), ("/", "/bin/sh"));
    // Explicit numeric and named groups still resolve for a rowless user; the
    // set is exactly the explicit primary gid.
    let user = resolve_databases("424242:7707", passwd, group).unwrap();
    assert_eq!((user.uid, user.gid), (424242, 7707));
    assert_eq!(user.groups, vec![7707]);
    let user = resolve_databases("424242:extra", passwd, group).unwrap();
    assert_eq!((user.uid, user.gid), (424242, 789));
    assert_eq!(user.groups, vec![789]);
    assert!(resolve_databases("424242:missing", passwd, group).is_err());
    // Same-uid alias: exact name is unambiguous; numeric picks the first row.
    let user = resolve_databases("toor", passwd, group).unwrap();
    assert_eq!(
        (user.uid, user.gid, user.shell.as_str()),
        (0, 0, "/bin/bash")
    );
    // toor is a member of group 789; the primary gid 0 is prepended.
    assert_eq!(user.groups, vec![0, 789]);
    let user = resolve_databases("0", passwd, group).unwrap();
    assert_eq!((user.uid, user.home.as_str()), (0, "/root"));
    assert_eq!(user.groups, vec![0]);
    // Empty home/shell fields take the Linux account defaults, not refusal.
    let user = resolve_databases("blank", passwd, group).unwrap();
    assert_eq!((user.home.as_str(), user.shell.as_str()), ("/", "/bin/sh"));
    // A duplicated NAME resolves two ways and still refuses.
    let dup = "agent:x:123:456::/a:/bin/sh\nagent:x:124:456::/b:/bin/sh\n";
    assert!(resolve_databases("agent", dup, group).is_err());
}

#[test]
fn self_copy_is_atomic_and_wrong_digest_cannot_publish() {
    let scratch = Scratch::new();
    let target = scratch.0.join("helper");
    fs::write(&target, b"old").unwrap();
    assert!(install_self(&target, &"00".repeat(32)).is_err());
    assert_eq!(fs::read(&target).unwrap(), b"old");
    let mut source = File::open("/proc/self/exe").unwrap();
    let length = source.metadata().unwrap().len();
    let digest = hash_file(&mut source, length).unwrap();
    let expected: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
    assert!(install_self(&target, &expected).is_err());
    fs::remove_file(&target).unwrap();
    if static_elf(&mut source).is_err() {
        // Host-linked tests explicitly prove a dynamic helper is refused.
        assert!(install_self(&target, &expected).is_err());
        assert!(!target.exists());
        return;
    }
    install_self(&target, &expected).unwrap();
    let mut copied = File::open(&target).unwrap();
    assert_eq!(hash_file(&mut copied, length).unwrap(), digest);
    assert_eq!(copied.metadata().unwrap().mode() & 0o7777, 0o755);
    assert_eq!(fs::read_dir(&scratch.0).unwrap().count(), 1);
}

#[test]
fn canonical_groups_sort_dedup_keep_primary_and_refuse_overflow() {
    assert_eq!(canonical_groups(vec![]).unwrap(), Vec::<u32>::new());
    // The primary gid stays when the kernel observed it as supplementary;
    // dropping it would change a later setgroups identity.
    assert_eq!(canonical_groups(vec![7]).unwrap(), vec![7]);
    assert_eq!(
        canonical_groups(vec![9, 3, 9, 7, 3]).unwrap(),
        vec![3, 7, 9]
    );
    let overflow: Vec<u32> = (0..=256).map(|group| group + 1000).collect();
    assert!(canonical_groups(overflow).is_err());
}

#[test]
fn current_identity_uses_kernel_ids_and_lookup_metadata_only() {
    let user = current_identity().unwrap();
    // SAFETY: geteuid/getegid/getgroups take no sensitive arguments.
    let uid = unsafe { geteuid() };
    let gid = unsafe { getegid() };
    assert_eq!((user.uid, user.gid), (uid, gid));
    let count = unsafe { getgroups(0, std::ptr::null_mut()) };
    assert!(count >= 0);
    let mut expected = vec![0u32; count as usize];
    // SAFETY: expected is a live buffer of count entries.
    let filled = unsafe { getgroups(count, expected.as_mut_ptr()) };
    assert!(filled >= 0);
    expected.truncate(filled as usize);
    // The oracle is the raw kernel set (primary gid included when present),
    // only sorted and deduplicated — never normalized against the gid.
    expected.sort_unstable();
    expected.dedup();
    assert_eq!(user.groups, expected);
    // Home/shell are the bounded passwd lookup for the observed uid, never
    // any ambient HOME environment value.
    let lookup = resolve(ResolveRequest {
        name: uid.to_string(),
    })
    .unwrap();
    assert_eq!(user.home, lookup.home);
    assert_eq!(user.shell, lookup.shell);
    assert!(user.home.starts_with('/'));
    assert!(user.shell.starts_with('/'));
}
