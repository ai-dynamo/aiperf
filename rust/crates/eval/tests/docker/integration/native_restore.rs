// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Real embedded-helper process transcripts, not source-unit or runtime authority.
//! All member owners are the invoking user; mixed-owner/SDK admission is separate.

use std::{
    fs, io, os::unix::ffi::OsStrExt, os::unix::fs::MetadataExt, path::Path, process::Stdio, rc::Rc,
};

use crate::model::wire::task::protocol::{
    self as wire, ExportRequest, FrameKind, InstallRequest, MemberKind, PrivateArchiveMember,
    TransferMember,
};
use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::clock::timeout_at;
use sha2::{Digest, Sha256};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::{Child, ChildStdin, ChildStdout, Command},
};

use crate::execution::command_authority::BYTES as AUTHORITY_BYTES;
use crate::execution::contracts::execution::AUTHORITY_SOURCE_DIRECTORY;
use aiperf_eval::docker::append_authority_mounts;

struct ProcessSession {
    child: Child,
    input: Option<ChildStdin>,
    output: ChildStdout,
    clock: Rc<dyn Clock>,
    deadline_ns: i64,
    sent: Vec<FrameKind>,
    received: Vec<FrameKind>,
}

async fn read_frame(output: &mut ChildStdout) -> io::Result<Option<wire::Frame>> {
    let mut header = [0; wire::HEADER_BYTES];
    if output.read(&mut header[..1]).await? == 0 {
        return Ok(None);
    }
    output.read_exact(&mut header[1..]).await?;
    let (kind, length) =
        wire::decode_header(header).map_err(|_| io::Error::from(io::ErrorKind::InvalidData))?;
    let mut payload = vec![0; length];
    output.read_exact(&mut payload).await?;
    Ok(Some(wire::Frame { kind, payload }))
}

impl ProcessSession {
    fn new(helper: &Path) -> Self {
        let clock: Rc<dyn Clock> = RealClock::new();
        // One absolute observation bound for this test process, not an Agent
        // allowance, authored lifetime or a per-frame restarted wait.
        let deadline_ns = clock.now_ns().saturating_add(20_000_000_000);
        let mut child = Command::new(helper)
            .arg("framed-v2")
            .env_clear()
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .expect("spawn the actual staged embedded helper");
        Self {
            input: child.stdin.take(),
            output: child.stdout.take().unwrap(),
            child,
            clock,
            deadline_ns,
            sent: vec![],
            received: vec![],
        }
    }

    async fn send(&mut self, kind: FrameKind, payload: &[u8]) {
        let mut frame = Vec::new();
        wire::write_frame(&mut frame, kind, payload).unwrap();
        timeout_at(
            &self.clock,
            self.deadline_ns,
            self.input.as_mut().unwrap().write_all(&frame),
        )
        .await
        .expect("bounded helper input")
        .unwrap();
        self.sent.push(kind);
    }

    async fn next(&mut self) -> Option<wire::Frame> {
        let frame = timeout_at(&self.clock, self.deadline_ns, read_frame(&mut self.output))
            .await
            .expect("bounded helper response")
            .expect("complete protected frame or clean EOF");
        if let Some(frame) = &frame {
            self.received.push(frame.kind);
        }
        frame
    }

    async fn control(&mut self, kind: FrameKind) {
        let frame = self.next().await.expect("explicit helper acknowledgment");
        assert_eq!(frame.kind, kind);
        assert!(frame.payload.is_empty());
    }

    async fn prepare(&mut self, request: &InstallRequest, bytes: &[u8]) {
        self.send(FrameKind::InstallPrivateRoot, &request.encode().unwrap())
            .await;
        for chunk in bytes.chunks(wire::MAX_FRAME_BYTES) {
            self.send(FrameKind::TransferData, chunk).await;
        }
        self.send(FrameKind::TransferComplete, &[]).await;
        self.control(FrameKind::PrivateRootReady).await;
        check_root(request);
    }

    async fn native(&mut self, metadata: &PrivateArchiveMember, bytes: &[u8]) {
        self.send(
            FrameKind::PrivateArchiveManifest,
            &wire::encode_private_archive_members(std::slice::from_ref(metadata)).unwrap(),
        )
        .await;
        for chunk in bytes.chunks(wire::MAX_FRAME_BYTES) {
            self.send(FrameKind::TransferData, chunk).await;
        }
    }

    async fn export(
        &mut self,
        root: &str,
        paths: Vec<String>,
    ) -> (Vec<PrivateArchiveMember>, Vec<u8>) {
        let request = ExportRequest {
            root: root.into(),
            paths,
            max_bytes: u64::MAX,
            exclude: vec![],
        };
        self.send(FrameKind::Export, &request.encode().unwrap())
            .await;
        let omissions = self.next().await.unwrap();
        assert_eq!(omissions.kind, FrameKind::PrivateArchiveOmissions);
        assert!(
            wire::decode_private_archive_omissions(&omissions.payload)
                .unwrap()
                .is_empty()
        );
        let mut members = Vec::new();
        let mut bytes = Vec::new();
        let mut has_manifest = false;
        let mut has_data = false;
        loop {
            let frame = self.next().await.unwrap();
            match frame.kind {
                FrameKind::PrivateArchiveManifest if !has_data => {
                    members.extend(wire::decode_private_archive_members(&frame.payload).unwrap());
                    has_manifest = true;
                }
                FrameKind::TransferData if has_manifest && !frame.payload.is_empty() => {
                    has_data = true;
                    bytes.extend(frame.payload);
                }
                FrameKind::TransferComplete if has_manifest => {
                    assert!(frame.payload.is_empty());
                    break;
                }
                kind => panic!("unexpected native export frame {kind:?}"),
            }
        }
        let inventory: Vec<_> = members
            .iter()
            .map(|metadata: &PrivateArchiveMember| metadata.member.clone())
            .collect();
        wire::validate_members(&inventory).unwrap();
        let expected = members
            .iter()
            .try_fold(0u64, |sum, metadata| {
                sum.checked_add(metadata.member.length)
            })
            .unwrap();
        assert_eq!(bytes.len() as u64, expected);
        let mut offset = 0;
        for metadata in &members {
            let end = offset + usize::try_from(metadata.member.length).unwrap();
            if metadata.member.kind != MemberKind::Dir {
                assert_eq!(
                    <[u8; 32]>::from(Sha256::digest(&bytes[offset..end])),
                    metadata.member.sha256
                );
            }
            offset = end;
        }
        (members, bytes)
    }

    async fn retire(mut self, request: &InstallRequest, scenario: &str) {
        check_root(request);
        self.send(FrameKind::RetirePrivateRoot, &[]).await;
        self.control(FrameKind::TransferComplete).await;
        drop(self.input.take());
        assert!(
            self.next().await.is_none(),
            "no trailing or truncated frame after retirement"
        );
        let status = timeout_at(&self.clock, self.deadline_ns, self.child.wait())
            .await
            .expect("bounded helper completion")
            .unwrap();
        let mut stderr = Vec::new();
        let mut diagnostics = self.child.stderr.take().unwrap();
        timeout_at(
            &self.clock,
            self.deadline_ns,
            diagnostics.read_to_end(&mut stderr),
        )
        .await
        .expect("bounded helper diagnostics")
        .unwrap();
        assert!(
            status.success(),
            "helper status {status}: {}",
            String::from_utf8_lossy(&stderr)
        );
        assert!(stderr.is_empty());
        assert!(
            !Path::new(&request.root).exists(),
            "acknowledgment must follow full original-root retirement"
        );
        eprintln!(
            "native-static-process scenario={scenario} sent={:?} received={:?} status={status}",
            self.sent, self.received
        );
    }
}

fn check_root(request: &InstallRequest) {
    let actual = fs::symlink_metadata(&request.root).unwrap();
    assert!(actual.is_dir() && !actual.file_type().is_symlink());
    assert_eq!(
        (actual.uid(), actual.gid(), actual.mode() & 0o7777),
        (request.uid, request.gid, 0o700)
    );
}

fn file(path: &str, bytes: &[u8]) -> TransferMember {
    TransferMember {
        path: path.into(),
        kind: MemberKind::File,
        mode: 0o600,
        length: bytes.len() as u64,
        sha256: Sha256::digest(bytes).into(),
    }
}

fn native(
    request: &InstallRequest,
    path: &str,
    kind: MemberKind,
    bytes: &[u8],
) -> PrivateArchiveMember {
    let mut member = file(path, bytes);
    member.kind = kind;
    member.mode = if kind == MemberKind::Symlink {
        0o777
    } else {
        0o750
    };
    if kind == MemberKind::Dir {
        member.sha256 = [0; 32];
    }
    PrivateArchiveMember {
        member,
        uid: request.uid,
        gid: request.gid,
        modified_seconds: -5,
        modified_nanoseconds: 123_456_789,
    }
}

fn request(workspace: &Path, leaf: &str, members: Vec<TransferMember>) -> InstallRequest {
    let owner = fs::metadata(workspace).unwrap();
    InstallRequest {
        root: workspace.join(leaf).to_str().unwrap().into(),
        uid: owner.uid(),
        gid: owner.gid(),
        members,
        replace_directories: vec![],
    }
}

#[tokio::test(flavor = "current_thread")]
async fn embedded_static_helper_restores_exports_and_retires_with_refusal_and_stop() {
    if let Some(output) = aiperf_test_support::isolation::captured_child_output(
        concat!(
            module_path!(),
            "::",
            stringify!(embedded_static_helper_restores_exports_and_retires_with_refusal_and_stop)
        ),
        &[],
    ) {
        print!("{}", String::from_utf8_lossy(&output.stdout));
        eprint!("{}", String::from_utf8_lossy(&output.stderr));
        return;
    }
    assert!(
        !AUTHORITY_BYTES.is_empty(),
        "actual embedded static helper is required; no skipped proof"
    );
    // build.rs already validates static ELF/no PT_INTERP before embedding. Use
    // the production materializer and exact readback, never a source-test binary
    // or an AIPERF_TEST_HELPER/executable override.
    assert!(AUTHORITY_BYTES.starts_with(b"\x7fELF"));
    let staging = tempfile::tempdir().unwrap();
    let workspace = fs::canonicalize(staging.path()).unwrap();
    append_authority_mounts(&mut Vec::new(), &workspace, None).unwrap();
    let helper = workspace
        .join(AUTHORITY_SOURCE_DIRECTORY)
        .join("command-authority");
    let embedded = fs::read(&helper).unwrap();
    assert_eq!(embedded, AUTHORITY_BYTES);
    eprintln!(
        "native-static-process helper_sha256={:x} bytes={} owner={}:{}",
        Sha256::digest(&embedded),
        embedded.len(),
        fs::metadata(&workspace).unwrap().uid(),
        fs::metadata(&workspace).unwrap().gid()
    );

    let credential = b"private-credential";
    let mut roundtrip = request(
        &workspace,
        "roundtrip",
        vec![file("secrets/auth", credential)],
    );
    roundtrip.members.push(TransferMember {
        path: "sessions".into(),
        kind: MemberKind::Dir,
        mode: 0o755,
        length: 0,
        sha256: [0; 32],
    });
    let mut session = ProcessSession::new(&helper);
    session.prepare(&roundtrip, credential).await;
    let mut raw = vec![b'R'; wire::MAX_FRAME_BYTES * 2 + 7];
    raw[0] = 0;
    *raw.last_mut().unwrap() = 255;
    let link = b"../secrets/auth-\xff";
    let expected = vec![
        native(&roundtrip, "sessions", MemberKind::Dir, b""),
        native(&roundtrip, "sessions/history", MemberKind::File, &raw),
        native(&roundtrip, "sessions/link", MemberKind::Symlink, link),
    ];
    session.send(FrameKind::RestorePrivateRoot, &[]).await;
    session.native(&expected[0], b"").await;
    session.native(&expected[1], &raw).await;
    session.native(&expected[2], link).await;
    session.send(FrameKind::TransferComplete, &[]).await;
    session.control(FrameKind::TransferComplete).await;
    check_root(&roundtrip);
    assert_eq!(
        fs::read(Path::new(&roundtrip.root).join("secrets/auth")).unwrap(),
        credential
    );
    for metadata in &expected {
        let actual =
            fs::symlink_metadata(Path::new(&roundtrip.root).join(&metadata.member.path)).unwrap();
        assert!(match metadata.member.kind {
            MemberKind::Dir => actual.is_dir(),
            MemberKind::File => actual.is_file(),
            MemberKind::Symlink => actual.file_type().is_symlink(),
        });
        assert_eq!(
            (actual.uid(), actual.gid(), actual.mode() & 0o7777),
            (metadata.uid, metadata.gid, metadata.member.mode)
        );
        assert_eq!(
            (actual.mtime(), actual.mtime_nsec()),
            (
                metadata.modified_seconds,
                i64::from(metadata.modified_nanoseconds)
            )
        );
    }
    assert_eq!(
        fs::read_link(Path::new(&roundtrip.root).join("sessions/link"))
            .unwrap()
            .as_os_str()
            .as_bytes(),
        link
    );
    assert_eq!(
        fs::read(Path::new(&roundtrip.root).join("sessions/history")).unwrap(),
        raw
    );
    let (actual, bytes) = session
        .export(&roundtrip.root, vec!["sessions".into()])
        .await;
    assert_eq!(actual, expected);
    raw.extend_from_slice(link);
    assert_eq!(bytes, raw);
    session.retire(&roundtrip, "roundtrip").await;

    let refusal = request(
        &workspace,
        "refusal",
        vec![file("sessions/history", b"keep")],
    );
    let mut session = ProcessSession::new(&helper);
    session.prepare(&refusal, b"keep").await;
    let before = fs::symlink_metadata(Path::new(&refusal.root).join("sessions/history")).unwrap();
    session.send(FrameKind::RestorePrivateRoot, &[]).await;
    session
        .native(
            &native(&refusal, "sessions/history", MemberKind::File, b"replace"),
            b"replace",
        )
        .await;
    session.send(FrameKind::TransferComplete, &[]).await;
    session.control(FrameKind::Failed).await;
    check_root(&refusal);
    let (members, bytes) = session
        .export(&refusal.root, vec!["sessions/history".into()])
        .await;
    assert_eq!(bytes, b"keep");
    assert_eq!(members.len(), 1);
    assert_eq!(members[0].member, file("sessions/history", b"keep"));
    assert_eq!(
        fs::read(Path::new(&refusal.root).join("sessions/history")).unwrap(),
        b"keep"
    );
    assert_eq!(
        (
            members[0].uid,
            members[0].gid,
            members[0].member.mode,
            members[0].modified_seconds,
            i64::from(members[0].modified_nanoseconds)
        ),
        (
            before.uid(),
            before.gid(),
            before.mode() & 0o7777,
            before.mtime(),
            before.mtime_nsec()
        )
    );
    session.retire(&refusal, "refusal").await;

    let stop = request(&workspace, "stop", vec![]);
    let mut session = ProcessSession::new(&helper);
    session.prepare(&stop, b"").await;
    session.send(FrameKind::RestorePrivateRoot, &[]).await;
    let partial = native(&stop, "sessions/partial", MemberKind::File, b"abcdef");
    session.native(&partial, b"abc").await;
    session.send(FrameKind::Stop, &[]).await;
    session.control(FrameKind::Failed).await;
    check_root(&stop);
    assert!(!Path::new(&stop.root).join("sessions/partial").exists());
    let (members, bytes) = session.export(&stop.root, vec!["sessions".into()]).await;
    assert!(bytes.is_empty());
    assert_eq!(members.len(), 1);
    assert_eq!(members[0].member.path, "sessions");
    assert_eq!(members[0].member.kind, MemberKind::Dir);
    session.retire(&stop, "stop").await;
}
