// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Scripted final-view transfer effects, never extraction into the host filesystem.

use super::*;
use crate::execution::contracts::execution::DockerExecOutput;
use crate::model::wire::task::protocol::{CommandPurpose, CommandRequest};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    io::{Read, Seek, SeekFrom},
    path::{Component, Path, PathBuf},
};

pub(super) const HELPER: &str = "/fake-command-authority";

pub(super) fn is_request(request: &CommandRequest) -> bool {
    request.purpose == CommandPurpose::Harness
        && request.argv.first().is_some_and(|value| value == HELPER)
        && request
            .argv
            .get(1)
            .is_some_and(|value| value == "artifact-restore-v1")
}

fn normalized(path: &Path) -> Result<PathBuf, TaskRuntimeError> {
    let mut result = PathBuf::from("/");
    for part in path.components() {
        match part {
            Component::RootDir | Component::CurDir => {}
            Component::Normal(name) => result.push(name),
            _ => return Err(TaskRuntimeError::Unsupported),
        }
    }
    Ok(result)
}

#[derive(Clone)]
enum Entry {
    Directory,
    File(Vec<u8>),
    Symlink(Vec<u8>),
}

fn decode(
    request: &CommandRequest,
    spool: &tempfile::NamedTempFile,
) -> Result<(PathBuf, bool, BTreeMap<PathBuf, Entry>), TaskRuntimeError> {
    let [
        _,
        mode,
        source,
        kind,
        basename,
        digest,
        length,
        flag,
        protected,
    ] = request.argv.as_slice()
    else {
        return Err(TaskRuntimeError::Protocol);
    };
    if flag != "--leaf" || protected != HELPER {
        return Err(TaskRuntimeError::Protocol);
    }
    if !is_request(request)
        || mode != "artifact-restore-v1"
        || !matches!(kind.as_str(), "file" | "directory")
        || basename.is_empty()
        || basename.contains(['/', '\0'])
    {
        return Err(TaskRuntimeError::Protocol);
    }
    let expected: u64 = length.parse().map_err(|_| TaskRuntimeError::Protocol)?;
    let mut reader = spool.reopen().map_err(|_| TaskRuntimeError::Transport)?;
    if reader
        .metadata()
        .map_err(|_| TaskRuntimeError::Transport)?
        .len()
        != expected
    {
        return Err(TaskRuntimeError::Protocol);
    }
    let mut hash = Sha256::new();
    let mut measured = 0_u64;
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let count = reader
            .read(&mut buffer)
            .map_err(|_| TaskRuntimeError::Transport)?;
        if count == 0 {
            break;
        }
        measured = measured
            .checked_add(count as u64)
            .ok_or(TaskRuntimeError::Protocol)?;
        hash.update(&buffer[..count]);
    }
    if measured != expected || format!("{:x}", hash.finalize()) != *digest {
        return Err(TaskRuntimeError::Protocol);
    }
    reader
        .seek(SeekFrom::Start(0))
        .map_err(|_| TaskRuntimeError::Transport)?;
    let source = if Path::new(source).is_absolute() {
        normalized(Path::new(source))?
    } else {
        normalized(&Path::new(&request.cwd).join(source))?
    };
    let mut archive = tar::Archive::new(reader);
    let mut entries = BTreeMap::new();
    for member in archive.entries().map_err(|_| TaskRuntimeError::Protocol)? {
        let mut member = member.map_err(|_| TaskRuntimeError::Protocol)?;
        let path = normalized(&member.path().map_err(|_| TaskRuntimeError::Protocol)?)?;
        if !path.starts_with(&source) || path.to_str().is_none() || path == Path::new(HELPER) {
            return Err(TaskRuntimeError::Unsupported);
        }
        let entry = if member.header().entry_type().is_dir() {
            Entry::Directory
        } else if member.header().entry_type().is_file() {
            let mut bytes = Vec::new();
            std::io::copy(&mut member, &mut bytes).map_err(|_| TaskRuntimeError::Protocol)?;
            Entry::File(bytes)
        } else if member.header().entry_type().is_symlink() {
            Entry::Symlink(
                member
                    .link_name_bytes()
                    .ok_or(TaskRuntimeError::Protocol)?
                    .into_owned(),
            )
        } else if member.header().entry_type().is_hard_link() {
            let link = member
                .link_name()
                .map_err(|_| TaskRuntimeError::Protocol)?
                .ok_or(TaskRuntimeError::Protocol)?;
            let target = normalized(&link)?;
            match entries.get(&target) {
                Some(Entry::File(bytes)) => Entry::File(bytes.clone()),
                _ => return Err(TaskRuntimeError::Unsupported),
            }
        } else {
            return Err(TaskRuntimeError::Unsupported);
        };
        if entries.insert(path, entry).is_some() {
            return Err(TaskRuntimeError::Protocol);
        }
    }
    let mut remaining = archive.into_inner();
    loop {
        let count = remaining
            .read(&mut buffer)
            .map_err(|_| TaskRuntimeError::Transport)?;
        if count == 0 {
            break;
        }
        if buffer[..count].iter().any(|byte| *byte != 0) {
            return Err(TaskRuntimeError::Protocol);
        }
    }
    let root = entries.get(&source).ok_or(TaskRuntimeError::Protocol)?;
    if matches!(root, Entry::Directory) != (kind == "directory") {
        return Err(TaskRuntimeError::Protocol);
    }
    Ok((source, kind == "directory", entries))
}

pub(super) fn restore(
    state: &FakeContainerState,
    target: &OwnedTaskIdentity,
    request: &CommandRequest,
    spool: &tempfile::NamedTempFile,
) -> Result<DockerExecOutput, TaskRuntimeError> {
    let (source, directory, entries) = decode(request, spool)?;
    let mut inner = state.lock();
    let container = inner
        .containers
        .get_mut(&target.resource)
        .ok_or(TaskRuntimeError::Identity)?;
    if target.generation != target.task_id {
        return Err(TaskRuntimeError::Identity);
    }
    // The fake keeps link targets as data and refuses traversal it cannot model;
    // only the real helper tests establish link-inode or mount-boundary behavior.
    if container
        .artifact_links
        .keys()
        .any(|path| source.starts_with(path))
    {
        return Err(TaskRuntimeError::Unsupported);
    }
    let destination = if !directory
        && (container
            .artifact_directories
            .contains(source.to_str().ok_or(TaskRuntimeError::Unsupported)?)
            || container
                .files
                .keys()
                .any(|path| Path::new(path) != source && Path::new(path).starts_with(&source)))
    {
        source.join(&request.argv[4])
    } else {
        source.clone()
    };
    if directory {
        let keep = |path: &String| !Path::new(path).starts_with(&source);
        container.files.retain(|path, _| keep(path));
        container.binary_files.retain(|path, _| keep(path));
        container.artifact_links.retain(|path, _| keep(path));
        container.artifact_directories.retain(keep);
    }
    for (path, entry) in entries {
        let suffix = path
            .strip_prefix(&source)
            .map_err(|_| TaskRuntimeError::Protocol)?;
        let path = if suffix.as_os_str().is_empty() {
            destination.clone()
        } else {
            destination.join(suffix)
        };
        let path = path
            .to_str()
            .ok_or(TaskRuntimeError::Unsupported)?
            .to_owned();
        container.files.remove(&path);
        container.binary_files.remove(&path);
        container.artifact_links.remove(&path);
        container.artifact_directories.remove(&path);
        match entry {
            Entry::Directory => {
                container.artifact_directories.insert(path);
            }
            Entry::Symlink(target) => {
                container.artifact_links.insert(path, target);
            }
            Entry::File(bytes) => {
                if let Ok(text) = std::str::from_utf8(&bytes) {
                    container.files.insert(path.clone(), text.to_owned());
                }
                container.binary_files.insert(path, bytes);
            }
        }
    }
    Ok(DockerExecOutput::new(
        0,
        b"artifact-restore-v1 0 0 0\n".to_vec(),
        Vec::new(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn fixture() -> (CommandRequest, tempfile::NamedTempFile) {
        let mut spool = tempfile::NamedTempFile::new().unwrap();
        {
            let mut tar = tar::Builder::new(spool.as_file_mut());
            for (path, kind, data, link) in [
                ("work", tar::EntryType::Directory, &b""[..], None),
                ("work/data", tar::EntryType::Regular, &b"payload"[..], None),
                (
                    "work/link",
                    tar::EntryType::Symlink,
                    &b""[..],
                    Some("/outside/canary"),
                ),
                (
                    "work/alias",
                    tar::EntryType::Link,
                    &b""[..],
                    Some("work/data"),
                ),
            ] {
                let mut header = tar::Header::new_gnu();
                header.set_entry_type(kind);
                header.set_mode(0o755);
                header.set_size(data.len() as u64);
                if let Some(link) = link {
                    header.set_link_name(link).unwrap();
                }
                header.set_cksum();
                tar.append_data(&mut header, path, data).unwrap();
            }
            tar.finish().unwrap();
        }
        spool.flush().unwrap();
        let mut reader = spool.reopen().unwrap();
        let mut digest = Sha256::new();
        let mut buffer = [0_u8; 4096];
        loop {
            let count = reader.read(&mut buffer).unwrap();
            if count == 0 {
                break;
            }
            digest.update(&buffer[..count]);
        }
        let request = CommandRequest {
            task: "fixture".into(),
            command: "restore".into(),
            purpose: CommandPurpose::Harness,
            argv: vec![
                HELPER.into(),
                "artifact-restore-v1".into(),
                "/work".into(),
                "directory".into(),
                "work".into(),
                format!("{:x}", digest.finalize()),
                spool.as_file().metadata().unwrap().len().to_string(),
                "--leaf".into(),
                HELPER.into(),
            ],
            cwd: "/".into(),
            environment: BTreeMap::new(),
            uid: 0,
            gid: 0,
            groups: Vec::new(),
        };
        (request, spool)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn framed_restore_applies_the_complete_stream_only_after_eof_and_not_after_stop() {
        use crate::model::wire::task::protocol::FrameKind;
        use crate::runs::trial::fake::{FakeContainer, FakeScript};
        for stop in [false, true] {
            let (request, spool) = fixture();
            let state = FakeContainerState::new(FakeScript::default());
            let target = OwnedTaskIdentity {
                task_id: "fixture".into(),
                backend: "fake".into(),
                site: "test".into(),
                resource: "fake-fixture".into(),
                generation: "fixture".into(),
                container_generation: None,
                container: "main".into(),
                image: "fixture".into(),
            };
            state.lock().containers.insert(
                target.resource.clone(),
                FakeContainer {
                    task: "fixture".into(),
                    files: BTreeMap::from([("/work/stale".into(), "old".into())]),
                    ..Default::default()
                },
            );
            let (client, helper) = tokio::io::duplex(4096);
            let drive = async {
                let (mut input, mut output) = tokio::io::split(client);
                super::super::write(&mut output, FrameKind::Start, &request.encode().unwrap())
                    .await
                    .unwrap();
                assert_eq!(
                    super::super::read(&mut input).await.unwrap().kind,
                    FrameKind::Started
                );
                let mut reader = spool.reopen().unwrap();
                let mut chunk = [0_u8; 37];
                loop {
                    let count = reader.read(&mut chunk).unwrap();
                    if count == 0 {
                        break;
                    }
                    super::super::write(&mut output, FrameKind::Stdin, &chunk[..count])
                        .await
                        .unwrap();
                }
                assert_eq!(
                    state.lock().containers[&target.resource].files["/work/stale"],
                    "old"
                );
                super::super::write(
                    &mut output,
                    if stop {
                        FrameKind::Stop
                    } else {
                        FrameKind::StdinEof
                    },
                    &[],
                )
                .await
                .unwrap();
                let result = super::super::read(&mut input).await.unwrap();
                if stop {
                    assert_eq!(result.kind, FrameKind::Settled);
                } else {
                    assert_eq!(result.kind, FrameKind::Stdout);
                    assert_eq!(result.payload, b"artifact-restore-v1 0 0 0\n");
                    assert_eq!(
                        super::super::read(&mut input).await.unwrap().kind,
                        FrameKind::Exited
                    );
                }
            };
            let serve = super::super::serve(
                state.clone(),
                target.clone(),
                std::rc::Rc::new(aiperf_core::clock::SimClock::new()),
                helper,
            );
            let (result, ()) = tokio::join!(serve, drive);
            assert!(result.unwrap().is_success);
            let inner = state.lock();
            let container = &inner.containers[&target.resource];
            if stop {
                assert_eq!(container.files["/work/stale"], "old");
                assert!(!container.binary_files.contains_key("/work/data"));
            } else {
                assert!(!container.files.contains_key("/work/stale"));
                assert_eq!(container.binary_files["/work/data"], b"payload");
                assert_eq!(container.binary_files["/work/alias"], b"payload");
                assert_eq!(container.artifact_links["/work/link"], b"/outside/canary");
            }
        }
    }

    #[test]
    fn final_view_fixture_decodes_regular_directory_and_link_data_without_host_reads() {
        let (request, spool) = fixture();
        assert!(spool.as_file().metadata().unwrap().len() > 512);
        let (_, directory, entries) = decode(&request, &spool).unwrap();
        assert!(directory);
        assert!(matches!(
            entries.get(Path::new("/work")),
            Some(Entry::Directory)
        ));
        assert!(
            matches!(entries.get(Path::new("/work/data")), Some(Entry::File(bytes)) if bytes == b"payload")
        );
        assert!(
            matches!(entries.get(Path::new("/work/alias")), Some(Entry::File(bytes)) if bytes == b"payload")
        );
        assert!(
            matches!(entries.get(Path::new("/work/link")), Some(Entry::Symlink(bytes)) if bytes == b"/outside/canary")
        );
    }

    #[test]
    fn final_view_fixture_requires_the_entire_bound_stream_and_exact_helper_mode() {
        let (request, spool) = fixture();
        let mut bad = request.clone();
        bad.argv[5] = "0".repeat(64);
        assert!(decode(&bad, &spool).is_err());
        let mut bad = request.clone();
        bad.argv[6] = "512".into();
        assert!(decode(&bad, &spool).is_err());
        let mut bad = request.clone();
        bad.argv[1] = "other".into();
        assert!(!is_request(&bad));
        assert!(decode(&bad, &spool).is_err());
        spool.as_file().set_len(512).unwrap();
        assert!(decode(&request, &spool).is_err());
    }

    #[test]
    fn final_view_fixture_refuses_nonzero_trailing_data_even_with_a_rebound_hash() {
        let (mut request, mut spool) = fixture();
        spool.as_file_mut().seek(SeekFrom::End(0)).unwrap();
        spool.write_all(b"not tar padding").unwrap();
        let mut reader = spool.reopen().unwrap();
        let mut hash = Sha256::new();
        let mut buffer = [0_u8; 4096];
        loop {
            let count = reader.read(&mut buffer).unwrap();
            if count == 0 {
                break;
            }
            hash.update(&buffer[..count]);
        }
        request.argv[5] = format!("{:x}", hash.finalize());
        request.argv[6] = spool.as_file().metadata().unwrap().len().to_string();
        assert!(decode(&request, &spool).is_err());
    }
}
