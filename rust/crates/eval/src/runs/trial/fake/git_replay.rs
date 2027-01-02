// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native Git effects over each fake container's actual modeled scope.
//! Only exact owning Harness programs execute; task-authored shell never runs here.

use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, BufRead, Read, Seek, SeekFrom},
    os::unix::{
        ffi::OsStrExt,
        fs::{PermissionsExt, symlink},
    },
    path::{Component, Path},
    process::{Command, Stdio},
};

use crate::execution::contracts::execution::{DockerExecOutput, DockerExecRequest};
use crate::model::wire::execution_error::EvalExecutionError;
use crate::model::wire::fresh_replay::GitObjectFormat;
use crate::model::wire::task::protocol::{CommandPurpose, CommandRequest};
use crate::model::wire::task::runtime::{OwnedTaskIdentity, TaskRuntimeError};

use super::{FakeContainer, FakeContainerState, artifact_collect, process_failure};

pub(super) struct CapturedCommand {
    pub(super) stdout: File,
    pub(super) exit_code: i32,
    pub(super) stderr: Vec<u8>,
}

pub(super) struct GitReplay {
    root: tempfile::TempDir,
    baseline: Option<String>,
}

fn fault(_: impl std::fmt::Display) -> EvalExecutionError {
    process_failure("native Git fixture operation failed")
}

fn environment(command: &mut Command, home: &Path) {
    command
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("HOME", home)
        .env("LC_ALL", "C")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_AUTHOR_DATE", "2000-01-01T00:00:00Z")
        .env("GIT_COMMITTER_DATE", "2000-01-01T00:00:00Z");
}

// New private trees contain no preexisting links. Reject a link/file ancestor
// before any write, and create links last; model paths never become host roots.
fn write_files(
    destination: &Path,
    cwd: &str,
    files: &BTreeMap<String, String>,
    binary: &BTreeMap<String, Vec<u8>>,
    links: &BTreeMap<String, Vec<u8>>,
    modes: &BTreeMap<String, u32>,
) -> Result<(), EvalExecutionError> {
    enum Node<'a> {
        File(&'a [u8]),
        Link(&'a [u8]),
    }
    let scope = artifact_collect::absolute("/", cwd).ok_or_else(|| fault("scope"))?;
    let mut nodes = BTreeMap::new();
    for (path, node) in files
        .iter()
        .map(|(path, bytes)| (path, Node::File(bytes.as_bytes())))
        .chain(binary.iter().map(|(path, bytes)| (path, Node::File(bytes))))
        .chain(links.iter().map(|(path, bytes)| (path, Node::Link(bytes))))
    {
        let absolute = artifact_collect::absolute(cwd, path).ok_or_else(|| fault("path"))?;
        let Ok(relative) = absolute.strip_prefix(&scope) else {
            continue;
        };
        if relative.as_os_str().is_empty() {
            return Err(fault("scope leaf"));
        }
        if relative
            .components()
            .any(|part| matches!(part, Component::Normal(name) if name == ".git"))
        {
            continue;
        }
        if relative
            .components()
            .any(|part| !matches!(part, Component::Normal(_)))
            || nodes.insert(relative.to_owned(), node).is_some()
        {
            return Err(fault("path collision"));
        }
    }
    for path in nodes.keys() {
        let mut parent = path.parent();
        while let Some(path) = parent {
            if nodes.contains_key(path) {
                return Err(fault("non-directory ancestor"));
            }
            parent = path.parent();
        }
    }
    for path in nodes.keys() {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(destination.join(parent)).map_err(fault)?;
        }
    }
    for (path, node) in &nodes {
        if let Node::File(bytes) = node {
            use std::io::Write;
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(destination.join(path))
                .map_err(fault)?;
            file.write_all(bytes).map_err(fault)?;
            let absolute = scope.join(path);
            if let Some(mode) = absolute.to_str().and_then(|path| modes.get(path)) {
                file.set_permissions(std::fs::Permissions::from_mode(*mode & 0o777))
                    .map_err(fault)?;
            }
        }
    }
    for (path, node) in nodes {
        if let Node::Link(target) = node {
            symlink(std::ffi::OsStr::from_bytes(target), destination.join(path)).map_err(fault)?;
        }
    }
    Ok(())
}

impl GitReplay {
    fn new(container: &FakeContainer, cwd: &str) -> Result<Self, EvalExecutionError> {
        let root = tempfile::tempdir().map_err(fault)?;
        let repo = root.path().join("repo");
        std::fs::create_dir(&repo).map_err(fault)?;
        write_files(
            &repo,
            cwd,
            &container.image_files,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeMap::new(),
        )?;
        let mut init = Command::new("/usr/bin/git");
        environment(&mut init, root.path());
        let output = init
            .args(["init", "-q", "--object-format=sha1"])
            .current_dir(&repo)
            .output()
            .map_err(fault)?;
        if !output.status.success() {
            return Err(fault("init"));
        }
        let result = Self {
            root,
            baseline: None,
        };
        let script = format!(
            "set -e; {git} add -A; {git} -c user.name=fixture -c user.email=fixture@example.invalid commit --allow-empty -qm image",
            git = crate::runs::trial::GIT
        );
        let output = result.run(&repo, &script, &[])?;
        if output.exit_code() != 0 {
            return Err(fault("image commit"));
        }
        Ok(result)
    }

    fn tree(
        &self,
        container: &FakeContainer,
        cwd: &str,
    ) -> Result<tempfile::TempDir, EvalExecutionError> {
        let tree = tempfile::tempdir_in(self.root.path()).map_err(fault)?;
        write_files(
            tree.path(),
            cwd,
            &container.files,
            &container.binary_files,
            &container.artifact_links,
            &container.git_modes,
        )?;
        Ok(tree)
    }

    fn command(&self, tree: &Path, script: &str, args: &[&std::ffi::OsStr]) -> Command {
        let mut command = Command::new("/bin/sh");
        environment(&mut command, self.root.path());
        command
            .current_dir(tree)
            .env("GIT_DIR", self.root.path().join("repo/.git"))
            .env("GIT_WORK_TREE", tree)
            .args(["-c", script, "aiperf-fake-git"])
            .args(args);
        command
    }

    fn run(
        &self,
        tree: &Path,
        script: &str,
        args: &[&std::ffi::OsStr],
    ) -> Result<DockerExecOutput, EvalExecutionError> {
        let output = self.command(tree, script, args).output().map_err(fault)?;
        Ok(DockerExecOutput::new(
            output.status.code().unwrap_or(1),
            output.stdout,
            output.stderr,
        ))
    }

    fn capture(&mut self, tree: &Path) -> Result<CapturedCommand, EvalExecutionError> {
        let mut file = tempfile::tempfile().map_err(fault)?;
        let output = self
            .command(
                tree,
                &crate::runs::trial::fresh_replay::capture_script(),
                &[],
            )
            .stdout(Stdio::from(file.try_clone().map_err(fault)?))
            .output()
            .map_err(fault)?;
        if !output.status.success() {
            file.seek(SeekFrom::Start(0)).map_err(fault)?;
            return Ok(CapturedCommand {
                stdout: file,
                exit_code: output.status.code().unwrap_or(1),
                stderr: output.stderr,
            });
        }
        file.seek(SeekFrom::Start(0)).map_err(fault)?;
        let mut header = io::BufReader::new((&file).take(512));
        let mut magic = String::new();
        let mut ids = String::new();
        header.read_line(&mut magic).map_err(fault)?;
        header.read_line(&mut ids).map_err(fault)?;
        let mut ids = ids.split_whitespace();
        let (_, Some(tree), None) = (ids.next(), ids.next(), ids.next()) else {
            return Err(fault("baseline header"));
        };
        if !crate::runs::trial::is_object_id(tree) {
            return Err(fault("baseline tree"));
        }
        self.baseline = Some(tree.to_owned());
        file.seek(SeekFrom::Start(0)).map_err(fault)?;
        Ok(CapturedCommand {
            stdout: file,
            exit_code: output.status.code().unwrap_or(1),
            stderr: output.stderr,
        })
    }
}

/// Returns only actual stdout DATA for the exact owning capture command.
pub(super) fn capture(
    state: &FakeContainerState,
    target: &OwnedTaskIdentity,
    request: &CommandRequest,
) -> Result<Option<CapturedCommand>, TaskRuntimeError> {
    if request.purpose != CommandPurpose::Harness
        || request.argv
            != [
                "/bin/sh",
                "-c",
                &crate::runs::trial::fresh_replay::capture_script(),
            ]
    {
        return Ok(None);
    }
    let mut inner = state.lock();
    let container = inner
        .containers
        .get_mut(&target.resource)
        .ok_or(TaskRuntimeError::Identity)?;
    let mut git = match container.git_replay.remove(&request.cwd) {
        Some(git) => git,
        None => GitReplay::new(container, &request.cwd).map_err(|_| TaskRuntimeError::Transport)?,
    };
    let tree = git
        .tree(container, &request.cwd)
        .map_err(|_| TaskRuntimeError::Transport)?;
    let result = git
        .capture(tree.path())
        .map_err(|_| TaskRuntimeError::Transport);
    container.git_replay.insert(request.cwd.clone(), git);
    let task = container.task.clone();
    inner.log.push(format!(
        "fresh-baseline-captured:{task}:{}:{}",
        target.resource, request.cwd
    ));
    result.map(Some)
}

fn replace_scope(
    container: &mut FakeContainer,
    cwd: &str,
    tree: &Path,
) -> Result<(), EvalExecutionError> {
    let scope = artifact_collect::absolute("/", cwd).ok_or_else(|| fault("scope"))?;
    let mut files = BTreeMap::new();
    let mut binary = BTreeMap::new();
    let mut links = BTreeMap::new();
    let mut modes = BTreeMap::new();
    let mut pending = vec![tree.to_owned()];
    while let Some(directory) = pending.pop() {
        for entry in std::fs::read_dir(directory).map_err(fault)? {
            let entry = entry.map_err(fault)?;
            let path = entry.path();
            let kind = entry.file_type().map_err(fault)?;
            let relative = path.strip_prefix(tree).map_err(fault)?;
            let absolute = scope
                .join(relative)
                .to_str()
                .ok_or_else(|| fault("non-UTF8 fixture path"))?
                .to_owned();
            if kind.is_dir() {
                pending.push(path);
            } else if kind.is_symlink() {
                links.insert(
                    absolute,
                    std::fs::read_link(path)
                        .map_err(fault)?
                        .as_os_str()
                        .as_bytes()
                        .to_vec(),
                );
            } else if kind.is_file() {
                modes.insert(
                    absolute.clone(),
                    entry.metadata().map_err(fault)?.permissions().mode() & 0o777,
                );
                let bytes = std::fs::read(path).map_err(fault)?;
                match String::from_utf8(bytes) {
                    Ok(text) => {
                        files.insert(absolute, text);
                    }
                    Err(error) => {
                        binary.insert(absolute, error.into_bytes());
                    }
                }
            } else {
                return Err(fault("unsupported fixture file"));
            }
        }
    }
    let in_scope = |path: &str| {
        artifact_collect::absolute(cwd, path).is_some_and(|path| path.starts_with(&scope))
    };
    container.files.retain(|path, _| !in_scope(path));
    container.binary_files.retain(|path, _| !in_scope(path));
    container.artifact_links.retain(|path, _| !in_scope(path));
    container
        .artifact_directories
        .retain(|path| !in_scope(path));
    container.git_modes.retain(|path, _| !in_scope(path));
    container.git_modes.extend(modes);
    container.files.extend(files);
    container.binary_files.extend(binary);
    container.artifact_links.extend(links);
    Ok(())
}

/// Model only the exact shared restoration/freeze/apply programs, not arbitrary shell.
pub(super) fn harness(
    container: &mut FakeContainer,
    request: &DockerExecRequest,
) -> Option<Result<DockerExecOutput, EvalExecutionError>> {
    let args = request.public_arguments();
    let [shell, flag, script, ..] = args else {
        return None;
    };
    if shell != "/bin/sh" || flag != "-c" {
        return None;
    }
    let cwd = request.workdir().unwrap_or("/");
    let restore_tree = script
        .split(" cat-file -e ")
        .nth(1)
        .and_then(|tail| tail.split_once("^{tree}"))
        .map(|(tree, _)| tree)
        .filter(|tree| crate::runs::trial::is_object_id(tree));
    let is_restore = restore_tree.is_some() && script.contains("index-pack --stdin --strict");
    if !is_restore && !container.git_replay.contains_key(cwd) {
        return None;
    }
    if !is_restore
        && !script.contains("diff --cached --binary")
        && !script.contains("aiperf-apply:")
    {
        return None;
    }
    Some((|| {
        let mut git = match container.git_replay.remove(cwd) {
            Some(git) => git,
            None => GitReplay::new(container, cwd)?,
        };
        let tree = git.tree(container, cwd)?;
        let result = if let Some(baseline) = restore_tree.filter(|_| is_restore) {
            let format = [GitObjectFormat::Sha1, GitObjectFormat::Sha256]
                .into_iter()
                .find(|format| {
                    crate::runs::trial::fresh_replay::BaselineSnapshot::restore_script(
                        baseline, *format,
                    ) == *script
                })
                .ok_or_else(|| fault("non-owning restoration script"))?;
            let pack = container
                .fresh_baseline_pack
                .as_ref()
                .ok_or_else(|| fault("pack missing"))?;
            let mut installed = tempfile::NamedTempFile::new_in(git.root.path()).map_err(fault)?;
            let length = pack.metadata().map_err(fault)?.len();
            let mut reader =
                crate::runs::trial::ArtifactReader::from_held(pack, length).map_err(fault)?;
            io::copy(&mut reader, &mut installed).map_err(fault)?;
            let result = git.run(
                tree.path(),
                &crate::runs::trial::fresh_replay::BaselineSnapshot::restore_script(
                    baseline, format,
                ),
                &[installed.path().as_os_str()],
            )?;
            if result.exit_code() == 0 {
                git.baseline = Some(baseline.to_owned());
                replace_scope(container, cwd, tree.path())?;
            }
            result
        } else if script.contains("diff --cached --binary") {
            let baseline = git
                .baseline
                .as_deref()
                .ok_or_else(|| fault("baseline missing"))?;
            let directory = script
                .strip_prefix("set -e; rm -rf ")
                .and_then(|tail| tail.split_once(';'))
                .map(|(path, _)| path)
                .ok_or_else(|| fault("freeze directory"))?;
            if crate::runs::trial::freeze_script(baseline, directory) != *script {
                return Err(fault("non-owning freeze script"));
            }
            let output = tempfile::tempdir_in(git.root.path()).map_err(fault)?;
            let path = output.path().join("freeze");
            let result = git.run(
                tree.path(),
                &crate::runs::trial::freeze_script(
                    baseline,
                    path.to_str().ok_or_else(|| fault("freeze path"))?,
                ),
                &[],
            )?;
            if result.exit_code() == 0 {
                container.frozen_patch =
                    Some(std::fs::read(path.join("patch.diff")).map_err(fault)?);
            }
            result
        } else {
            let baseline = git
                .baseline
                .as_deref()
                .ok_or_else(|| fault("baseline missing"))?;
            let selected = if *script == crate::runs::trial::apply_script(baseline, None) {
                None
            } else if *script
                == crate::runs::trial::apply_script(
                    baseline,
                    Some(crate::runs::trial::VERIFY_PATCH_PATH),
                )
            {
                let mut patch = tempfile::NamedTempFile::new_in(git.root.path()).map_err(fault)?;
                use std::io::Write;
                patch
                    .write_all(
                        container
                            .staged_patch
                            .as_deref()
                            .ok_or_else(|| fault("delta missing"))?,
                    )
                    .map_err(fault)?;
                Some(patch)
            } else {
                return Err(fault("non-owning apply script"));
            };
            // Execute the actual shared baseline check. The provider models the
            // clean Git-index rung with real Git, never task shell or GNU patch
            // over hostile symlink/path data on the host. Qualified Bi + original
            // generated Di needs this rung; fallback/provider parity is separate.
            let checked = git.run(
                tree.path(),
                &crate::runs::trial::apply_script(baseline, None),
                &[],
            )?;
            if checked.exit_code() != 0 {
                checked
            } else if let Some(patch) = &selected {
                let applied = git.run(
                    tree.path(),
                    &format!(
                        r#"{git} apply --index --binary "$1""#,
                        git = crate::runs::trial::GIT
                    ),
                    &[patch.path().as_os_str()],
                )?;
                let passed = applied.exit_code() == 0;
                if passed {
                    replace_scope(container, cwd, tree.path())?;
                }
                DockerExecOutput::new(
                    applied.exit_code(),
                    if passed {
                        b"aiperf-apply:index\n".to_vec()
                    } else {
                        b"aiperf-apply:failed\n".to_vec()
                    },
                    applied.stderr().to_vec(),
                )
            } else {
                checked
            }
        };
        container.git_replay.insert(cwd.to_owned(), git);
        Ok(result)
    })())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn private_model_tree_rejects_link_ancestors_before_writes_and_ignores_git_metadata() {
        let outside = tempfile::tempdir().unwrap();
        let destination = tempfile::tempdir().unwrap();
        let files = BTreeMap::from([("/work/escape/payload".into(), "must not escape".into())]);
        let links = BTreeMap::from([(
            "/work/escape".into(),
            outside.path().as_os_str().as_bytes().to_vec(),
        )]);
        assert!(
            write_files(
                destination.path(),
                "/work",
                &files,
                &BTreeMap::new(),
                &links,
                &BTreeMap::new()
            )
            .is_err()
        );
        assert_eq!(std::fs::read_dir(outside.path()).unwrap().count(), 0);
        assert_eq!(std::fs::read_dir(destination.path()).unwrap().count(), 0);
        let files = BTreeMap::from([
            ("/work/.git/config".into(), "untrusted config".into()),
            ("/work/東京".into(), "actual scoped data".into()),
        ]);
        write_files(
            destination.path(),
            "/work",
            &files,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeMap::new(),
        )
        .unwrap();
        assert!(!destination.path().join(".git").exists());
        assert_eq!(
            std::fs::read(destination.path().join("東京")).unwrap(),
            b"actual scoped data"
        );
    }
}
