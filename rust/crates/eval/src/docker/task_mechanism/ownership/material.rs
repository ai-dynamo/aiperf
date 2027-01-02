// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Actual original material descriptors and private nonsecret ownership marker.
//! Reacquisition validates locators against held original binding and filesystem
//! identity; it neither deletes host paths nor claims same-UID atomic exclusion.

use std::{
    fs::File,
    io,
    os::unix::{
        ffi::{OsStrExt, OsStringExt},
        fs::MetadataExt,
    },
    path::{Path, PathBuf},
};

use crate::docker::runtime::daemon_bind_source_host_path;
use crate::model::wire::task::runtime::TaskRuntimeError;
use crate::model::wire::task::topology::ServiceMount;
use aiperf_core::fsio::artifact_file;
use serde::{Deserialize, Serialize};

use super::super::{AUTHORITY_SOURCE_DIRECTORY, AUTHORITY_TARGET, MAX_DIAGNOSTIC_BYTES};

const MARKER: &str = "docker-original-owner.json";

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct FileIdentity {
    device: u64,
    inode: u64,
}

impl FileIdentity {
    pub(super) fn of(file: &File) -> Result<Self, TaskRuntimeError> {
        let metadata = file.metadata().map_err(|_| TaskRuntimeError::Uncertain)?;
        Ok(Self {
            device: metadata.dev(),
            inode: metadata.ino(),
        })
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct MaterialBinding {
    root: Vec<u8>,
    parent: FileIdentity,
    directory: FileIdentity,
    authority: FileIdentity,
    marker: FileIdentity,
    nonce: String,
    workspace_target: Option<PathBuf>,
}

/// Actual descriptors, never constructed merely by decoding MaterialBinding.
pub(super) struct HeldMaterial {
    parent: File,
    root: Option<File>,
    authority: Option<File>,
    marker: Option<File>,
}

pub(super) fn root_path(binding: &MaterialBinding) -> Result<PathBuf, TaskRuntimeError> {
    let path = PathBuf::from(std::ffi::OsString::from_vec(binding.root.clone()));
    if !path.is_absolute()
        || path.components().any(|part| {
            !matches!(
                part,
                std::path::Component::RootDir | std::path::Component::Normal(_)
            )
        })
    {
        return Err(TaskRuntimeError::Identity);
    }
    Ok(path)
}

fn root_leaf(path: &Path) -> Result<&std::ffi::OsStr, TaskRuntimeError> {
    path.file_name().ok_or(TaskRuntimeError::Identity)
}

fn open_directory_at(
    parent: &File,
    name: impl AsRef<std::ffi::OsStr>,
) -> Result<Option<File>, TaskRuntimeError> {
    match artifact_file::open_directory_at(parent, name) {
        Ok(file) => Ok(Some(file)),
        Err(error)
            if error
                .downcast_ref::<io::Error>()
                .is_some_and(|error| error.kind() == io::ErrorKind::NotFound) =>
        {
            Ok(None)
        }
        Err(_) => Err(TaskRuntimeError::Identity),
    }
}

impl HeldMaterial {
    pub(super) fn bind_new(
        root: &Path,
        workspace_target: Option<&str>,
    ) -> Result<(MaterialBinding, Self), TaskRuntimeError> {
        let parent = artifact_file::open_directory_no_follow(
            root.parent().ok_or(TaskRuntimeError::Identity)?,
        )
        .map_err(|_| TaskRuntimeError::Identity)?;
        let directory =
            open_directory_at(&parent, root_leaf(root)?)?.ok_or(TaskRuntimeError::Identity)?;
        let authority = artifact_file::open_directory_at(&directory, AUTHORITY_SOURCE_DIRECTORY)
            .map_err(|_| TaskRuntimeError::Identity)?;
        let binary = artifact_file::open_regular_file_at(&authority, "command-authority")
            .map_err(|_| TaskRuntimeError::Identity)?;
        binary.sync_all().map_err(|_| TaskRuntimeError::Uncertain)?;
        // The marker proves a present root is this original, not a recreation
        // that reuses its inodes: 256-bit OS entropy that nothing can reproduce,
        // minted before the marker is written so a refusal leaves no marker.
        let nonce =
            aiperf_core::rng::os_entropy::hex::<32>().map_err(|_| TaskRuntimeError::Admission)?;
        artifact_file::write_create_new_at(&authority, MARKER, nonce.as_bytes())
            .map_err(|_| TaskRuntimeError::Uncertain)?;
        authority
            .sync_all()
            .map_err(|_| TaskRuntimeError::Uncertain)?;
        directory
            .sync_all()
            .map_err(|_| TaskRuntimeError::Uncertain)?;
        parent.sync_all().map_err(|_| TaskRuntimeError::Uncertain)?;
        let marker = artifact_file::open_regular_file_at(&authority, MARKER)
            .map_err(|_| TaskRuntimeError::Identity)?;
        let binding = MaterialBinding {
            root: root.as_os_str().as_bytes().to_vec(),
            parent: FileIdentity::of(&parent)?,
            directory: FileIdentity::of(&directory)?,
            authority: FileIdentity::of(&authority)?,
            marker: FileIdentity::of(&marker)?,
            nonce,
            workspace_target: workspace_target.map(PathBuf::from),
        };
        let held = Self {
            parent,
            root: Some(directory),
            authority: Some(authority),
            marker: Some(marker),
        };
        held.revalidate(&binding)?;
        Ok((binding, held))
    }

    pub(super) fn recover(binding: &MaterialBinding) -> Result<Self, TaskRuntimeError> {
        let root = root_path(binding)?;
        let parent = artifact_file::open_directory_no_follow(
            root.parent().ok_or(TaskRuntimeError::Identity)?,
        )
        .map_err(|_| TaskRuntimeError::Identity)?;
        if FileIdentity::of(&parent)? != binding.parent {
            return Err(TaskRuntimeError::Identity);
        }
        let directory = open_directory_at(&parent, root_leaf(&root)?)?;
        let authority = match &directory {
            Some(directory) => {
                if FileIdentity::of(directory)? != binding.directory {
                    return Err(TaskRuntimeError::Identity);
                }
                open_directory_at(directory, AUTHORITY_SOURCE_DIRECTORY)?
            }
            None => None,
        };
        let marker = authority
            .as_ref()
            .map(|authority| {
                artifact_file::open_regular_file_at(authority, MARKER)
                    .map_err(|_| TaskRuntimeError::Identity)
            })
            .transpose()?;
        let held = Self {
            parent,
            root: directory,
            authority,
            marker,
        };
        held.revalidate(binding)?;
        Ok(held)
    }

    pub(super) fn revalidate(&self, binding: &MaterialBinding) -> Result<(), TaskRuntimeError> {
        if FileIdentity::of(&self.parent)? != binding.parent {
            return Err(TaskRuntimeError::Identity);
        }
        let root = root_path(binding)?;
        let named_parent = artifact_file::open_directory_no_follow(
            root.parent().ok_or(TaskRuntimeError::Identity)?,
        )
        .map_err(|_| TaskRuntimeError::Identity)?;
        if FileIdentity::of(&named_parent)? != binding.parent {
            return Err(TaskRuntimeError::Identity);
        }
        let Some(directory) = open_directory_at(&self.parent, root_leaf(&root)?)? else {
            // Proven absence under the original verified parent is not a host
            // deletion capability or a claim that material remains present.
            return Ok(());
        };
        if FileIdentity::of(&directory)? != binding.directory {
            return Err(TaskRuntimeError::Identity);
        }
        if let Some(held) = &self.root
            && FileIdentity::of(held)? != binding.directory
        {
            return Err(TaskRuntimeError::Identity);
        }
        // A present original root missing its authority sub-directory is
        // stripped or foreign material, not proven absence (a recreated root
        // can even reuse the original inode): the marker/nonce proof below is
        // mandatory while the root remains.
        let Some(authority) = open_directory_at(&directory, AUTHORITY_SOURCE_DIRECTORY)? else {
            return Err(TaskRuntimeError::Identity);
        };
        if FileIdentity::of(&authority)? != binding.authority {
            return Err(TaskRuntimeError::Identity);
        }
        if let Some(held) = &self.authority
            && FileIdentity::of(held)? != binding.authority
        {
            return Err(TaskRuntimeError::Identity);
        }
        let marker = artifact_file::open_regular_file_at(&authority, MARKER)
            .map_err(|_| TaskRuntimeError::Identity)?;
        if FileIdentity::of(&marker)? != binding.marker
            || read_private(&marker)? != binding.nonce.as_bytes()
        {
            return Err(TaskRuntimeError::Identity);
        }
        if let Some(held) = &self.marker
            && FileIdentity::of(held)? != binding.marker
        {
            return Err(TaskRuntimeError::Identity);
        }
        Ok(())
    }

    pub(super) fn verify_mounts(
        &self,
        binding: &MaterialBinding,
        mounts: &[ServiceMount],
    ) -> Result<(), TaskRuntimeError> {
        self.revalidate(binding)?;
        let root = root_path(binding)?;
        let authority_source = root.join(AUTHORITY_SOURCE_DIRECTORY);
        if mounts.len()
            != if binding.workspace_target.is_some() {
                2
            } else {
                1
            }
            || !mounts.iter().any(|mount| {
                mount.destination == Path::new(AUTHORITY_TARGET)
                    && !mount.is_writable
                    && daemon_bind_source_host_path(&mount.source) == authority_source
            })
            || binding.workspace_target.as_ref().is_some_and(|target| {
                !mounts.iter().any(|mount| {
                    mount.destination == *target
                        && mount.is_writable
                        && daemon_bind_source_host_path(&mount.source) == root
                })
            })
        {
            return Err(TaskRuntimeError::Identity);
        }
        Ok(())
    }
}

pub(super) fn ensure_role_unexposed(
    role: &File,
    binding: &MaterialBinding,
) -> Result<(), TaskRuntimeError> {
    if binding.workspace_target.is_none() {
        return Ok(());
    }
    ensure_role_outside(role, &binding.directory)
}

pub(super) fn ensure_role_outside(
    role: &File,
    workspace: &FileIdentity,
) -> Result<(), TaskRuntimeError> {
    use std::os::fd::{AsRawFd, FromRawFd};
    let mut current = role.try_clone().map_err(|_| TaskRuntimeError::Uncertain)?;
    loop {
        let identity = FileIdentity::of(&current)?;
        if &identity == workspace {
            return Err(TaskRuntimeError::Identity);
        }
        // SAFETY: actual held directory and a fixed parent component. This is
        // an ancestry observation only, never a path deletion or task effect.
        let fd = unsafe {
            libc::openat(
                current.as_raw_fd(),
                c"..".as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(TaskRuntimeError::Uncertain);
        }
        // SAFETY: openat returned a new owned descriptor.
        let parent = unsafe { File::from_raw_fd(fd) };
        if FileIdentity::of(&parent)? == identity {
            return Ok(());
        }
        current = parent;
    }
}

pub(super) fn read_private(file: &File) -> Result<Vec<u8>, TaskRuntimeError> {
    let metadata = file.metadata().map_err(|_| TaskRuntimeError::Uncertain)?;
    // SAFETY: geteuid has no pointer arguments or side effects.
    let uid = unsafe { libc::geteuid() };
    if !metadata.is_file()
        || metadata.uid() != uid
        || metadata.mode() & 0o777 != 0o600
        || metadata.nlink() != 1
        || metadata.len() > MAX_DIAGNOSTIC_BYTES as u64
    {
        return Err(TaskRuntimeError::Identity);
    }
    let mut bytes = vec![0; metadata.len() as usize];
    let mut offset = 0;
    while offset < bytes.len() {
        match artifact_file::read_held_at(file, &mut bytes[offset..], offset as u64) {
            Ok(0) => return Err(TaskRuntimeError::Identity),
            Ok(count) => offset += count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(_) => return Err(TaskRuntimeError::Uncertain),
        }
    }
    if file
        .metadata()
        .map_err(|_| TaskRuntimeError::Uncertain)?
        .len()
        != metadata.len()
    {
        return Err(TaskRuntimeError::Identity);
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn staged_root() -> (tempfile::TempDir, PathBuf) {
        let parent = tempfile::tempdir().unwrap();
        let root = parent.path().join("material");
        let authority = root.join(AUTHORITY_SOURCE_DIRECTORY);
        std::fs::create_dir_all(&authority).unwrap();
        std::fs::write(authority.join("command-authority"), b"helper").unwrap();
        (parent, root)
    }

    /// The original-owner marker is independent 256-bit OS entropy per binding,
    /// so a recreated root cannot reproduce it, and marker bytes that differ
    /// from the held binding are refused even on the original inode.
    #[test]
    fn marker_nonce_is_fresh_per_binding_and_refuses_substituted_bytes() {
        let (_first_parent, first_root) = staged_root();
        let (_second_parent, second_root) = staged_root();
        let (first, held) = HeldMaterial::bind_new(&first_root, None).unwrap();
        let (second, _) = HeldMaterial::bind_new(&second_root, None).unwrap();
        assert_ne!(first.nonce, second.nonce);
        for nonce in [&first.nonce, &second.nonce] {
            assert_eq!(nonce.len(), 64);
            assert!(
                nonce
                    .bytes()
                    .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
            );
        }
        held.revalidate(&first).unwrap();
        HeldMaterial::recover(&first).unwrap();
        // Same marker inode and mode, foreign bytes: not the original.
        std::fs::write(
            first_root.join(AUTHORITY_SOURCE_DIRECTORY).join(MARKER),
            second.nonce.as_bytes(),
        )
        .unwrap();
        assert!(matches!(
            held.revalidate(&first),
            Err(TaskRuntimeError::Identity)
        ));
    }
}
