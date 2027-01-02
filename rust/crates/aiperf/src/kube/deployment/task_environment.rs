// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Controller-only task-phase environment values from admitted Secret projection.
//!
//! Harbor resolves authored `${VAR}`/`${VAR:-default}` task environment values
//! from the trusted host's process environment. In detached execution the
//! controller is that trusted host, but values must never become controller
//! process environment (an `LD_PRELOAD`-class name would otherwise alter the
//! trusted writer). The operator therefore projects each admitted binding as a
//! private ordinal file beneath [`TASK_ENVIRONMENT_PATH`] and this loader reads
//! them into memory; the trusted engine resolves authored task phase templates
//! from the returned map, preserving Harbor's `${VAR:-default}` semantics: a
//! set-but-empty value is meaningful and is preserved exactly as authored
//! (never trimmed). Task Pods never mount this projection; resolved values enter
//! only the authored phase's private command environment. This loader does not
//! consult the controller process environment.

use std::{
    collections::BTreeMap,
    ffi::CString,
    fs::{File, OpenOptions},
    io::Read,
    os::{
        fd::{AsRawFd, FromRawFd},
        unix::fs::{MetadataExt, OpenOptionsExt},
    },
    path::Path,
};

use crate::kube::deployment::contracts::allocation::TaskEnvironmentBinding;
use aiperf_workloads::agent::api::environment::SecretValue;

/// The Kubernetes Secret object envelope is the only value bound; a projected
/// value file can never exceed the Secret that carried it.
const MAX_VALUE_BYTES: u64 = 1024 * 1024;
/// Fixed controller-only projected volume root; values are never process environment.
pub const TASK_ENVIRONMENT_PATH: &str = "/etc/aiperf-eval/task-environment";

/// Content-free task environment admission or projected-file refusal.
#[derive(Debug, thiserror::Error)]
#[error("task environment admission failed")]
pub struct TaskEnvironmentError;

/// Snapshot the selected task environment bindings in their exact bootstrap
/// ordinal order. The caller must have admitted the bootstrap against its
/// immutable slot. A pinned volume root permits Kubernetes' internal
/// projection symlinks, but each resolution stays beneath that root and
/// refuses magic links. File names are `value-NNNN` in binding order.
pub fn load_task_environment(
    bindings: &[TaskEnvironmentBinding],
    root: &Path,
) -> Result<BTreeMap<String, SecretValue>, TaskEnvironmentError> {
    let mut values = BTreeMap::new();
    if bindings.is_empty() {
        return Ok(values);
    }
    let root = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(root)
        .map_err(|_| TaskEnvironmentError)?;
    for (index, binding) in bindings.iter().enumerate() {
        binding.validate().map_err(|_| TaskEnvironmentError)?;
        if values.contains_key(&binding.environment) {
            return Err(TaskEnvironmentError);
        }
        let file = open_projected_value(&root, index)?;
        let metadata = file.metadata().map_err(|_| TaskEnvironmentError)?;
        // Kubernetes may own files as root:fsGroup with mode 0440. Empty values
        // are meaningful (`${VAR:-default}` set-empty); only the Secret
        // envelope bounds length.
        if !metadata.is_file() || metadata.len() > MAX_VALUE_BYTES || metadata.mode() & 0o022 != 0 {
            return Err(TaskEnvironmentError);
        }
        let mut bytes = Vec::new();
        file.take(MAX_VALUE_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| TaskEnvironmentError)?;
        if bytes.len() as u64 > MAX_VALUE_BYTES {
            return Err(TaskEnvironmentError);
        }
        let value = String::from_utf8(bytes).map_err(|_| TaskEnvironmentError)?;
        values.insert(binding.environment.clone(), SecretValue::new(value));
    }
    Ok(values)
}

#[repr(C)]
struct OpenHow {
    flags: u64,
    mode: u64,
    resolve: u64,
}

/// Open one ordinal projected value beneath the pinned root without following
/// magic links; mirrors the model credential loader's confined resolution.
fn open_projected_value(root: &File, index: usize) -> Result<File, TaskEnvironmentError> {
    let name = CString::new(format!("value-{index:04}")).map_err(|_| TaskEnvironmentError)?;
    let how = OpenHow {
        flags: (libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NONBLOCK | libc::O_NOCTTY) as u64,
        mode: 0,
        resolve: 0x08 | 0x02, // RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS
    };
    // SAFETY: both pointers remain valid for the syscall; the root fd is owned
    // for this call, and successful openat2 returns a new exclusively owned fd.
    let fd = unsafe {
        libc::syscall(
            libc::SYS_openat2,
            root.as_raw_fd(),
            name.as_ptr(),
            &how as *const OpenHow,
            std::mem::size_of::<OpenHow>(),
        )
    };
    if fd < 0 {
        return Err(TaskEnvironmentError);
    }
    // SAFETY: a successful openat2 above returns a new fd, not borrowed elsewhere.
    Ok(unsafe { File::from_raw_fd(fd as libc::c_int) })
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::PermissionsExt;

    use super::*;

    fn binding(environment: &str) -> TaskEnvironmentBinding {
        serde_json::from_value(serde_json::json!({
            "environment": environment,
            "secretName": "task-env",
            "secretKey": format!("{environment}.txt")
        }))
        .unwrap()
    }

    fn projected(root: &Path, values: &[&[u8]]) {
        let revision = root.join("..revision");
        std::fs::create_dir(&revision).unwrap();
        for (index, bytes) in values.iter().enumerate() {
            let path = revision.join(format!("value-{index:04}"));
            std::fs::write(&path, bytes).unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o440)).unwrap();
        }
        // Kubernetes projects through a `..data` symlink to the revision.
        std::os::unix::fs::symlink("..revision", root.join("..data")).unwrap();
        for (index, _) in values.iter().enumerate() {
            std::os::unix::fs::symlink(
                format!("..data/value-{index:04}"),
                root.join(format!("value-{index:04}")),
            )
            .unwrap();
        }
    }

    #[test]
    fn ordinal_values_load_in_binding_order_without_trimming() {
        let dir = tempfile::tempdir().unwrap();
        projected(dir.path(), &[b"alpha\n", b"with space and = inside"]);
        let bindings = vec![binding("FIRST"), binding("SECOND")];
        let values = load_task_environment(&bindings, dir.path()).unwrap();
        assert_eq!(values.len(), 2);
        assert_eq!(values["FIRST"].exposed(), "alpha\n");
        assert_eq!(values["SECOND"].exposed(), "with space and = inside");
    }

    #[test]
    fn empty_projection_is_an_empty_map() {
        let dir = tempfile::tempdir().unwrap();
        let values = load_task_environment(&[], dir.path()).unwrap();
        assert!(values.is_empty());
    }

    #[test]
    fn duplicates_missing_and_escaping_projections_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        projected(dir.path(), &[b"alpha"]);
        let duplicate = vec![binding("SAME"), binding("SAME")];
        assert!(load_task_environment(&duplicate, dir.path()).is_err());
        // The binding name never selects the file: a second binding whose
        // ordinal file was never projected is genuinely missing.
        let pair = vec![binding("FIRST"), binding("MISSING")];
        assert!(load_task_environment(&pair, dir.path()).is_err());
        // An absolute symlink escaping the pinned root is refused.
        let dir = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(outside.path().join("value-0000"), b"escape").unwrap();
        std::os::unix::fs::symlink(
            outside.path().join("value-0000"),
            dir.path().join("value-0000"),
        )
        .unwrap();
        assert!(load_task_environment(&[binding("ESCAPE")], dir.path()).is_err());
        // An intermediate `..data` resolution escaping the root is refused.
        let dir = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(outside.path(), dir.path().join("..data")).unwrap();
        std::os::unix::fs::symlink("..data/value-0000", dir.path().join("value-0000")).unwrap();
        assert!(load_task_environment(&[binding("ESCAPE")], dir.path()).is_err());
    }

    #[test]
    fn writable_and_non_utf8_values_are_refused_nul_is_preserved() {
        let dir = tempfile::tempdir().unwrap();
        projected(dir.path(), &[b"alpha"]);
        std::fs::set_permissions(
            dir.path().join("..revision/value-0000"),
            std::fs::Permissions::from_mode(0o444 | 0o020),
        )
        .unwrap();
        assert!(load_task_environment(&[binding("WRITABLE")], dir.path()).is_err());
        let dir = tempfile::tempdir().unwrap();
        projected(dir.path(), &[&[0xff, 0xfe]]);
        assert!(load_task_environment(&[binding("BAD_UTF8")], dir.path()).is_err());
        // Interior NUL is valid UTF-8 and is preserved as authored; exec-time
        // handling is the engine's resolution seam, not this loader's.
        let dir = tempfile::tempdir().unwrap();
        projected(dir.path(), &[b"a\0b"]);
        let values = load_task_environment(&[binding("NUL")], dir.path()).unwrap();
        assert_eq!(values["NUL"].exposed(), "a\0b");
    }

    #[test]
    fn empty_oversize_and_unreadable_values_follow_the_secret_envelope() {
        // Set-but-empty and whitespace-only values are meaningful and preserved.
        let dir = tempfile::tempdir().unwrap();
        projected(dir.path(), &[b"", b"   "]);
        let values =
            load_task_environment(&[binding("EMPTY"), binding("BLANK")], dir.path()).unwrap();
        assert_eq!(values["EMPTY"].exposed(), "");
        assert_eq!(values["BLANK"].exposed(), "   ");
        // Values beyond 64 KiB up to the 1 MiB Secret envelope are admitted.
        let dir = tempfile::tempdir().unwrap();
        let large = vec![b'x'; 256 * 1024];
        projected(dir.path(), &[large.as_slice()]);
        let values = load_task_environment(&[binding("LARGE")], dir.path()).unwrap();
        assert_eq!(values["LARGE"].exposed().len(), 256 * 1024);
        // Beyond the envelope is refused; no other arbitrary cap exists.
        let dir = tempfile::tempdir().unwrap();
        let oversized = vec![b'x'; (MAX_VALUE_BYTES + 1) as usize];
        projected(dir.path(), &[oversized.as_slice()]);
        assert!(load_task_environment(&[binding("TOO_BIG")], dir.path()).is_err());
    }

    #[test]
    fn os_valid_names_reject_empty_nul_and_equals() {
        for name in ["", "A=B", "NU\0L"] {
            assert!(binding(name).validate().is_err());
        }
        for name in ["LD_PRELOAD-is.legal", "lower", "_under", "9tenth"] {
            assert!(binding(name).validate().is_ok());
        }
    }
}
