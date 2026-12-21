// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Controller-only model Secret snapshots, separate from registry and task authority.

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

use crate::kube::deployment::contracts::allocation::CredentialBinding;
use aiperf_eval::capture::endpoint_profile::EndpointSecretProvider;
use aiperf_eval::model::wire::execution_error::EvalExecutionError;
use aiperf_workloads::agent::api::environment::{EnvName, SecretValue};

const MAX_SECRET_BYTES: u64 = 64 * 1024;
/// Fixed controller-only projected volume; values are never process environment.
pub const MODEL_CREDENTIALS_PATH: &str = "/var/run/aiperf-eval/model-credentials";

/// A private in-memory snapshot of admitted model credentials.
/// No Debug/serialization implementation exposes values or mounted file content.
pub struct ControllerModelSecrets {
    values: BTreeMap<String, (CredentialBinding, SecretValue)>,
}

/// Content-free credential admission or projected-file refusal.
#[derive(Debug, thiserror::Error)]
#[error("controller model credential admission failed")]
pub struct CredentialAdmissionError;

impl ControllerModelSecrets {
    /// Snapshot the selected bindings in their exact bootstrap ordinal order.
    /// The caller must have admitted the bootstrap against its immutable slot.
    /// A pinned volume root permits Kubernetes' internal projection symlinks,
    /// but each resolution stays beneath that root and refuses magic links.
    pub fn load(
        bindings: &[CredentialBinding],
        root: &Path,
    ) -> Result<Self, CredentialAdmissionError> {
        if bindings.len() > 64 {
            return Err(CredentialAdmissionError);
        }
        let mut values = BTreeMap::new();
        if bindings.is_empty() {
            return Ok(Self { values });
        }
        let root = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(root)
            .map_err(|_| CredentialAdmissionError)?;
        for (index, binding) in bindings.iter().enumerate() {
            binding.validate().map_err(|_| CredentialAdmissionError)?;
            if values.contains_key(&binding.environment) {
                return Err(CredentialAdmissionError);
            }
            let file = open_projected(&root, index)?;
            let metadata = file.metadata().map_err(|_| CredentialAdmissionError)?;
            // Kubernetes may own files as root:fsGroup with mode 0440.
            if !metadata.is_file()
                || metadata.len() == 0
                || metadata.len() > MAX_SECRET_BYTES
                || metadata.mode() & 0o022 != 0
            {
                return Err(CredentialAdmissionError);
            }
            let mut bytes = Vec::new();
            file.take(MAX_SECRET_BYTES + 1)
                .read_to_end(&mut bytes)
                .map_err(|_| CredentialAdmissionError)?;
            if bytes.is_empty() || bytes.len() as u64 > MAX_SECRET_BYTES {
                return Err(CredentialAdmissionError);
            }
            let value = String::from_utf8(bytes).map_err(|_| CredentialAdmissionError)?;
            if value.trim().is_empty() {
                return Err(CredentialAdmissionError);
            }
            values.insert(
                binding.environment.clone(),
                (binding.clone(), SecretValue::new(value)),
            );
        }
        Ok(Self { values })
    }
}

impl EndpointSecretProvider for ControllerModelSecrets {
    fn resolve_for_endpoints(
        &self,
        name: &EnvName,
        destinations: &[String],
    ) -> Result<SecretValue, EvalExecutionError> {
        let refused =
            || EvalExecutionError::InvalidRecipe("model credential destination not admitted");
        let (binding, value) = self.values.get(name).ok_or_else(refused)?;
        if !binding.authorizes(destinations) {
            return Err(refused());
        }
        Ok(value.clone())
    }
}

#[repr(C)]
struct OpenHow {
    flags: u64,
    mode: u64,
    resolve: u64,
}

pub(crate) fn open_projected(root: &File, index: usize) -> Result<File, CredentialAdmissionError> {
    let name = CString::new(index.to_string()).map_err(|_| CredentialAdmissionError)?;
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
        return Err(CredentialAdmissionError);
    }
    // SAFETY: a successful openat2 above returns a new fd, not borrowed elsewhere.
    Ok(unsafe { File::from_raw_fd(fd as libc::c_int) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::{PermissionsExt, symlink};

    fn binding() -> CredentialBinding {
        serde_json::from_value(serde_json::json!({
            "environment": "MODEL_KEY", "secretName": "model-key", "secretKey": "value",
            "origins": ["http://model.eval.svc:8000", "https://model.example"]
        }))
        .unwrap()
    }

    fn projected(root: &Path, bytes: &[u8]) {
        std::fs::create_dir(root.join("..revision")).unwrap();
        let value = root.join("..revision/value");
        std::fs::write(&value, bytes).unwrap();
        std::fs::set_permissions(value, std::fs::Permissions::from_mode(0o440)).unwrap();
        symlink("..revision", root.join("..data")).unwrap();
        symlink("..data/value", root.join("0")).unwrap();
    }

    #[test]
    fn projected_snapshot_preserves_exact_bytes_and_admits_all_destinations() {
        let root = tempfile::tempdir().unwrap();
        projected(root.path(), " model-credential-κ\n".as_bytes());
        let secrets = ControllerModelSecrets::load(&[binding()], root.path()).unwrap();
        let urls = vec![
            "http://model.eval.svc:8000/v1".into(),
            "https://model.example/v1".into(),
        ];
        let value = secrets
            .resolve_for_endpoints(&"MODEL_KEY".into(), &urls)
            .unwrap();
        assert_eq!(value.exposed(), " model-credential-κ\n");
        for urls in [
            vec![],
            vec!["http://unadmitted.example/v1".into()],
            vec![
                "http://model.eval.svc:8000/v1".into(),
                "http://model.example/v1".into(),
            ],
        ] {
            assert!(
                secrets
                    .resolve_for_endpoints(&"MODEL_KEY".into(), &urls)
                    .is_err()
            );
        }
        assert!(
            secrets
                .resolve_for_endpoints(&"UNKNOWN".into(), &urls)
                .is_err()
        );
        assert!(ControllerModelSecrets::load(&[binding(), binding()], root.path()).is_err());
    }

    #[test]
    fn projected_paths_cannot_escape_the_pinned_volume_or_open_special_nodes() {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let value = outside.path().join("value");
        std::fs::write(&value, "private-file-canary").unwrap();
        symlink(&value, root.path().join("0")).unwrap();
        let error = ControllerModelSecrets::load(&[binding()], root.path())
            .err()
            .unwrap();
        assert!(!format!("{error:?}").contains("private-file-canary"));
        assert!(std::error::Error::source(&error).is_none());
        std::fs::remove_file(root.path().join("0")).unwrap();
        let path = CString::new(root.path().join("0").as_os_str().as_encoded_bytes()).unwrap();
        // SAFETY: valid NUL-terminated temporary path; creates only an owned fixture FIFO.
        assert_eq!(unsafe { libc::mkfifo(path.as_ptr(), 0o600) }, 0);
        assert!(ControllerModelSecrets::load(&[binding()], root.path()).is_err());
        let alias = outside.path().join("alias");
        symlink(root.path(), &alias).unwrap();
        assert!(ControllerModelSecrets::load(&[binding()], &alias).is_err());
    }

    #[test]
    fn malformed_empty_oversized_or_writable_values_are_refused() {
        for bytes in [
            vec![],
            vec![0xff],
            vec![b' '; 4],
            vec![b'a'; MAX_SECRET_BYTES as usize + 1],
        ] {
            let root = tempfile::tempdir().unwrap();
            projected(root.path(), &bytes);
            assert!(ControllerModelSecrets::load(&[binding()], root.path()).is_err());
        }
        let root = tempfile::tempdir().unwrap();
        projected(root.path(), b"secret");
        std::fs::set_permissions(
            root.path().join("..revision/value"),
            std::fs::Permissions::from_mode(0o666),
        )
        .unwrap();
        assert!(ControllerModelSecrets::load(&[binding()], root.path()).is_err());
        assert!(ControllerModelSecrets::load(&[], Path::new("/absent")).is_ok());
    }
}
