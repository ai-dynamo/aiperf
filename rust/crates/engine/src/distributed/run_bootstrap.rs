// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Acquisition of the bounded private launcher handoff shared by local, SLURM
//! and Kubernetes roles.
//!
//! The codec lives in `aiperf_core::protocol::controller`; this module owns
//! where a role reads it from: the private environment, a launcher-owned
//! private file, or the local launcher's inherited descriptor, read once per
//! process.

use std::sync::{Arc, OnceLock};

#[cfg(unix)]
use aiperf_core::protocol::controller::join::projection::LocalSecretSlots;
use aiperf_core::protocol::controller::join::{DISTRIBUTED_TRUST_ENV, JoinRejection};
use aiperf_core::protocol::controller::{MAX_PRIVATE_BOOTSTRAP_BYTES, PrivateBootstrapMaterial};

/// One projected Secret or private environment value shared by deployment ranks.
pub const PRIVATE_BOOTSTRAP_ENV: &str = "AIPERF_PRIVATE_BOOTSTRAP";
/// A single narrowly projected bootstrap Secret file, not one file per rank.
pub const PRIVATE_BOOTSTRAP_FILE_ENV: &str = "AIPERF_PRIVATE_BOOTSTRAP_FILE";
/// Controller-only file override when SLURM shares a worker-only environment.
pub const CONTROLLER_PRIVATE_BOOTSTRAP_FILE_ENV: &str = "AIPERF_CONTROLLER_PRIVATE_BOOTSTRAP_FILE";
/// Public run identity used to fence locator records; never the admission PSK.
pub const RUN_ID_ENV: &str = "AIPERF_RUN_ID";

/// Acquire one role's private deployment handoff without ever opening the
/// controller-only override from a worker. Local children use their inherited
/// descriptor instead of this environment/file seam.
pub fn from_environment(is_controller: bool) -> Result<PrivateBootstrapMaterial, JoinRejection> {
    let controller_path = is_controller
        .then(|| std::env::var_os(CONTROLLER_PRIVATE_BOOTSTRAP_FILE_ENV))
        .flatten();
    let path = controller_path.or_else(|| std::env::var_os(PRIVATE_BOOTSTRAP_FILE_ENV));
    let material = if let Some(path) = path {
        if path.is_empty() {
            return Err(JoinRejection::InvalidData);
        }
        read_private_file(std::path::Path::new(&path))?
    } else {
        let value = std::env::var(PRIVATE_BOOTSTRAP_ENV).map_err(|_| JoinRejection::InvalidData)?;
        PrivateBootstrapMaterial::decode_private_environment(&value)?
    };
    if !is_controller {
        material.validate_worker()?;
    }
    validate_public_environment(&material)?;
    Ok(material)
}

/// Check the launcher's public trust and run-id exports against the material.
fn validate_public_environment(material: &PrivateBootstrapMaterial) -> Result<(), JoinRejection> {
    material.validate_public_values(
        std::env::var_os(DISTRIBUTED_TRUST_ENV).as_deref(),
        std::env::var_os(RUN_ID_ENV).as_deref(),
    )
}

/// Read a launcher-owned private regular file with no final symlink follow.
/// Kubernetes producers copy their narrowly projected Secret item privately
/// before execution, rather than relaxing the final-file provenance check.
pub fn read_private_file(
    path: &std::path::Path,
) -> Result<PrivateBootstrapMaterial, JoinRejection> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let file = options.open(path).map_err(|_| JoinRejection::InvalidData)?;
    let metadata = file.metadata().map_err(|_| JoinRejection::InvalidData)?;
    if !metadata.is_file() || metadata.len() > MAX_PRIVATE_BOOTSTRAP_BYTES as u64 {
        return Err(JoinRejection::Limit);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if metadata.permissions().mode() & 0o7777 != 0o600 {
            return Err(JoinRejection::InvalidData);
        }
    }
    use aiperf_core::fsio::artifact_file::BoundedReadError;
    use aiperf_core::fsio::artifact_file::read_open_file_bounded;
    let bytes =
        read_open_file_bounded(file, MAX_PRIVATE_BOOTSTRAP_BYTES as u64).map_err(|error| {
            match error {
                BoundedReadError::TooLarge { .. } => JoinRejection::Limit,
                _ => JoinRejection::InvalidData,
            }
        })?;
    PrivateBootstrapMaterial::decode_private(&bytes)
}

/// Local launcher transfers exactly this descriptor, never secret argv/env bytes.
#[cfg(unix)]
pub(crate) const WORKER_BOOTSTRAP_FD: i32 = 3;
/// Descriptor number only; private deployment sources are ignored when supplied.
pub(crate) const WORKER_BOOTSTRAP_FD_ENV: &str = "AIPERF_WORKER_GROUP_BOOTSTRAP_FD";

static PROCESS_BOOTSTRAP: OnceLock<Result<Arc<PrivateBootstrapMaterial>, JoinRejection>> =
    OnceLock::new();

/// Read exactly one source before the worker creates threads or a Velo host.
/// Cache failures too: concurrent callers cannot re-own a consumed descriptor.
pub fn acquire_process_worker_bootstrap() -> Result<Arc<PrivateBootstrapMaterial>, JoinRejection> {
    PROCESS_BOOTSTRAP
        .get_or_init(|| {
            let inherited = std::env::var_os(WORKER_BOOTSTRAP_FD_ENV);
            // SAFETY: bootstrap acquisition precedes worker runtime/thread creation.
            // Clear even malformed selectors before a failed acquisition is cached.
            unsafe { std::env::remove_var(WORKER_BOOTSTRAP_FD_ENV) };
            let material = if let Some(value) = inherited {
                if value != std::ffi::OsStr::new("3") {
                    return Err(JoinRejection::InvalidData);
                }
                #[cfg(unix)]
                {
                    read_inherited_bootstrap()?
                }
                #[cfg(not(unix))]
                {
                    return Err(JoinRejection::InvalidData);
                }
            } else {
                from_environment(false)?
            };
            material.validate_worker()?;
            validate_public_environment(&material)?;
            Ok(Arc::new(material))
        })
        .clone()
}

/// Borrow the process-owned material without any further environment or I/O.
pub fn process_worker_bootstrap() -> Result<&'static Arc<PrivateBootstrapMaterial>, JoinRejection> {
    PROCESS_BOOTSTRAP
        .get()
        .ok_or(JoinRejection::InvalidData)?
        .as_ref()
        .map_err(|error| *error)
}

#[cfg(unix)]
fn read_inherited_bootstrap() -> Result<PrivateBootstrapMaterial, JoinRejection> {
    use std::io::Read;
    use std::os::fd::{FromRawFd, OwnedFd};
    use std::os::unix::net::UnixStream;
    use std::time::{Duration, Instant};

    let mut kind: libc::c_int = 0;
    let mut kind_len = std::mem::size_of_val(&kind) as libc::socklen_t;
    // Validate the borrowed descriptor before taking ownership; a rejected
    // stale descriptor must not close an unrelated replacement.
    let flags = unsafe { libc::fcntl(WORKER_BOOTSTRAP_FD, libc::F_GETFD) };
    let socket = unsafe {
        libc::getsockopt(
            WORKER_BOOTSTRAP_FD,
            libc::SOL_SOCKET,
            libc::SO_TYPE,
            &mut kind as *mut _ as *mut _,
            &mut kind_len,
        )
    };
    if flags < 0 || socket != 0 || kind != libc::SOCK_STREAM {
        return Err(JoinRejection::InvalidData);
    }
    // SAFETY: the one-shot claim transfers the validated launcher's fd exactly once.
    let fd = unsafe { OwnedFd::from_raw_fd(WORKER_BOOTSTRAP_FD) };
    if unsafe { libc::fcntl(WORKER_BOOTSTRAP_FD, libc::F_SETFD, flags | libc::FD_CLOEXEC) } < 0 {
        return Err(JoinRejection::InvalidData);
    }
    let mut stream = UnixStream::from(fd);
    let deadline = Instant::now() + Duration::from_secs(300);
    let mut bytes = Vec::new();
    loop {
        let remaining = deadline
            .checked_duration_since(Instant::now())
            .ok_or(JoinRejection::InvalidData)?;
        stream
            .set_read_timeout(Some(remaining))
            .map_err(|_| JoinRejection::InvalidData)?;
        let mut buffer = [0; 8192];
        let count = stream
            .read(&mut buffer)
            .map_err(|_| JoinRejection::InvalidData)?;
        if count == 0 {
            break;
        }
        if bytes.len() + count > MAX_PRIVATE_BOOTSTRAP_BYTES {
            return Err(JoinRejection::Limit);
        }
        bytes.extend_from_slice(&buffer[..count]);
    }
    PrivateBootstrapMaterial::decode_private(&bytes)
}

/// One-shot Unix descriptor delivery, built only from completed per-member plans.
#[cfg(unix)]
pub(crate) struct LocalBootstrapProvisioner {
    materials: std::collections::BTreeMap<u32, Vec<u8>>,
}

#[cfg(unix)]
impl LocalBootstrapProvisioner {
    pub(crate) fn new(
        material: &PrivateBootstrapMaterial,
        slots: impl IntoIterator<Item = LocalSecretSlots>,
    ) -> Result<Self, JoinRejection> {
        let materials = slots
            .into_iter()
            .enumerate()
            .map(|(id, slots)| {
                let id = u32::try_from(id).map_err(|_| JoinRejection::Limit)?;
                Ok((id, material.for_worker(slots)?.encode_private()?))
            })
            .collect::<Result<_, JoinRejection>>()?;
        Ok(Self { materials })
    }

    pub(crate) fn take(&mut self, worker_group_id: u32) -> Result<Vec<u8>, JoinRejection> {
        self.materials
            .remove(&worker_group_id)
            .ok_or(JoinRejection::UnplannedMember)
    }
}

#[cfg(test)]
mod tests {
    use aiperf_core::protocol::controller::ArtifactTlsIdentity;
    use aiperf_core::protocol::controller::join::projection::LocalSecretSlots;
    use aiperf_core::protocol::controller::join::{RunToken, TrustMode};

    use super::*;

    fn material(trust: TrustMode) -> PrivateBootstrapMaterial {
        PrivateBootstrapMaterial::new(
            [7; 16],
            trust,
            RunToken::parse("000102030405060708090a0b0c0d0e0f").unwrap(),
            LocalSecretSlots::decode_private(
                br#"{"/cfg/endpoint/api_key":"private-execution-value"}"#,
            )
            .unwrap(),
        )
        .unwrap()
        .with_artifact_identity(&ArtifactTlsIdentity::generate().unwrap())
        .unwrap()
    }

    #[cfg(unix)]
    #[test]
    fn inherited_worker_bootstrap_is_read_once_and_absent_public_policy_preserves_mac() {
        const CHILD_ENV: &str = "AIPERF_TEST_PRIVATE_BOOTSTRAP_FD_CHILD";
        const TEST_NAME: &str = concat!(
            module_path!(),
            "::inherited_worker_bootstrap_is_read_once_and_absent_public_policy_preserves_mac"
        );
        if std::env::var_os(CHILD_ENV).is_none() {
            use std::io::Write;
            use std::os::fd::AsRawFd;
            use std::os::unix::net::UnixStream;
            use std::os::unix::process::CommandExt;
            let (reader, mut writer) = UnixStream::pair().unwrap();
            let controller = material(TrustMode::Mac);
            let worker = controller
                .for_worker(controller.execution_slots().clone())
                .unwrap();
            writer.write_all(&worker.encode_private().unwrap()).unwrap();
            drop(writer);
            crate::distributed::test_isolation::run_isolated_child_test(
                TEST_NAME,
                CHILD_ENV,
                |command| {
                    command
                        .env(WORKER_BOOTSTRAP_FD_ENV, "3")
                        .env_remove(PRIVATE_BOOTSTRAP_ENV)
                        .env_remove(PRIVATE_BOOTSTRAP_FILE_ENV)
                        .env_remove(CONTROLLER_PRIVATE_BOOTSTRAP_FILE_ENV)
                        .env_remove(RUN_ID_ENV)
                        .env_remove(DISTRIBUTED_TRUST_ENV);
                    let source = reader.as_raw_fd();
                    // SAFETY: the isolated child receives one owned test socket;
                    // dup2/fcntl are async-signal-safe in the pre-exec hook.
                    unsafe {
                        command.pre_exec(move || {
                            let result = if source == WORKER_BOOTSTRAP_FD {
                                libc::fcntl(source, libc::F_SETFD, 0)
                            } else {
                                libc::dup2(source, WORKER_BOOTSTRAP_FD)
                            };
                            if result < 0 {
                                return Err(std::io::Error::last_os_error());
                            }
                            Ok(())
                        });
                    }
                },
            );
            return;
        }
        let first = acquire_process_worker_bootstrap().unwrap();
        assert!(std::env::var_os(WORKER_BOOTSTRAP_FD_ENV).is_none());
        assert_eq!(first.trust(), TrustMode::Mac);
        assert!(first.artifact_private_key().is_empty());
        assert_eq!(
            unsafe { libc::fcntl(WORKER_BOOTSTRAP_FD, libc::F_GETFD) },
            -1,
            "the inherited descriptor closes after acquisition"
        );
        unsafe {
            std::env::set_var(WORKER_BOOTSTRAP_FD_ENV, "invalid");
        }
        assert!(Arc::ptr_eq(
            &first,
            &acquire_process_worker_bootstrap().unwrap()
        ));
        assert!(Arc::ptr_eq(&first, process_worker_bootstrap().unwrap()));
    }

    #[test]
    fn failed_worker_bootstrap_is_cached_without_retrying_another_source() {
        const CHILD_ENV: &str = "AIPERF_TEST_FAILED_PRIVATE_BOOTSTRAP_CHILD";
        const TEST_NAME: &str = concat!(
            module_path!(),
            "::failed_worker_bootstrap_is_cached_without_retrying_another_source"
        );
        if std::env::var_os(CHILD_ENV).is_none() {
            crate::distributed::test_isolation::run_isolated_child_test(
                TEST_NAME,
                CHILD_ENV,
                |command| {
                    command.env(WORKER_BOOTSTRAP_FD_ENV, "not-a-descriptor");
                },
            );
            return;
        }
        assert!(matches!(
            acquire_process_worker_bootstrap(),
            Err(JoinRejection::InvalidData)
        ));
        assert!(std::env::var_os(WORKER_BOOTSTRAP_FD_ENV).is_none());
        let controller = material(TrustMode::Token);
        let worker = controller
            .for_worker(controller.execution_slots().clone())
            .unwrap();
        unsafe {
            std::env::remove_var(WORKER_BOOTSTRAP_FD_ENV);
            std::env::set_var(
                PRIVATE_BOOTSTRAP_ENV,
                worker.encode_private_environment().unwrap(),
            );
        }
        assert!(matches!(
            acquire_process_worker_bootstrap(),
            Err(JoinRejection::InvalidData)
        ));
        assert!(process_worker_bootstrap().is_err());
    }

    #[cfg(unix)]
    #[test]
    fn local_provisioner_is_one_shot_and_preserves_worker_key_separation() {
        for trust in [TrustMode::Token, TrustMode::Mac] {
            let controller = material(trust);
            let slots = [
                LocalSecretSlots::decode_private(
                    br#"{"/cfg/endpoint/api_key":"worker-zero-credential"}"#,
                )
                .unwrap(),
                LocalSecretSlots::decode_private(
                    br#"{"/cfg/endpoint/api_key":"worker-one-credential"}"#,
                )
                .unwrap(),
            ];
            let expected = slots.each_ref().map(|slot| slot.encode_private().unwrap());
            let mut provisioner = LocalBootstrapProvisioner::new(&controller, slots).unwrap();
            assert_eq!(
                provisioner.take(2).unwrap_err(),
                JoinRejection::UnplannedMember
            );
            for (id, expected) in expected.into_iter().enumerate() {
                let id = u32::try_from(id).unwrap();
                let bytes = provisioner.take(id).unwrap();
                let worker = PrivateBootstrapMaterial::decode_private(&bytes).unwrap();
                assert!(worker.validate_worker().is_ok());
                assert_eq!(worker.run_id(), controller.run_id());
                assert_eq!(worker.trust(), trust);
                assert_eq!(
                    worker.token().expose_private(),
                    controller.token().expose_private()
                );
                assert_eq!(
                    worker.artifact_certificate(),
                    controller.artifact_certificate()
                );
                assert!(worker.artifact_private_key().is_empty());
                assert_eq!(worker.execution_slots().encode_private().unwrap(), expected);
                assert_eq!(
                    provisioner.take(id).unwrap_err(),
                    JoinRejection::UnplannedMember
                );
            }
            assert!(!controller.artifact_private_key().is_empty());
        }
    }

    #[cfg(unix)]
    #[test]
    fn private_file_requires_regular_private_nofollow_source() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("bootstrap");
        let bytes = material(TrustMode::Token).encode_private().unwrap();
        std::fs::write(&path, &bytes).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(
            read_private_file(&path).unwrap().encode_private().unwrap(),
            bytes
        );
        let link = directory.path().join("link");
        symlink(&path, &link).unwrap();
        assert!(read_private_file(&link).is_err());
        assert!(read_private_file(directory.path()).is_err());
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(read_private_file(&path).is_err());
    }
}
