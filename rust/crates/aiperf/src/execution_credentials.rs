// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Private inherited execution redaction inventory and independently provisioned slots.

#[cfg(unix)]
use aiperf_core::model::exchange::redact::{SecretValues, json_has_duplicate_keys};
#[cfg(any(unix, feature = "distributed"))]
use aiperf_core::protocol::controller::join::projection::LocalSecretSlots;
#[cfg(unix)]
use anyhow::Context;
#[cfg(unix)]
use serde_json::value::RawValue;

/// Process-local credentials; debug output never contains paths or values.
#[cfg(unix)]
#[derive(Clone, Debug, Default)]
pub(crate) struct ExecutionCredentials {
    pub(crate) values: SecretValues,
    pub(crate) launcher_slots: LocalSecretSlots,
}

/// Raw JSON sections preserve each original byte budget without string escaping.
#[cfg(unix)]
#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct ExecutionCredentialsWire<'a> {
    #[serde(borrow)]
    values: &'a RawValue,
    #[serde(borrow)]
    launcher_slots: &'a RawValue,
}

#[cfg(unix)]
const EXECUTION_CREDENTIALS_FD_ENV: &str = "AIPERF_EXECUTION_CREDENTIALS_FD";

#[cfg(unix)]
const MAX_INVENTORY_BYTES: usize = 8 * 1024 * 1024;
#[cfg(unix)]
const MAX_INVENTORY_VALUES: usize = 65_536;
#[cfg(unix)]
const MAX_CREDENTIALS_BYTES: usize = 16 * 1024 * 1024 + 1024;

/// Retain a returned file until spawn; empty values and slots need no descriptor.
#[cfg(unix)]
pub(crate) fn prepare_execution_credentials(
    command: &mut std::process::Command,
    inventory: &[u8],
    launcher_slots: &LocalSecretSlots,
) -> anyhow::Result<Option<std::fs::File>> {
    use std::io::{Seek, Write};
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::process::CommandExt;
    // Slot authority is the explicit private bundle, never ambient inheritance.
    command.env_remove("AIPERF_INJECTED_SECRET_SLOTS");
    let is_inventory_empty = decode_inventory(inventory)?.is_empty();
    let slots = launcher_slots
        .encode_private()
        .map_err(|_| anyhow::anyhow!("invalid private execution slots"))?;
    if is_inventory_empty && slots == b"{}" {
        command.env_remove(EXECUTION_CREDENTIALS_FD_ENV);
        return Ok(None);
    }
    let bytes = encode_credentials(inventory, &slots)?;
    let mut file = tempfile::tempfile().context("creating private execution credential handoff")?;
    // Anonymous temporary files can inherit a permissive umask. Secure the
    // inode before writing credentials; the duplicated descriptor shares it.
    use std::os::unix::fs::PermissionsExt;
    file.set_permissions(std::fs::Permissions::from_mode(0o600))
        .context("securing private execution credential handoff")?;
    file.write_all(&bytes)?;
    file.rewind()?;
    // A free descriptor above the launcher's fixed listener descriptors avoids
    // replacing an already-inherited artifact/control listener in the child.
    // SAFETY: `file` is open; F_DUPFD_CLOEXEC allocates rather than replaces.
    let source = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 64) };
    anyhow::ensure!(source >= 0, "cannot reserve private execution descriptor");
    // SAFETY: the successful duplication returned one newly owned descriptor.
    let handoff = unsafe { std::fs::File::from_raw_fd(source) };
    command.env(EXECUTION_CREDENTIALS_FD_ENV, source.to_string());
    // SAFETY: the closure performs only an async-signal-safe fcntl; the parent
    // retains `handoff` through spawn, and only this child clears CLOEXEC.
    unsafe {
        command.pre_exec(move || {
            if libc::fcntl(source, libc::F_SETFD, 0) == -1 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    Ok(Some(handoff))
}

/// Refuse the distributed private-descriptor route on unsupported platforms.
#[cfg(all(not(unix), feature = "distributed"))]
pub(crate) fn prepare_execution_credentials(
    _command: &mut std::process::Command,
    _inventory: &[u8],
    _launcher_slots: &LocalSecretSlots,
) -> anyhow::Result<Option<std::fs::File>> {
    anyhow::bail!("private controller execution handoff requires Unix")
}

#[cfg(unix)]
fn encode_credentials(inventory: &[u8], launcher_slots: &[u8]) -> anyhow::Result<Vec<u8>> {
    let wire = ExecutionCredentialsWire {
        values: serde_json::from_slice(inventory)
            .map_err(|_| anyhow::anyhow!("invalid private execution inventory"))?,
        launcher_slots: serde_json::from_slice(launcher_slots)
            .map_err(|_| anyhow::anyhow!("invalid private execution slots"))?,
    };
    let bytes = serde_json::to_vec(&wire)
        .map_err(|_| anyhow::anyhow!("cannot encode private execution credentials"))?;
    anyhow::ensure!(
        bytes.len() <= MAX_CREDENTIALS_BYTES,
        "private execution credentials exceed their byte limit"
    );
    Ok(bytes)
}

#[cfg(unix)]
fn decode_inventory(bytes: &[u8]) -> anyhow::Result<SecretValues> {
    anyhow::ensure!(
        bytes.len() <= MAX_INVENTORY_BYTES,
        "private execution inventory exceeds its byte limit"
    );
    let values: Vec<String> = serde_json::from_slice(bytes)
        .map_err(|_| anyhow::anyhow!("invalid private execution inventory"))?;
    anyhow::ensure!(
        values.len() <= MAX_INVENTORY_VALUES,
        "private execution inventory exceeds its value limit"
    );
    Ok(SecretValues::new(values))
}

#[cfg(unix)]
fn decode_credentials(bytes: &[u8]) -> anyhow::Result<ExecutionCredentials> {
    anyhow::ensure!(
        bytes.len() <= MAX_CREDENTIALS_BYTES,
        "private execution credentials exceed their byte limit"
    );
    let text = std::str::from_utf8(bytes)
        .map_err(|_| anyhow::anyhow!("invalid private execution credentials"))?;
    anyhow::ensure!(
        !json_has_duplicate_keys(text),
        "invalid or duplicate private execution credential fields"
    );
    let wire: ExecutionCredentialsWire<'_> = serde_json::from_slice(bytes)
        .map_err(|_| anyhow::anyhow!("invalid private execution credentials"))?;
    Ok(ExecutionCredentials {
        values: decode_inventory(wire.values.get().as_bytes())?,
        launcher_slots: LocalSecretSlots::decode_private(wire.launcher_slots.get().as_bytes())
            .map_err(|_| anyhow::anyhow!("invalid private execution slots"))?,
    })
}

/// Consume the descriptor once, retaining values and exact slots across v2 frames.
#[cfg(unix)]
pub(crate) fn execution_credentials() -> anyhow::Result<ExecutionCredentials> {
    static CREDENTIALS: std::sync::OnceLock<Result<ExecutionCredentials, String>> =
        std::sync::OnceLock::new();
    CREDENTIALS
        .get_or_init(|| read_execution_credentials().map_err(|error| error.to_string()))
        .clone()
        .map_err(anyhow::Error::msg)
}

#[cfg(unix)]
fn read_execution_credentials() -> anyhow::Result<ExecutionCredentials> {
    use std::os::fd::FromRawFd;
    let Some(descriptor) = std::env::var_os(EXECUTION_CREDENTIALS_FD_ENV) else {
        return Ok(Default::default());
    };
    let descriptor: i32 = descriptor
        .to_str()
        .and_then(|value| value.parse().ok())
        .filter(|value| *value >= 64)
        .ok_or_else(|| anyhow::anyhow!("invalid execution credential descriptor"))?;
    // SAFETY: this entrypoint is the sole consumer of the explicitly inherited
    // descriptor. Set CLOEXEC immediately and close it after the bounded read.
    let file = unsafe {
        anyhow::ensure!(
            libc::fcntl(descriptor, libc::F_SETFD, libc::FD_CLOEXEC) != -1,
            "execution credential descriptor unavailable"
        );
        std::fs::File::from_raw_fd(descriptor)
    };
    read_credentials_file(file)
}

#[cfg(unix)]
fn read_credentials_file(mut file: std::fs::File) -> anyhow::Result<ExecutionCredentials> {
    use std::io::Read;
    use std::os::unix::fs::MetadataExt;
    let metadata = file.metadata()?;
    anyhow::ensure!(
        metadata.is_file()
            && metadata.uid() == unsafe { libc::geteuid() }
            && metadata.mode() & 0o077 == 0
            && metadata.len() <= MAX_CREDENTIALS_BYTES as u64,
        "execution credential descriptor is not private bounded material"
    );
    let mut bytes = Vec::new();
    (&mut file)
        .take(MAX_CREDENTIALS_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    decode_credentials(&bytes)
}

#[cfg(all(test, unix))]
mod tests {
    use super::LocalSecretSlots;

    const PRIVATE_SLOTS: &[u8] = br#"{"/cfg/endpoint/path":"/v1/control?token=exact-control-canary","/cfg/endpoint_profiles/named/headers/X-Tenant~1ID":"exact-slot-canary"}"#;

    #[test]
    fn private_execution_inventory_survives_large_process_handoff() {
        const CHILD: &str = "AIPERF_TEST_EXECUTION_INVENTORY_CHILD";
        if std::env::var_os(CHILD).is_some() {
            assert!(std::env::var_os("AIPERF_INJECTED_SECRET_SLOTS").is_none());
            let descriptor: i32 = std::env::var(super::EXECUTION_CREDENTIALS_FD_ENV)
                .unwrap()
                .parse()
                .unwrap();
            let credentials = super::execution_credentials().unwrap();
            assert!(credentials.values.contains_text("benign-header-canary"));
            assert!(credentials.values.contains_text(&"z".repeat(128 * 1024)));
            assert!(credentials.launcher_slots.encode_private().unwrap() == PRIVATE_SLOTS);
            // The cache, not a second descriptor read or ambient slot lookup,
            // supplies every subsequent frame after the sole consumer closes it.
            assert_eq!(unsafe { libc::fcntl(descriptor, libc::F_GETFD) }, -1);
            let repeated = super::execution_credentials().unwrap();
            assert_eq!(credentials.values, repeated.values);
            assert!(repeated.launcher_slots.encode_private().unwrap() == PRIVATE_SLOTS);
            #[cfg(feature = "distributed")]
            {
                use aiperf_core::config::model::endpoint::Endpoint;
                use aiperf_core::config::model::run::BenchmarkRun;
                use aiperf_core::protocol::controller::join::projection::SecretFreeRun;
                use aiperf_engine::distributed::endpoint_credentials::validate_cross_host_worker_slots;

                let mut endpoint =
                    Endpoint::materialized("chat", vec!["http://llm.test:8000".into()]);
                endpoint.path = Some("/v1/control?token=exact-control-canary".into());
                let run = BenchmarkRun {
                    benchmark_id: "private-fd-admission".into(),
                    artifact_dir: "/tmp/private-fd-artifacts".into(),
                    cfg: aiperf_core::config::model::BenchmarkConfig {
                        endpoint: Some(endpoint),
                        endpoint_profiles: serde_json::Map::from_iter([(
                            "named".into(),
                            serde_json::json!({
                                "headers": {"X-Tenant/ID": "exact-slot-canary"},
                            }),
                        )]),
                        ..Default::default()
                    },
                    cli_command: None,
                    label: String::new(),
                    random_seed: Some(42),
                    planned_replay_traces: Default::default(),
                    authored_corpus_bounds: None,
                    sweep_id: None,
                    trial: 0,
                    variation: None,
                    variables: Default::default(),
                };
                let (projection, partition_slots) = SecretFreeRun::extract_with_inventory(
                    &run,
                    &super::SecretValues::new([
                        "exact-control-canary".into(),
                        "exact-slot-canary".into(),
                    ]),
                )
                .unwrap();
                assert_eq!(projection.secret_slots().len(), 2);
                for path in [
                    "/cfg/endpoint/path",
                    "/cfg/endpoint_profiles/named/headers/X-Tenant~1ID",
                ] {
                    assert!(
                        projection
                            .secret_slots()
                            .iter()
                            .any(|slot| { slot.path() == path && slot.public_url().is_none() })
                    );
                }
                assert!(partition_slots.encode_private().unwrap() == PRIVATE_SLOTS);
                let restored = projection.restore(&credentials.launcher_slots).unwrap();
                assert!(
                    restored.cfg.endpoint.as_ref().unwrap().path.as_deref()
                        == Some("/v1/control?token=exact-control-canary")
                );
                assert!(
                    restored.cfg.endpoint_profiles["named"]["headers"]["X-Tenant/ID"]
                        == "exact-slot-canary"
                );
                validate_cross_host_worker_slots(
                    &projection,
                    &partition_slots,
                    &Default::default(),
                    &credentials.launcher_slots,
                )
                .unwrap();
                let error = validate_cross_host_worker_slots(
                    &projection,
                    &partition_slots,
                    &Default::default(),
                    &Default::default(),
                )
                .unwrap_err();
                assert!(!format!("{error:#}").contains("exact-control-canary"));
            }
            return;
        }
        let inventory = serde_json::to_vec(&vec![
            "benign-header-canary".to_string(),
            "z".repeat(128 * 1024),
        ])
        .unwrap();
        let slots = LocalSecretSlots::decode_private(PRIVATE_SLOTS).unwrap();
        for inherited_slots in [None, Some("ambient-slot-canary")] {
            // The descriptor owner must outlive spawn (the helper's configure
            // closure returns before spawning).
            let mut handoff = None;
            aiperf_test_support::isolation::run_isolated_child_test(
                concat!(
                    module_path!(),
                    "::private_execution_inventory_survives_large_process_handoff"
                ),
                CHILD,
                |command| {
                    match inherited_slots {
                        Some(value) => {
                            command.env("AIPERF_INJECTED_SECRET_SLOTS", value);
                        }
                        None => {
                            command.env_remove("AIPERF_INJECTED_SECRET_SLOTS");
                        }
                    }
                    handoff =
                        super::prepare_execution_credentials(command, &inventory, &slots).unwrap();
                },
            );
            assert!(handoff.is_some());
        }
    }

    fn descriptor_identity(fd: libc::c_int) -> Option<(libc::dev_t, libc::ino_t)> {
        let mut metadata = std::mem::MaybeUninit::<libc::stat>::uninit();
        // SAFETY: fstat accepts even a closed candidate descriptor (returning an
        // error) and initializes the complete stat output only on success.
        unsafe {
            if libc::fstat(fd, metadata.as_mut_ptr()) != 0 {
                return None;
            }
            let metadata = metadata.assume_init();
            Some((metadata.st_dev, metadata.st_ino))
        }
    }

    #[test]
    fn private_credential_fd_is_consumed_before_descendant_exec() {
        use std::os::fd::AsRawFd as _;
        const CHILD: &str = "AIPERF_TEST_CREDENTIAL_FD_CHILD";
        const GRANDCHILD: &str = "AIPERF_TEST_CREDENTIAL_FD_GRANDCHILD";
        const CANDIDATES: &str = "AIPERF_TEST_CREDENTIAL_FD_IDENTITIES";
        const EXPECTED: &str = "AIPERF_TEST_CREDENTIAL_FD_EXPECTED_LEAKS";
        const TEST: &str = concat!(
            module_path!(),
            "::private_credential_fd_is_consumed_before_descendant_exec"
        );
        if std::env::var_os(CHILD).is_some() {
            let candidates: Vec<(libc::c_int, libc::dev_t, libc::ino_t)> =
                serde_json::from_str(&std::env::var(CANDIDATES).unwrap()).unwrap();
            let expected: usize = std::env::var(EXPECTED).unwrap().parse().unwrap();
            if std::env::var_os(GRANDCHILD).is_none() {
                let designated: libc::c_int = std::env::var(super::EXECUTION_CREDENTIALS_FD_ENV)
                    .unwrap()
                    .parse()
                    .unwrap();
                assert_eq!(
                    candidates
                        .iter()
                        .filter(|(fd, device, inode)| descriptor_identity(*fd)
                            == Some((*device, *inode)))
                        .count(),
                    candidates.len(),
                    "the child inherited the exact prepared private files"
                );
                let (_, device, inode) = candidates
                    .iter()
                    .find(|(fd, _, _)| *fd == designated)
                    .expect("the selected descriptor is one of the prepared private files");
                let credentials = super::execution_credentials().unwrap();
                assert!(
                    credentials
                        .values
                        .contains_exact_text("descendant-credential-canary")
                );
                assert_ne!(
                    descriptor_identity(designated),
                    Some((*device, *inode)),
                    "the real consumer closes its selected private file, even if the FD number is reused"
                );
                aiperf_test_support::isolation::run_isolated_child_test(TEST, GRANDCHILD, |_| {});
            } else {
                let leaked = candidates
                    .iter()
                    .filter(|(fd, device, inode)| {
                        descriptor_identity(*fd) == Some((*device, *inode))
                    })
                    .count();
                assert_eq!(
                    leaked, expected,
                    "credential-file identity after a second exec"
                );
                // With two preparations the FIRST, unselected private file is
                // the one that survives: prove detector sensitivity to this bug,
                // not merely to an arbitrary descriptor reused by the harness.
                for (index, (fd, device, inode)) in candidates.iter().enumerate() {
                    assert_eq!(
                        descriptor_identity(*fd) == Some((*device, *inode)),
                        expected == 1 && index == 0
                    );
                }
            }
            return;
        }
        // Positive case plus a deliberate reproduction of a duplicate
        // producer. Separate child processes isolate the real consumer's cache.
        for preparations in [1_usize, 2] {
            let mut guards = Vec::new();
            aiperf_test_support::isolation::run_isolated_child_test(TEST, CHILD, |command| {
                let mut candidates = Vec::new();
                for _ in 0..preparations {
                    let guard = super::prepare_execution_credentials(
                        command,
                        br#"["descendant-credential-canary"]"#,
                        &LocalSecretSlots::default(),
                    )
                    .unwrap()
                    .unwrap();
                    let fd = guard.as_raw_fd();
                    let (device, inode) = descriptor_identity(fd).unwrap();
                    candidates.push((fd, device, inode));
                    guards.push(guard);
                }
                command.env_remove(GRANDCHILD);
                command.env(CANDIDATES, serde_json::to_string(&candidates).unwrap());
                command.env(EXPECTED, (preparations - 1).to_string());
            });
            assert_eq!(
                guards.len(),
                preparations,
                "both guards outlive spawn and wait"
            );
        }
    }

    #[test]
    fn private_inventory_descriptor_has_explicit_owner_only_permissions() {
        use std::os::unix::fs::MetadataExt;
        let mut command = std::process::Command::new("unused");
        let handoff = super::prepare_execution_credentials(
            &mut command,
            br#"["credential-canary"]"#,
            &LocalSecretSlots::default(),
        )
        .unwrap()
        .unwrap();
        let metadata = handoff.metadata().unwrap();
        assert!(metadata.is_file());
        assert_eq!(metadata.mode() & 0o777, 0o600);
        assert_eq!(metadata.uid(), unsafe { libc::geteuid() });
    }

    #[test]
    fn empty_inventory_uses_no_descriptor_and_clears_stale_inheritance() {
        let mut command = std::process::Command::new("unused");
        command.env(super::EXECUTION_CREDENTIALS_FD_ENV, "99");
        command.env("AIPERF_INJECTED_SECRET_SLOTS", "ambient-slot-canary");
        assert!(
            super::prepare_execution_credentials(&mut command, b"[]", &LocalSecretSlots::default())
                .unwrap()
                .is_none()
        );
        for name in [
            super::EXECUTION_CREDENTIALS_FD_ENV,
            "AIPERF_INJECTED_SECRET_SLOTS",
        ] {
            assert!(
                command
                    .get_envs()
                    .any(|(key, value)| key == name && value.is_none())
            );
        }
    }

    #[test]
    fn malformed_or_oversized_inventory_is_rejected_without_values() {
        for bytes in [
            br#"{"slot":"credential-canary"}"#.as_slice(),
            b"[42]",
            b"[\"unterminated",
        ] {
            let error = super::decode_inventory(bytes).unwrap_err().to_string();
            assert!(!error.contains("credential-canary"));
        }
        assert!(super::decode_inventory(&vec![b' '; super::MAX_INVENTORY_BYTES + 1]).is_err());
        let too_many = serde_json::to_vec(&vec!["value"; super::MAX_INVENTORY_VALUES + 1]).unwrap();
        assert!(super::decode_inventory(&too_many).is_err());
        assert!(super::decode_inventory(b"[]").unwrap().is_empty());
    }

    #[test]
    fn private_wrapper_rejects_malformed_unknown_duplicate_and_legacy_input() {
        for bytes in [
            br#"["credential-canary"]"#.as_slice(),
            br#"{"values":["credential-canary"]}"#,
            br#"{"launcher_slots":{}}"#,
            br#"{"values":[],"launcher_slots":{},"credential-canary":true}"#,
            br#"{"values":["credential-canary"],"values":[],"launcher_slots":{}}"#,
            br#"{"values":[],"launcher_slots":{},"launcher_slots":{"/x":"credential-canary"}}"#,
            br#"{"values":[],"launcher_slots":{"/x":"credential-canary","/x":"other"}}"#,
            br#"{"values":[42],"launcher_slots":{}}"#,
            br#"{"values":[],"launcher_slots":{"/x":42}}"#,
            br#"{"values":[],"launcher_slots":{"credential-canary":"value"}}"#,
            br#"{"values":[],"launcher_slots":[],"x":"credential-canary"}"#,
            br#"{"values":["credential-canary"],"launcher_slots":null}"#,
            br#"{"values":["credential-canary"],"launcher_slots":{},"#,
            b"\xff",
        ] {
            let error = super::decode_credentials(bytes).unwrap_err();
            assert!(!format!("{error:#?}").contains("credential-canary"));
        }
        let credentials =
            super::decode_credentials(br#"{"values":[],"launcher_slots":{}}"#).unwrap();
        assert!(credentials.values.is_empty());
        assert!(credentials.launcher_slots.encode_private().unwrap() == b"{}");
    }

    #[test]
    fn private_wrapper_preserves_independent_section_bounds() {
        use aiperf_core::protocol::controller::join::projection::{
            MAX_RUN_BYTES, MAX_SECRET_SLOTS,
        };
        let oversized_inventory =
            serde_json::to_vec(&["v".repeat(super::MAX_INVENTORY_BYTES)]).unwrap();
        let oversized_slots = serde_json::to_vec(&serde_json::json!({
            "/slot": "s".repeat(MAX_RUN_BYTES),
        }))
        .unwrap();
        let excessive_values =
            serde_json::to_vec(&vec!["credential-canary"; super::MAX_INVENTORY_VALUES + 1])
                .unwrap();
        let excessive_slots: std::collections::BTreeMap<_, _> = (0..=MAX_SECRET_SLOTS)
            .map(|index| (format!("/slot/{index}"), "credential-canary"))
            .collect();
        let excessive_slots = serde_json::to_vec(&excessive_slots).unwrap();
        for (inventory, slots) in [
            (oversized_inventory.as_slice(), b"{}".as_slice()),
            (b"[]".as_slice(), oversized_slots.as_slice()),
            (excessive_values.as_slice(), b"{}".as_slice()),
            (b"[]".as_slice(), excessive_slots.as_slice()),
        ] {
            let wire = super::encode_credentials(inventory, slots).unwrap();
            let error = super::decode_credentials(&wire).unwrap_err();
            assert!(!format!("{error:#?}").contains("credential-canary"));
        }
        assert!(super::decode_credentials(&vec![b' '; super::MAX_CREDENTIALS_BYTES + 1]).is_err());
    }

    #[test]
    fn both_original_byte_caps_fit_one_private_descriptor_without_double_escaping() {
        use aiperf_core::protocol::controller::join::projection::MAX_RUN_BYTES;
        // Quotes already consume two bytes each in the original JSON array;
        // encoding that array as a JSON string would spuriously exceed the cap.
        let inventory =
            serde_json::to_vec(&["\"".repeat((super::MAX_INVENTORY_BYTES - 4) / 2)]).unwrap();
        assert_eq!(inventory.len(), super::MAX_INVENTORY_BYTES);
        let slot_bytes = serde_json::to_vec(&serde_json::json!({
            "/slot": "s".repeat(MAX_RUN_BYTES - br#"{"/slot":""}"#.len()),
        }))
        .unwrap();
        assert_eq!(slot_bytes.len(), MAX_RUN_BYTES);
        let slots = LocalSecretSlots::decode_private(&slot_bytes).unwrap();
        let mut command = std::process::Command::new("unused");
        let file = super::prepare_execution_credentials(&mut command, &inventory, &slots)
            .unwrap()
            .unwrap();
        assert!(
            file.metadata().unwrap().len() > (super::MAX_INVENTORY_BYTES + MAX_RUN_BYTES) as u64
        );
        let decoded = super::read_credentials_file(file).unwrap();
        assert!(!decoded.values.is_empty());
        assert!(decoded.launcher_slots.encode_private().unwrap() == slot_bytes);
    }

    #[test]
    fn slots_alone_require_a_descriptor_and_debug_is_redacted() {
        let slots = LocalSecretSlots::decode_private(PRIVATE_SLOTS).unwrap();
        let mut command = std::process::Command::new("unused");
        let file = super::prepare_execution_credentials(&mut command, b"[]", &slots)
            .unwrap()
            .unwrap();
        let credentials = super::read_credentials_file(file).unwrap();
        assert!(credentials.values.is_empty());
        assert!(credentials.launcher_slots.encode_private().unwrap() == PRIVATE_SLOTS);
        let debug = format!("{credentials:?}");
        for private in ["exact-slot-canary", "exact-control-canary", "/cfg/endpoint"] {
            assert!(!debug.contains(private));
        }
        let credentials = super::ExecutionCredentials {
            values: super::SecretValues::new(["inventory-debug-canary".into()]),
            ..credentials
        };
        assert!(!format!("{credentials:?}").contains("inventory-debug-canary"));
    }

    #[test]
    fn descriptor_reader_rejects_nonprivate_nonregular_and_oversized_material() {
        use std::os::unix::fs::PermissionsExt;
        for mode in [0o640, 0o604, 0o666] {
            let file = tempfile::tempfile().unwrap();
            file.set_permissions(std::fs::Permissions::from_mode(mode))
                .unwrap();
            assert!(super::read_credentials_file(file).is_err());
        }
        let directory = tempfile::tempdir().unwrap();
        let directory = std::fs::File::open(directory.path()).unwrap();
        assert!(super::read_credentials_file(directory).is_err());
        let file = tempfile::tempfile().unwrap();
        file.set_permissions(std::fs::Permissions::from_mode(0o600))
            .unwrap();
        file.set_len(super::MAX_CREDENTIALS_BYTES as u64 + 1)
            .unwrap();
        assert!(super::read_credentials_file(file).is_err());
    }

    #[test]
    fn absent_descriptor_does_not_import_ambient_slots_and_is_cached() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::absent_descriptor_does_not_import_ambient_slots_and_is_cached"
            ),
            &[
                (super::EXECUTION_CREDENTIALS_FD_ENV, None),
                ("AIPERF_INJECTED_SECRET_SLOTS", Some("ambient-slot-canary")),
            ],
        ) {
            return;
        }
        for _ in 0..2 {
            let credentials = super::execution_credentials().unwrap();
            assert!(credentials.values.is_empty());
            assert!(credentials.launcher_slots.encode_private().unwrap() == b"{}");
        }
    }

    #[test]
    fn invalid_descriptor_refusal_is_redacted_and_cached() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::invalid_descriptor_refusal_is_redacted_and_cached"
            ),
            &[(
                super::EXECUTION_CREDENTIALS_FD_ENV,
                Some("credential-canary"),
            )],
        ) {
            return;
        }
        let first = super::execution_credentials().unwrap_err().to_string();
        assert!(!first.contains("credential-canary"));
        assert_eq!(
            first,
            super::execution_credentials().unwrap_err().to_string()
        );
    }
}
