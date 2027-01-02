// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The invocation-scoped private handoff for one `--execute-eval-v2` child.
//!
//! Secrets are forbidden on the protocol wire: the strict
//! [`EvalRunRequestV2`](aiperf_eval::model::wire::eval_run::request::EvalRunRequestV2)
//! names each private input by an opaque *reference*, and the value travels
//! only through this handoff. The handoff is the eval execution-binding
//! analogue of `crate::execution_credentials`'s redaction inventory, and it
//! reuses that module's *custody pattern* — owner-only anonymous storage,
//! explicit inheritance into the owned child, a bounded read, immediate CLOEXEC
//! restoration and descriptor cleanup — rather than its payload.
//!
//! The payload is the projection's own private-value vocabulary
//! ([`EvalRunPrivateValue`]), so there is exactly one representation of "an
//! authored value that is not proven secret-free" in the workspace. The
//! envelope is this module's: its byte and value bounds, the descriptor
//! custody, and the correspondence between the values it carries and the
//! references the request declares.
//!
//! # Portability
//!
//! The inherited-descriptor mechanism is Unix-only, and AIPerf
//! requires an explicit refusal rather than a secret-on-the-wire fallback on a
//! platform where the mechanism is unavailable. `--execute-eval-v2` therefore
//! stays reachable on every supported target — it parses, dispatches and reads
//! its request — and a non-Unix host refuses the handoff with a typed
//! `unsupported` terminal instead of executing with altered inputs.

use anyhow::Context;

use aiperf_eval::capture::execution_projection::EvalRunPrivateValue;

/// The environment variable naming the inherited private-handoff descriptor.
///
/// Only the descriptor number crosses the process boundary; no value does.
pub const EVAL_PRIVATE_HANDOFF_FD_ENV: &str = "AIPERF_EVAL_PRIVATE_HANDOFF_FD";

/// This platform has no portable inherited-handle mechanism for the private
/// handoff.
///
/// A distinct type rather than a message, so the child can classify the refusal
/// as an unsupported platform capability instead of a boundary fault, and so
/// the classification cannot drift from the refusal's text.
#[derive(Debug, thiserror::Error)]
#[error(
    "the private eval execution handoff requires a Unix inherited descriptor; this platform has \
     no portable equivalent and secrets are never sent on the protocol wire"
)]
pub struct HandoffUnsupportedPlatform;

/// Maximum encoded bytes of one private handoff.
///
/// The same house bound as the request and the bounded authoring ingress: the
/// handoff carries authored material (instruction prose, whole URL lists,
/// whole repository mappings, original documents) that the request bound
/// already has to admit, so a tighter bound here would refuse a request the
/// wire accepted.
pub const MAX_EVAL_HANDOFF_BYTES: usize = 64 * 1024 * 1024;

/// The most private values one handoff may carry.
///
/// Equal to the wire's own
/// [`MAX_EVAL_RUN_PRIVATE_INPUTS`](aiperf_eval::model::wire::eval_run::request::MAX_EVAL_RUN_PRIVATE_INPUTS):
/// a handoff can never need more values than the request may declare
/// references for, and a larger handoff is unreferenced material by
/// construction.
pub const MAX_EVAL_HANDOFF_VALUES: usize =
    aiperf_eval::model::wire::eval_run::request::MAX_EVAL_RUN_PRIVATE_INPUTS;

/// Encode one private handoff payload.
///
/// # Errors
///
/// Refuses a payload over either bound, so an over-bound handoff is never
/// written and never inherited.
pub fn encode_eval_private_handoff(values: &[EvalRunPrivateValue]) -> anyhow::Result<Vec<u8>> {
    anyhow::ensure!(
        values.len() <= MAX_EVAL_HANDOFF_VALUES,
        "private eval handoff carries {} values, over the {MAX_EVAL_HANDOFF_VALUES} bound",
        values.len()
    );
    let encoded = serde_json::to_vec(values).context("encoding the private eval handoff")?;
    anyhow::ensure!(
        encoded.len() <= MAX_EVAL_HANDOFF_BYTES,
        "private eval handoff is {} bytes, over the {MAX_EVAL_HANDOFF_BYTES} bound",
        encoded.len()
    );
    Ok(encoded)
}

/// Decode one private handoff payload under both bounds.
///
/// The decode is strict: an unknown tag, an unknown field, a malformed value
/// or an over-bound payload is refused before any value is used, never read as
/// a permissive blob.
///
/// # Errors
///
/// Refuses an over-bound or malformed payload without echoing its content.
pub fn decode_eval_private_handoff(bytes: &[u8]) -> anyhow::Result<Vec<EvalRunPrivateValue>> {
    anyhow::ensure!(
        bytes.len() <= MAX_EVAL_HANDOFF_BYTES,
        "private eval handoff is {} bytes, over the {MAX_EVAL_HANDOFF_BYTES} bound",
        bytes.len()
    );
    let values: Vec<EvalRunPrivateValue> = serde_json::from_slice(bytes)
        .map_err(|_| anyhow::anyhow!("invalid private eval handoff"))?;
    anyhow::ensure!(
        values.len() <= MAX_EVAL_HANDOFF_VALUES,
        "private eval handoff carries {} values, over the {MAX_EVAL_HANDOFF_VALUES} bound",
        values.len()
    );
    Ok(values)
}

/// Retain one private handoff until spawn and inherit it into the child.
///
/// Returns the descriptor handle the caller must keep alive across `spawn`.
/// `Ok(None)` for an empty handoff, which needs no descriptor: the child then
/// adopts an empty handoff rather than an ambient fallback.
///
/// # Errors
///
/// Refuses an over-bound handoff, and refuses on a platform with no portable
/// inherited-handle mechanism rather than putting values on the wire.
#[cfg(unix)]
pub fn prepare_eval_private_handoff(
    command: &mut std::process::Command,
    values: &[EvalRunPrivateValue],
) -> anyhow::Result<Option<std::fs::File>> {
    use std::io::{Seek, Write};
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::process::CommandExt;
    let encoded = encode_eval_private_handoff(values)?;
    if values.is_empty() {
        command.env_remove(EVAL_PRIVATE_HANDOFF_FD_ENV);
        return Ok(None);
    }
    let mut file = tempfile::tempfile().context("creating the private eval handoff")?;
    // Anonymous temporary files can inherit a permissive umask. Secure the
    // inode before writing any value; the duplicated descriptor shares it.
    use std::os::unix::fs::PermissionsExt;
    file.set_permissions(std::fs::Permissions::from_mode(0o600))
        .context("securing the private eval handoff")?;
    file.write_all(&encoded)?;
    file.rewind()?;
    // A free descriptor above the launcher's fixed listener descriptors avoids
    // replacing an already-inherited artifact/control listener in the child.
    // SAFETY: `file` is open; F_DUPFD_CLOEXEC allocates rather than replaces.
    let source = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 64) };
    anyhow::ensure!(
        source >= 0,
        "cannot reserve the private eval handoff descriptor"
    );
    // SAFETY: the successful duplication returned one newly owned descriptor.
    let handoff = unsafe { std::fs::File::from_raw_fd(source) };
    command.env(EVAL_PRIVATE_HANDOFF_FD_ENV, source.to_string());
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

/// Refuse the private eval handoff on a platform with no portable inherited
/// handle.
///
/// A secret-on-the-wire fallback is forbidden, so the refusal is
/// the whole behavior: `--execute-eval-v2` remains reachable, and the run
/// fails with a typed `unsupported` terminal rather than executing with
/// altered inputs.
///
/// # Errors
///
/// Always.
#[cfg(not(unix))]
pub fn prepare_eval_private_handoff(
    _command: &mut std::process::Command,
    _values: &[EvalRunPrivateValue],
) -> anyhow::Result<Option<std::fs::File>> {
    Err(HandoffUnsupportedPlatform.into())
}

/// Consume the inherited descriptor once and decode the handoff.
///
/// An absent descriptor is an empty handoff, not an ambient fallback: a
/// request that declares private references and receives no values fails the
/// reconstruction's correspondence check rather than resolving them from the
/// child's environment.
///
/// The descriptor is consumed exactly once and the decoded values are retained
/// for the process, so a second adoption cannot re-read a closed descriptor or
/// observe a different value set.
///
/// # Errors
///
/// Refuses a descriptor that is not this process's own bounded private
/// material, and any malformed or over-bound payload, without echoing content.
#[cfg(unix)]
pub fn adopt_eval_private_handoff() -> anyhow::Result<Vec<EvalRunPrivateValue>> {
    static HANDOFF: std::sync::OnceLock<Result<Vec<EvalRunPrivateValue>, String>> =
        std::sync::OnceLock::new();
    HANDOFF
        .get_or_init(|| read_eval_private_handoff().map_err(|error| error.to_string()))
        .clone()
        .map_err(anyhow::Error::msg)
}

#[cfg(unix)]
fn read_eval_private_handoff() -> anyhow::Result<Vec<EvalRunPrivateValue>> {
    use std::io::Read;
    use std::os::fd::FromRawFd;
    let Some(descriptor) = std::env::var_os(EVAL_PRIVATE_HANDOFF_FD_ENV) else {
        return Ok(Vec::new());
    };
    let descriptor: i32 = descriptor
        .to_str()
        .and_then(|value| value.parse().ok())
        .filter(|value| *value >= 64)
        .ok_or_else(|| anyhow::anyhow!("invalid private eval handoff descriptor"))?;
    // SAFETY: this entrypoint is the sole consumer of the explicitly inherited
    // descriptor. Set CLOEXEC immediately and close it after the bounded read.
    let mut file = unsafe {
        anyhow::ensure!(
            libc::fcntl(descriptor, libc::F_SETFD, libc::FD_CLOEXEC) != -1,
            "private eval handoff descriptor unavailable"
        );
        std::fs::File::from_raw_fd(descriptor)
    };
    use std::os::unix::fs::MetadataExt;
    let metadata = file.metadata()?;
    anyhow::ensure!(
        metadata.is_file()
            && metadata.uid() == unsafe { libc::geteuid() }
            && metadata.mode() & 0o077 == 0
            && metadata.len() <= MAX_EVAL_HANDOFF_BYTES as u64,
        "private eval handoff descriptor is not private bounded material"
    );
    let mut bytes = Vec::new();
    (&mut file)
        .take(MAX_EVAL_HANDOFF_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    decode_eval_private_handoff(&bytes)
}

/// Refuse the private eval handoff on a platform with no portable inherited
/// handle.
///
/// # Errors
///
/// Always, with the same reason [`prepare_eval_private_handoff`] refuses.
#[cfg(not(unix))]
pub fn adopt_eval_private_handoff() -> anyhow::Result<Vec<EvalRunPrivateValue>> {
    Err(HandoffUnsupportedPlatform.into())
}

#[cfg(all(test, unix))]
mod tests {
    use aiperf_eval::capture::execution_projection::EvalRunFieldValue;
    use aiperf_eval::model::wire::eval_run::request::{
        EvalRunPrivateFieldV2, EvalRunPrivatePhaseV2,
    };

    use super::*;

    fn sample() -> Vec<EvalRunPrivateValue> {
        vec![
            EvalRunPrivateValue::Environment {
                phase: EvalRunPrivatePhaseV2::Agent,
                name: "AGENT_TOKEN".to_owned(),
                endpoint_profile_id: None,
                value: Some("handoff-canary-value".to_owned()),
            },
            EvalRunPrivateValue::Field {
                field: EvalRunPrivateFieldV2::RunDir,
                value: EvalRunFieldValue::Path(std::path::PathBuf::from("/tmp/handoff-run")),
            },
        ]
    }

    #[test]
    fn handoff_round_trips_and_preserves_absent_versus_present() {
        let values = sample();
        let encoded = encode_eval_private_handoff(&values).unwrap();
        assert_eq!(decode_eval_private_handoff(&encoded).unwrap(), values);
        // An unresolved credential keeps its `None`; it is not read as an
        // empty value.
        let unresolved = vec![EvalRunPrivateValue::Environment {
            phase: EvalRunPrivatePhaseV2::Credential,
            name: "OPENAI_API_KEY".to_owned(),
            endpoint_profile_id: None,
            value: None,
        }];
        let encoded = encode_eval_private_handoff(&unresolved).unwrap();
        assert_eq!(decode_eval_private_handoff(&encoded).unwrap(), unresolved);
    }

    #[test]
    fn malformed_or_oversized_handoff_is_refused_without_echoing_values() {
        for bytes in [
            br#"{"kind":"environment"}"#.as_slice(),
            br#"[{"kind":"unknown_variant"}]"#.as_slice(),
            br#"[{"kind":"environment","phase":"agent","name":"A","value":"x","extra":1}]"#
                .as_slice(),
            b"[{\"kind\":\"environment\",\"phase\":\"agent\",\"name\":\"A\",\"value\":\"x\"",
        ] {
            let error = decode_eval_private_handoff(bytes).unwrap_err().to_string();
            assert!(!error.contains("handoff-canary-value"), "{error}");
        }
        let over = vec![b' '; MAX_EVAL_HANDOFF_BYTES + 1];
        assert!(decode_eval_private_handoff(&over).is_err());
        let too_many = vec![
            EvalRunPrivateValue::Environment {
                phase: EvalRunPrivatePhaseV2::Agent,
                name: "A".to_owned(),
                endpoint_profile_id: None,
                value: Some("v".to_owned()),
            };
            MAX_EVAL_HANDOFF_VALUES + 1
        ];
        assert!(encode_eval_private_handoff(&too_many).is_err());
    }

    #[test]
    fn empty_handoff_uses_no_descriptor_and_clears_stale_inheritance() {
        let mut command = std::process::Command::new("unused");
        command.env(EVAL_PRIVATE_HANDOFF_FD_ENV, "99");
        assert!(
            prepare_eval_private_handoff(&mut command, &[])
                .unwrap()
                .is_none()
        );
        assert!(
            command
                .get_envs()
                .any(|(key, value)| key == EVAL_PRIVATE_HANDOFF_FD_ENV && value.is_none())
        );
    }

    #[test]
    fn handoff_descriptor_is_owner_only_bounded_material() {
        use std::os::unix::fs::MetadataExt;
        let mut command = std::process::Command::new("unused");
        let handoff = prepare_eval_private_handoff(&mut command, &sample())
            .unwrap()
            .unwrap();
        let metadata = handoff.metadata().unwrap();
        assert!(metadata.is_file());
        assert_eq!(metadata.mode() & 0o777, 0o600);
        assert_eq!(metadata.uid(), unsafe { libc::geteuid() });
        assert!(metadata.len() <= MAX_EVAL_HANDOFF_BYTES as u64);
    }

    /// The explicit handoff survives a real process boundary, and the child
    /// reads the exact values — including a large one — with no wire carriage.
    #[test]
    fn private_handoff_survives_a_real_process_boundary() {
        const CHILD: &str = "AIPERF_TEST_EVAL_HANDOFF_CHILD";
        if std::env::var_os(CHILD).is_some() {
            let values = adopt_eval_private_handoff().unwrap();
            assert_eq!(values, sample_with_large());
            // Adoption is idempotent for this process: the descriptor is
            // consumed once and the value set is retained.
            assert_eq!(adopt_eval_private_handoff().unwrap(), sample_with_large());
            return;
        }
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        command.args([
            "--exact",
            "eval::handoff::tests::private_handoff_survives_a_real_process_boundary",
            "--nocapture",
        ]);
        command.env(CHILD, "1");
        let _handoff = prepare_eval_private_handoff(&mut command, &sample_with_large()).unwrap();
        let output = command.output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    fn sample_with_large() -> Vec<EvalRunPrivateValue> {
        vec![
            EvalRunPrivateValue::Environment {
                phase: EvalRunPrivatePhaseV2::Verifier,
                name: "VERIFIER_TOKEN".to_owned(),
                endpoint_profile_id: None,
                value: Some("handoff-canary-value".to_owned()),
            },
            EvalRunPrivateValue::DatasetInstruction {
                instruction: "z".repeat(128 * 1024),
            },
        ]
    }
}
