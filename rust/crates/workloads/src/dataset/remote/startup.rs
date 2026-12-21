// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Remote-dataset startup diagnostics for Kubernetes workload containers.
//!
//! The native controller prepares remote inputs before benchmark execution. A
//! preparation error still reaches the ordinary event stream and exit status;
//! this module additionally leaves one bounded, credential-free line in the
//! container termination log for the operator to copy into AIPerfJob status.

use aiperf_core::model::exchange::redact::{
    is_sensitive_query_parameter_name, redact_credential_text, truncate_utf8_at_byte_limit,
};

/// Prefix identifying the controller's dataset-preparation failure boundary.
pub const POD_PREFIX: &str = "[dataset-manager pod]";
/// Kubernetes' default termination message path.
pub const TERMINATION_LOG_PATH: &str = "/dev/termination-log";
/// Maximum payload retained by the kubelet.
pub const MAX_TERMINATION_MESSAGE_BYTES: usize = 4096;

/// Return the full reference and each credential it contains for exact scrubbing.
fn dataset_url_secrets(reference: &str) -> Vec<String> {
    let mut secrets = vec![reference.to_owned()];
    let Ok(parsed) = url::Url::parse(reference) else {
        return secrets;
    };
    let username = parsed.username();
    if !username.is_empty() {
        secrets.push(username.to_owned());
        secrets.push(
            percent_encoding::percent_decode_str(username)
                .decode_utf8_lossy()
                .into_owned(),
        );
    }
    if let Some(password) = parsed.password() {
        secrets.push(password.to_owned());
        secrets.push(
            percent_encoding::percent_decode_str(password)
                .decode_utf8_lossy()
                .into_owned(),
        );
        secrets.push(format!("{username}:{password}"));
        secrets.push(
            percent_encoding::percent_decode_str(&format!("{username}:{password}"))
                .decode_utf8_lossy()
                .into_owned(),
        );
    }
    if let Some(query) = parsed.query() {
        for pair in query.split('&') {
            let Some((name, value)) = pair.split_once('=') else {
                continue;
            };
            if value.is_empty() || !is_sensitive_query_parameter_name(name) {
                continue;
            }
            secrets.push(value.to_owned());
            secrets.push(
                percent_encoding::percent_decode_str(value)
                    .decode_utf8_lossy()
                    .into_owned(),
            );
        }
    }
    secrets
}

/// Build one redacted, single-line, UTF-8-bounded termination message.
#[must_use]
pub fn termination_message(reference: &str, error: &dyn std::fmt::Display) -> String {
    let scrubbed = redact_credential_text(&error.to_string(), &dataset_url_secrets(reference));
    truncate_utf8_at_byte_limit(
        &format!("{POD_PREFIX} {scrubbed}"),
        MAX_TERMINATION_MESSAGE_BYTES,
    )
}

#[cfg(unix)]
fn write_termination_log(path: &std::path::Path, message: &str) -> std::io::Result<()> {
    use std::io::Write as _;
    use std::os::unix::fs::OpenOptionsExt as _;

    let mut log = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .custom_flags(libc::O_CLOEXEC | libc::O_NOFOLLOW)
        .open(path)?;
    log.write_all(message.as_bytes())
}

#[cfg(not(unix))]
fn write_termination_log(_path: &std::path::Path, _message: &str) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "the Kubernetes termination log is available only on Unix",
    ))
}

/// Best-effort termination-log write on the Kubernetes dataset-preparation path.
///
/// Outside Kubernetes this is deliberately a no-op. A missing, read-only, or
/// symlinked log never replaces the original dataset error and is never followed.
pub fn write_termination_message(reference: &str, error: &dyn std::fmt::Display) {
    if aiperf_core::env::read_raw("AIPERF_DISTRIBUTED_LAUNCHER")
        .ok()
        .flatten()
        .as_deref()
        != Some("k8s")
    {
        return;
    }
    let message = termination_message(reference, error);
    let _ = write_termination_log(std::path::Path::new(TERMINATION_LOG_PATH), &message);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn termination_message_scrubs_the_whole_url_and_echoed_credentials() {
        let reference =
            "https://user:password@bucket.test/data.jsonl?X-Amz-Signature=signature-canary&part=1";
        let error = format!("origin rejected {reference}; SignatureProvided=signature-canary");
        let message = termination_message(reference, &error);
        assert!(message.starts_with(POD_PREFIX), "{message}");
        assert!(!message.contains("password"), "{message}");
        assert!(!message.contains("signature-canary"), "{message}");
        assert!(!message.contains(reference), "{message}");
        assert!(message.len() <= MAX_TERMINATION_MESSAGE_BYTES);
    }

    #[test]
    fn termination_message_scrubs_raw_and_decoded_userinfo_forms() {
        let reference = "https://user%40name-canary:p%40ss-canary@bucket.test/data.jsonl?X-Amz-Signature=sig%2Fcanary";
        let error = concat!(
            "raw user user%40name-canary; decoded user user@name-canary; ",
            "raw pair user%40name-canary:p%40ss-canary; ",
            "decoded pair user@name-canary:p@ss-canary; ",
            "raw signature sig%2Fcanary; decoded signature sig/canary"
        );
        for needle in [
            "user%40name-canary",
            "user@name-canary",
            "user%40name-canary:p%40ss-canary",
            "user@name-canary:p@ss-canary",
        ] {
            assert!(error.contains(needle), "missing negative control: {needle}");
        }
        let message = termination_message(reference, &error);
        assert!(message.contains("raw user"), "{message}");
        for secret in [
            "user%40name-canary",
            "user@name-canary",
            "p%40ss-canary",
            "p@ss-canary",
            "user%40name-canary:p%40ss-canary",
            "user@name-canary:p@ss-canary",
            "sig%2Fcanary",
            "sig/canary",
        ] {
            assert!(!message.contains(secret), "{secret} leaked: {message}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn termination_log_refuses_a_symlink_and_writes_a_regular_file() {
        let directory = tempfile::tempdir().expect("termination-log fixture");
        let target = directory.path().join("target");
        std::fs::write(&target, "original").expect("write symlink target");
        let link = directory.path().join("termination-log");
        std::os::unix::fs::symlink(&target, &link).expect("create termination-log symlink");

        write_termination_log(&link, "replacement").expect_err("symlink must be refused");
        assert_eq!(
            std::fs::read_to_string(&target).expect("read symlink target"),
            "original"
        );

        let regular = directory.path().join("regular-log");
        write_termination_log(&regular, "bounded message").expect("write regular log");
        assert_eq!(
            std::fs::read_to_string(regular).expect("read regular log"),
            "bounded message"
        );
    }

    #[test]
    fn termination_message_caps_utf8_at_four_kibibytes() {
        let error = "🙂".repeat(5000);
        let message = termination_message("https://example.test/data", &error);
        assert!(message.len() <= MAX_TERMINATION_MESSAGE_BYTES);
        assert!(std::str::from_utf8(message.as_bytes()).is_ok());
    }
}
