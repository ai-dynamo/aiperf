// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded daemon-side preflight probes: image-store free space (no host
//! mounts) and trial-material visibility (one read-only bind of a fresh,
//! non-secret directory); no privileges or pruning.

use super::*;
use crate::docker::DockerImageStorage;

// Alpine 3.21's public manifest digest.
const PROBE_IMAGE: &str =
    "alpine@sha256:ce64758a109eb420d874a118f87920e625e12d3634e03b4a5573fd9f6e5d3507";

impl DockerCliRuntime {
    pub(super) fn probe_image_storage(
        &self,
        deadline: Duration,
        allow_helper_pull: bool,
    ) -> Result<DockerImageStorage, EvalExecutionError> {
        // The compensating `rm --force` below names this helper container
        // alone, so its uniqueness is independent OS entropy. Minted before
        // any daemon call, including the helper pull, so a refusal has no effect.
        let name = format!(
            "aiperf-image-storage-{}",
            aiperf_core::rng::os_entropy::hex::<16>()
                .map_err(crate::execution::contracts::execution::resource_entropy_refusal)?
        );
        let end = self
            .clock
            .now_ns()
            .saturating_add(i64::try_from(deadline.as_nanos()).unwrap_or(i64::MAX));
        let remaining = || {
            Duration::from_nanos(
                u64::try_from(end.saturating_sub(self.clock.now_ns())).unwrap_or(0),
            )
        };
        let run = |args: Vec<String>| {
            self.inspect_fixed_json(
                &args,
                remaining(),
                4096,
                bounded_docker_labels!("Docker image storage probe"),
            )
        };
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Info {
            root: String,
            driver: String,
            server_version: String,
            architecture: String,
            os: String,
        }
        let info: Info = serde_json::from_slice(&run(vec![
            "info".into(),
            "--format".into(),
            r#"{"root":{{json .DockerRootDir}},"driver":{{json .Driver}},"server_version":{{json .ServerVersion}},"architecture":{{json .Architecture}},"os":{{json .OSType}}}"#.into(),
        ])?)
        .map_err(|_| unknown())?;
        if !info.root.starts_with('/') {
            return Err(unknown());
        }
        let measurement_warning = DockerImageStorage::measurement_warning(&info.driver);
        if let Some(warning) = measurement_warning {
            tracing::warn!(%warning, "image storage observation has an unverified layout");
        }
        let helper_pulled = self.lookup_local_image(PROBE_IMAGE, remaining())?.is_none();
        if helper_pulled {
            if !allow_helper_pull {
                return Err(EvalExecutionError::UnsupportedEnforcement(
                    "E-OFFLINE: digest-pinned image-storage helper is not cached; warm it online first",
                ));
            }
            let mut output = Vec::new();
            let (status, diagnostic) = docker_output_stream_bounded(
                self.clock.clone(),
                &["pull".into(), "--quiet".into(), PROBE_IMAGE.into()],
                "image-storage helper pull",
                EvalExecutionPhase::CollectionHook,
                remaining(),
                &mut output,
                4096,
                "docker",
                self.cancellation.as_ref(),
            )?;
            if !status.success() {
                return Err(registry_rate_limit(&diagnostic).unwrap_or_else(unknown));
            }
        }
        let helper = self.inspect_local_image(PROBE_IMAGE, remaining())?;
        if !DockerImageStorage::probe_platform_matches(
            &info.os,
            &info.architecture,
            helper.os(),
            helper.architecture(),
        ) {
            return Err(unknown());
        }
        let mut helper_args = vec![
            "run".into(),
            "--rm".into(),
            "--pull=never".into(),
            "--network".into(),
            "none".into(),
            "--read-only".into(),
            "--cap-drop=ALL".into(),
            "--security-opt=no-new-privileges".into(),
            "--name".into(),
            name.clone(),
        ];
        if let Some(run_label) = &self.run_label {
            // The worker's run-label sweep backstops the helper when the
            // compensating rm --force ever loses a create race.
            helper_args.push("--label".into());
            helper_args.push(format!(
                "{}={run_label}",
                crate::execution::contracts::execution::RUN_LABEL
            ));
        }
        helper_args.extend([
            "--entrypoint".into(),
            "/bin/df".into(),
            PROBE_IMAGE.into(),
            "-Pk".into(),
            "/".into(),
        ]);
        let output = run(helper_args);
        if output.is_err() {
            // Killing the CLI does not prove the daemon removed its container.
            // Cleanup names only this probe's incarnation-scoped container, and
            // it must not ride the cancellation that made the probe fail.
            let _ = self.inspect_fixed_json_uncancelled(
                &["rm".into(), "--force".into(), name],
                Duration::from_secs(30),
                4096,
                bounded_docker_labels!("Docker image storage probe cleanup"),
            );
        }
        Ok(DockerImageStorage {
            data_root: info.root,
            server_version: info.server_version,
            driver: info.driver,
            available_bytes: parse_free_bytes(&output?)?,
            probe_image: PROBE_IMAGE.into(),
            helper_pulled,
            measurement_warning,
        })
    }

    /// Reads a nonce through a read-only bind of a fresh directory under the
    /// material root, with the same pinned, capability-free helper: the root
    /// every trial stages under, checked before any image builds. A nonzero
    /// probe exit is diagnosed from its bounded stderr prefix (see
    /// [`classify_probe_failure`]); timeout, output-bound, and spawn failures
    /// keep the boundary's fixed content-free labels.
    #[cfg(unix)]
    pub(super) fn probe_material_visibility(
        &self,
        deadline: Duration,
    ) -> Result<(), EvalExecutionError> {
        use crate::docker::runtime::{MATERIAL_ROOT_ENV, trial_tempdir};
        use std::os::unix::fs::PermissionsExt;

        let (nonce, name) = material_probe_identity()?;
        let material = trial_tempdir("aiperf-material-probe-")?;
        let nonce_path = material.path().join("nonce");
        // Nothing secret is staged here, and the helper holds no DAC-override
        // capability to read owner-only modes, whatever the umask left.
        let written = std::fs::write(&nonce_path, &nonce)
            .and_then(|()| {
                std::fs::set_permissions(&nonce_path, std::fs::Permissions::from_mode(0o644))
            })
            .and_then(|()| {
                std::fs::set_permissions(material.path(), std::fs::Permissions::from_mode(0o755))
            });
        written.map_err(|error| EvalExecutionError::Materialization(error.to_string()))?;
        let mut arguments = vec![
            "run".into(),
            "--rm".into(),
            "--pull=never".into(),
            "--network".into(),
            "none".into(),
            "--read-only".into(),
            "--cap-drop=ALL".into(),
            "--security-opt=no-new-privileges".into(),
            "--name".into(),
            name.clone(),
        ];
        if let Some(run_label) = &self.run_label {
            arguments.push("--label".into());
            arguments.push(format!(
                "{}={run_label}",
                crate::execution::contracts::execution::RUN_LABEL
            ));
        }
        arguments.extend([
            "--mount".into(),
            format!(
                "type=bind,source={},target=/aiperf-material,readonly",
                material.path().display()
            ),
            "--entrypoint".into(),
            "/bin/cat".into(),
            PROBE_IMAGE.into(),
            "/aiperf-material/nonce".into(),
        ]);
        // This probe retains its bounded stderr prefix instead of the fixed
        // boundary labels: it is the one bounded Docker call whose stderr
        // cannot quote private material, so a nonzero exit can name its own
        // cause and remedy. Every other failure class keeps its fixed label.
        let labels = bounded_docker_labels!("Docker material visibility probe");
        let mut output = Vec::new();
        let outcome = docker_output_stream_bounded(
            self.clock.clone(),
            &arguments,
            labels.base,
            EvalExecutionPhase::CollectionHook,
            deadline,
            &mut output,
            4096,
            "docker",
            self.cancellation.as_ref(),
        );
        if !matches!(&outcome, Ok((status, _)) if status.success()) {
            // Killing the CLI does not prove the daemon removed its container.
            // Cleanup names only this probe's incarnation-scoped container, and
            // it must not ride the cancellation that made the probe fail.
            let _ = self.inspect_fixed_json_uncancelled(
                &["rm".into(), "--force".into(), name],
                Duration::from_secs(30),
                4096,
                bounded_docker_labels!("Docker material visibility probe cleanup"),
            );
        }
        let output = match outcome {
            Ok((status, _)) if status.success() => output,
            Ok((_, diagnostic)) => return Err(classify_probe_failure(&diagnostic)),
            Err(error) => {
                return Err(match error {
                    // Operator shutdown is never a boundary failure class:
                    // keep the typed cancellation so the pool maps it to E-STOP.
                    EvalExecutionError::Cancelled => EvalExecutionError::Cancelled,
                    EvalExecutionError::Timeout { .. } => {
                        EvalExecutionError::UnsupportedEnforcement(labels.timeout)
                    }
                    EvalExecutionError::BoundedOutputTooLarge => {
                        EvalExecutionError::UnsupportedEnforcement(labels.output_bound)
                    }
                    _ => EvalExecutionError::UnsupportedEnforcement(labels.spawn),
                });
            }
        };
        if output.trim_ascii() != nonce.as_bytes() {
            return Err(EvalExecutionError::Materialization(format!(
                "the Docker daemon mounts {} but does not see this host's files there; set \
                 {MATERIAL_ROOT_ENV} to an existing directory you own, with no group or other \
                 access, that the daemon shares at the same path",
                material.path().display()
            )));
        }
        Ok(())
    }

    pub(super) fn probe_image_repo_digests(
        &self,
        image: &str,
        deadline: Duration,
    ) -> Result<Vec<String>, EvalExecutionError> {
        let output = self.inspect_fixed_json(
            &[
                "image".into(),
                "inspect".into(),
                "--format".into(),
                "{{json .RepoDigests}}".into(),
                "--".into(),
                image.into(),
            ],
            deadline,
            64 * 1024,
            bounded_docker_labels!("Docker base image provenance"),
        )?;
        let digests: Option<Vec<String>> =
            serde_json::from_slice(&output).map_err(|_| unknown())?;
        Ok(digests.unwrap_or_default())
    }
}

/// The material-visibility probe's challenge and container name.
///
/// The 256-bit challenge proves the daemon reads this host's file at the
/// bound path, so only the bind-mounted file and the probe's output carry it.
/// The container name is listed to anyone who can query the daemon and is
/// force-removed on failure, so it takes its own independent incarnation
/// rather than exposing the challenge.
#[cfg(unix)]
fn material_probe_identity() -> Result<(String, String), EvalExecutionError> {
    let refusal = crate::execution::contracts::execution::resource_entropy_refusal;
    let challenge = aiperf_core::rng::os_entropy::hex::<32>().map_err(refusal)?;
    let incarnation = aiperf_core::rng::os_entropy::hex::<16>().map_err(refusal)?;
    Ok((challenge, format!("aiperf-material-probe-{incarnation}")))
}

fn unknown() -> EvalExecutionError {
    EvalExecutionError::UnsupportedEnforcement(
        "daemon image-store filesystem could not be established",
    )
}

/// The material-visibility probe's nonzero-exit diagnostic. This probe is the
/// one bounded Docker call whose stderr may be quoted back: its bind source is
/// a fresh random directory holding only the random nonce, and the pinned
/// helper runs with no network, no capabilities, a read-only root, and
/// `/bin/cat` of that nonce as its entrypoint — no task material, authored
/// Dockerfile text, or credential exists for this call's stderr to quote. The
/// retained prefix stays bounded (4 KiB) and lossy-decoded. A daemon refusal
/// of the bind source keeps `classify_invisible_bind_source`'s remedy; every
/// other nonzero exit keeps the bounded stderr plus the same material-root
/// remedy, so a colima or remote-daemon refusal names its own cause instead of
/// the boundary's content-free label.
#[cfg(unix)]
fn classify_probe_failure(diagnostic: &[u8]) -> EvalExecutionError {
    use crate::docker::runtime::{MATERIAL_ROOT_ENV, classify_invisible_bind_source};

    let reason = String::from_utf8_lossy(diagnostic).into_owned();
    match classify_invisible_bind_source(EvalExecutionError::ProcessFailure(reason)) {
        classified @ EvalExecutionError::Materialization(_) => classified,
        EvalExecutionError::ProcessFailure(reason) => EvalExecutionError::Materialization(format!(
            "the Docker material visibility probe exited nonzero ({reason}); set \
             {MATERIAL_ROOT_ENV} to an existing directory you own, with no group or other \
             access, that the daemon shares at the same path"
        )),
        other => other,
    }
}

fn parse_free_bytes(output: &[u8]) -> Result<u64, EvalExecutionError> {
    let text = std::str::from_utf8(output).map_err(|_| unknown())?;
    let mut lines = text.lines();
    if !lines
        .next()
        .is_some_and(|line| line.starts_with("Filesystem"))
    {
        return Err(unknown());
    }
    let row: Vec<_> = lines
        .next()
        .ok_or_else(unknown)?
        .split_whitespace()
        .collect();
    if row.len() != 6 || row[5] != "/" || lines.any(|line| !line.trim().is_empty()) {
        return Err(unknown());
    }
    row[3]
        .parse::<u64>()
        .ok()
        .and_then(|kib| kib.checked_mul(1024))
        .ok_or_else(unknown)
}

// Only fixed classification plus a numeric retry hint crosses this boundary.
// The bounded stderr may contain credentials or authored Dockerfile material;
// neither its text nor an unknown header value is logged or persisted.
pub(super) fn registry_rate_limit(diagnostic: &[u8]) -> Option<EvalExecutionError> {
    let text = String::from_utf8_lossy(diagnostic).to_ascii_lowercase();
    // True only for lines that carry registry-shaped evidence: a daemon
    // toomanyrequests line, or BuildKit's exact resolve-failure shape —
    // `error: failed to solve: <single whitespace-free reference>: failed to
    // resolve source metadata for …` with a registry URL and a 429. BuildKit
    // quotes authored RUN commands in process failures and authored stage
    // names in parse failures; quoted text is never evidence.
    let registry_line = |line: &str| {
        if let Some(error) = line.strip_prefix("error response from daemon:") {
            return error.trim_start().starts_with("toomanyrequests:");
        }
        let Some(error) = line.strip_prefix("error: failed to solve:") else {
            return false;
        };
        let error = error.trim_start();
        if error.contains("process \"")
            || error.contains("did not complete successfully")
            || error.contains("failed to parse stage name")
        {
            return false;
        }
        let Some((reference, rest)) = error.split_once(": failed to resolve source metadata for ")
        else {
            return false;
        };
        if reference.is_empty() || reference.bytes().any(|byte| byte.is_ascii_whitespace()) {
            return false;
        }
        rest.contains("unexpected status from")
            && rest.contains("request to https://")
            && rest.contains("/v2/")
            && rest.contains(": 429 too many requests")
    };
    let registry_lines: Vec<&str> = text.lines().filter(|line| registry_line(line)).collect();
    if registry_lines.is_empty() {
        return None;
    }
    // Retry-After is parsed only from the registry-shaped lines themselves;
    // authored text elsewhere in the output never steers the schedule.
    let retry_after_seconds = registry_lines
        .iter()
        .filter_map(|line| {
            line.split_once("retry-after:")
                .map(|(_, value)| value.trim())
        })
        .map(|value| {
            value
                .split_whitespace()
                .next()
                .and_then(|token| token.parse::<u64>().ok())
                .unwrap_or(u64::MAX)
        })
        .max();
    Some(EvalExecutionError::RegistryRateLimited {
        retry_after_seconds,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_classification_keeps_only_retry_hint_not_sensitive_diagnostics() {
        // A Retry-After hint is honored only inside the registry-shaped line
        // itself; the same token on any other line is authored text.
        let error = registry_rate_limit(
            b"Error response from daemon: toomanyrequests: HTTP 429 private-canary-secret, retry-after: 17\n",
        )
        .unwrap();
        assert!(matches!(
            error,
            EvalExecutionError::RegistryRateLimited {
                retry_after_seconds: Some(17)
            }
        ));
        assert!(!error.to_string().contains("private-canary-secret"));
        assert!(matches!(
            registry_rate_limit(
                b"Error response from daemon: toomanyrequests: HTTP 429\nRetry-After: 17\n"
            )
            .unwrap(),
            EvalExecutionError::RegistryRateLimited {
                retry_after_seconds: None
            }
        ));
        assert!(registry_rate_limit(b"authentication failed: private-canary-secret").is_none());
        assert!(
            registry_rate_limit(b"#8 0.1 task output: toomanyrequests: HTTP 429 status").is_none()
        );
        assert!(registry_rate_limit(b"ERROR: failed to solve: alpine:3.21: failed to resolve source metadata for docker.io/library/alpine:3.21: unexpected status from HEAD request to https://registry-1.docker.io/v2/library/alpine/manifests/3.21: 429 Too Many Requests").is_some());
        for authored in [
            r#"ERROR: failed to solve: process "/bin/sh -c echo \"unexpected status 429\" && false" did not complete successfully: exit code: 1"#,
            r#"ERROR: failed to solve: process "/bin/sh -c echo \"failed to resolve source metadata unexpected status from HEAD request to https://registry/v2/image: 429 Too Many Requests retry-after: never\" && false" did not complete successfully: exit code: 1"#,
            "Error response from daemon: failed task says toomanyrequests: HTTP 429",
        ] {
            assert!(registry_rate_limit(authored.as_bytes()).is_none());
        }
        assert!(matches!(
            registry_rate_limit(b"Error response from daemon: toomanyrequests: HTTP 429, retry-after: Wed, 21 Oct 2026 07:28:00 GMT"),
            Some(EvalExecutionError::RegistryRateLimited {
                retry_after_seconds: Some(u64::MAX)
            })
        ));
    }

    /// The whitespace-free-reference check is load-bearing; these are real
    /// BuildKit outputs (sha256 9b9e0770… / 2cf8aed5… / cd177dad…). The
    /// platform-ARG line classifies
    /// without the single-token reference check; the stage-name and
    /// `${A:?…}` lines ride their dedicated exclusions.
    #[test]
    fn real_buildkit_authored_arg_forgery_is_not_a_registry_429() {
        const FORGE_PLATFORM: &[u8] = br#"Dockerfile:2
--------------------
   1 |     ARG P="x: failed to resolve source metadata for y: unexpected status from HEAD request to https://r.example/v2/y/manifests/z: 429 Too Many Requests"
   2 | >>> FROM --platform=${P} alpine@sha256:ce64758a109eb420d874a118f87920e625e12d3634e03b4a5573fd9f6e5d3507
   3 |
--------------------
Dockerfile:2
--------------------
   1 |     ARG P="x: failed to resolve source metadata for y: unexpected status from HEAD request to https://r.example/v2/y/manifests/z: 429 Too Many Requests"
   2 | >>> FROM --platform=${P} alpine@sha256:ce64758a109eb420d874a118f87920e625e12d3634e03b4a5573fd9f6e5d3507
   3 |
--------------------
ERROR: failed to solve: failed to parse platform ${P}: "x: failed to resolve source metadata for y: unexpected status from HEAD request to https:" is an invalid OS component of "x: failed to resolve source metadata for y: unexpected status from HEAD request to https://r.example/v2/y/manifests/z: 429 Too Many Requests": OSAndVersion specifier component must match "^([A-Za-z0-9_-]+)(?:\\(([A-Za-z0-9_.-]*)\\))?$": invalid argument
"#;
        const FORGE_ARGFROM: &[u8] = br#"Dockerfile:2
--------------------
   1 |     ARG BASE="x: failed to resolve source metadata for y: unexpected status from HEAD request to https://r.example/v2/y/manifests/z: 429 Too Many Requests"
   2 | >>> FROM ${BASE}
   3 |
--------------------
ERROR: failed to solve: failed to parse stage name "x: failed to resolve source metadata for y: unexpected status from HEAD request to https://r.example/v2/y/manifests/z: 429 Too Many Requests": invalid reference format
"#;
        const FORGE_ERREXPAND: &[u8] = br#"Dockerfile:3
--------------------
   1 |     FROM alpine@sha256:ce64758a109eb420d874a118f87920e625e12d3634e03b4a5573fd9f6e5d3507
   2 |     ARG A
   3 | >>> WORKDIR ${A:?failed to resolve source metadata for y: unexpected status from HEAD request to https://r.example/v2/y/manifests/z: 429 Too Many Requests}
   4 |
--------------------
ERROR: failed to solve: failed to process "${A:?failed to resolve source metadata for y: unexpected status from HEAD request to https://r.example/v2/y/manifests/z: 429 Too Many Requests}": A: failed to resolve source metadata for y: unexpected status from HEAD request to https://r.example/v2/y/manifests/z: 429 Too Many Requests
"#;
        for forged in [FORGE_PLATFORM, FORGE_ARGFROM, FORGE_ERREXPAND] {
            assert!(
                registry_rate_limit(forged).is_none(),
                "authored ARG/FROM text forged a registry classification"
            );
        }
    }

    #[test]
    fn authored_stage_name_text_is_not_a_registry_429() {
        // BuildKit rejects a stage name that quotes registry
        // evidence verbatim; the quoted text must not classify. Real stderr
        // shape (Docker 27.5.1 / buildx v0.20.1).
        let forged = br#"ERROR: failed to solve: failed to parse stage name "failed to resolve source metadata for r.example/v2/img: unexpected status from HEAD request to https://r.example/v2/img/manifests/latest: 429 Too Many Requests": invalid reference format"#;
        assert!(registry_rate_limit(forged).is_none());
        // The genuine resolve shape keeps classifying.
        assert!(registry_rate_limit(b"ERROR: failed to solve: docker.io/library/alpine:3.21: failed to resolve source metadata for docker.io/library/alpine:3.21: unexpected status from HEAD request to https://registry-1.docker.io/v2/library/alpine/manifests/3.21: 429 Too Many Requests").is_some());
    }

    #[test]
    fn retry_after_is_read_only_from_registry_shaped_lines() {
        // Authored retry-after text on a non-registry line must not steer
        // the schedule, even alongside a genuine 429 line.
        let error = registry_rate_limit(
            b"ERROR: failed to solve: docker.io/library/alpine:3.21: failed to resolve source metadata for docker.io/library/alpine:3.21: unexpected status from HEAD request to https://registry-1.docker.io/v2/library/alpine/manifests/3.21: 429 Too Many Requests\n#12 0.4 task output: retry-after: 0\n",
        )
        .unwrap();
        assert!(matches!(
            error,
            EvalExecutionError::RegistryRateLimited {
                retry_after_seconds: None
            }
        ));
        // A retry-after inside the registry-shaped line itself is honored.
        let error = registry_rate_limit(
            b"ERROR: failed to solve: docker.io/library/alpine:3.21: failed to resolve source metadata for docker.io/library/alpine:3.21: unexpected status from HEAD request to https://registry-1.docker.io/v2/library/alpine/manifests/3.21: 429 Too Many Requests, retry-after: 17\n",
        )
        .unwrap();
        assert!(matches!(
            error,
            EvalExecutionError::RegistryRateLimited {
                retry_after_seconds: Some(17)
            }
        ));
    }

    #[cfg(unix)]
    #[test]
    fn probe_nonzero_exit_with_an_invisible_bind_source_names_the_material_root() {
        let error = classify_probe_failure(
            b"Error response from daemon: invalid mount config for type \"bind\": \
              bind source path does not exist: /private/var/folders/fake/aiperf-material-probe",
        );
        let EvalExecutionError::Materialization(reason) = error else {
            panic!("an invisible bind source is a materialization failure: {error:?}");
        };
        assert!(
            reason.contains("bind source path does not exist"),
            "{reason}"
        );
        assert!(
            reason.contains("/private/var/folders/fake/aiperf-material-probe"),
            "{reason}"
        );
        assert!(
            reason.contains(crate::docker::runtime::MATERIAL_ROOT_ENV),
            "{reason}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn probe_nonzero_exit_with_other_stderr_keeps_the_bounded_diagnostic_and_remedy() {
        let error = classify_probe_failure(
            b"docker: Error response from daemon: No such image: alpine@sha256:ce64",
        );
        let EvalExecutionError::Materialization(reason) = error else {
            panic!("a probe nonzero exit is a materialization failure: {error:?}");
        };
        assert!(reason.contains("No such image"), "{reason}");
        assert!(
            reason.contains("set AIPERF_EVAL_MATERIAL_ROOT to an existing directory you own"),
            "{reason}"
        );
        // The boundary's content-free label must not be the whole diagnostic.
        assert!(!reason.contains("provider cannot enforce"), "{reason}");
    }

    #[cfg(unix)]
    #[test]
    fn probe_failure_classifier_does_not_retruncate_the_bounded_diagnostic() {
        // Bounding lives in the pump's 4 KiB retained prefix
        // (`retain_diagnostic_prefix`); the classifier quotes its input whole,
        // so the bound has exactly one owner.
        let long = vec![b'x'; 16 * 1024];
        let error = classify_probe_failure(&long);
        let EvalExecutionError::Materialization(reason) = error else {
            panic!("a probe nonzero exit is a materialization failure: {error:?}");
        };
        assert!(
            reason.len() >= long.len(),
            "the classifier truncated its input"
        );
    }

    #[test]
    fn storage_probe_requires_one_bounded_numeric_root_filesystem_row() {
        assert_eq!(parse_free_bytes(b"Filesystem 1024-blocks Used Available Capacity Mounted on\noverlay 100 25 75 25% /\n").unwrap(), 75 * 1024);
        for output in [
            "",
            "Filesystem\noverlay 100 25 unknown 25% /",
            "Filesystem\noverlay 100 25 75 25% /host",
            "Filesystem\noverlay 100 25 75 25% /\noverlay 100 25 75 25% /",
            "Filesystem\noverlay 100 25 18446744073709551615 25% /",
        ] {
            assert!(parse_free_bytes(output.as_bytes()).is_err(), "{output}");
        }
    }

    /// The visibility challenge never rides in the daemon-listed container
    /// name, and both are fresh per probe.
    #[cfg(unix)]
    #[test]
    fn material_probe_challenge_stays_out_of_its_independent_container_name() {
        let lower_hex = |value: &str, len: usize| {
            value.len() == len
                && value
                    .bytes()
                    .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
        };
        let (first_challenge, first_name) = material_probe_identity().unwrap();
        let (second_challenge, second_name) = material_probe_identity().unwrap();
        assert_ne!(first_challenge, second_challenge);
        assert_ne!(first_name, second_name);
        for (challenge, name) in [
            (&first_challenge, &first_name),
            (&second_challenge, &second_name),
        ] {
            assert!(lower_hex(challenge, 64), "{challenge:?}");
            let incarnation = name.strip_prefix("aiperf-material-probe-").unwrap();
            assert!(lower_hex(incarnation, 32), "{name:?}");
            assert!(!name.contains(challenge.as_str()));
        }
    }
}
