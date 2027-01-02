// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Private original Docker CLI selection and actual daemon qualification.
//! Operator configuration remains mutable; per-operation proof is not an atomic
//! namespace guarantee against a host changing transport between proof and effect.

use std::{
    collections::BTreeMap,
    ffi::{OsStr, OsString},
    path::PathBuf,
};

use sha2::{Digest, Sha256};

use super::{DockerTaskMechanism, MAX_DIAGNOSTIC_BYTES, TaskRuntimeError};

#[derive(Clone)]
pub(super) struct DockerConnectionSelection {
    environment: BTreeMap<OsString, OsString>,
    directory: Option<PathBuf>,
}

/// Retained original connection selection for fixture-only mutation and recovery.
#[cfg(all(unix, any(test, feature = "test-util")))]
#[derive(Clone)]
pub struct ConnectionSelectionProbe {
    pub(super) selection: std::sync::Arc<DockerConnectionSelection>,
}

#[cfg(all(unix, any(test, feature = "test-util")))]
impl ConnectionSelectionProbe {
    /// Remove all original Docker selectors and install the exact fixture values.
    pub fn with_values(&self, values: &[(&str, &str)]) -> Self {
        Self {
            selection: std::sync::Arc::new(self.selection.with_test_values(values)),
        }
    }

    /// Install the connection fixture's exact selectors and working directory.
    pub fn with_directory_and_values(
        &self,
        directory: &std::path::Path,
        values: &[(&str, &str)],
    ) -> Self {
        let mut selection = self.selection.as_ref().clone();
        for key in [
            "DOCKER_HOST",
            "DOCKER_CONTEXT",
            "DOCKER_CONFIG",
            "DOCKER_TLS_VERIFY",
            "DOCKER_CERT_PATH",
            "SSH_AUTH_SOCK",
        ] {
            selection.environment.remove(OsStr::new(key));
        }
        selection.environment.extend(
            values
                .iter()
                .map(|(key, value)| (OsString::from(*key), OsString::from(*value))),
        );
        selection.directory = Some(directory.to_path_buf());
        Self {
            selection: std::sync::Arc::new(selection),
        }
    }

    /// Empty selection with no working directory, distinct from ambient capture.
    pub fn empty() -> Self {
        Self {
            selection: std::sync::Arc::new(DockerConnectionSelection {
                environment: BTreeMap::new(),
                directory: None,
            }),
        }
    }
}

impl DockerConnectionSelection {
    pub(super) fn capture() -> Self {
        Self {
            environment: std::env::vars_os().collect(),
            directory: std::env::current_dir().ok(),
        }
    }

    #[cfg(all(any(test, feature = "test-util"), unix))]
    pub(super) fn with_test_values(&self, values: &[(&str, &str)]) -> Self {
        let mut selection = self.clone();
        for key in [
            "DOCKER_HOST",
            "DOCKER_CONTEXT",
            "DOCKER_CONFIG",
            "DOCKER_CERT_PATH",
            "DOCKER_TLS_VERIFY",
            "DOCKER_TLS",
            "SSH_AUTH_SOCK",
        ] {
            selection.environment.remove(OsStr::new(key));
        }
        selection.environment.extend(
            values
                .iter()
                .map(|(key, value)| ((*key).into(), (*value).into())),
        );
        selection
    }

    fn variable(&self, name: &str) -> Option<&OsStr> {
        self.environment.iter().find_map(|(key, value)| {
            #[cfg(windows)]
            let matches = key.to_string_lossy().eq_ignore_ascii_case(name);
            #[cfg(not(windows))]
            let matches = key == OsStr::new(name);
            matches.then_some(value.as_os_str())
        })
    }

    fn needs_context_pin(&self) -> bool {
        ["DOCKER_HOST", "DOCKER_CONTEXT"]
            .into_iter()
            .all(|name| self.variable(name).is_none_or(OsStr::is_empty))
    }

    fn pin_context(&mut self, context: &str) {
        self.environment.retain(|key, _| {
            #[cfg(windows)]
            {
                !key.to_string_lossy().eq_ignore_ascii_case("DOCKER_CONTEXT")
            }
            #[cfg(not(windows))]
            {
                key != OsStr::new("DOCKER_CONTEXT")
            }
        });
        self.environment
            .insert("DOCKER_CONTEXT".into(), context.into());
    }

    pub(super) fn command(&self, cli: &str) -> Result<tokio::process::Command, TaskRuntimeError> {
        let directory = self.directory.as_ref().ok_or(TaskRuntimeError::Admission)?;
        let mut command = tokio::process::Command::new(cli);
        command
            .env_clear()
            .envs(&self.environment)
            .current_dir(directory);
        Ok(command)
    }
}

pub(super) struct QualifiedDockerConnection {
    selection: DockerConnectionSelection,
    pub(super) site: String,
}

/// Content-free, stable site identity for the actual qualified daemon ID.
pub fn daemon_site(id: &str) -> String {
    format!(
        "docker-daemon-sha256/v1:{:x}",
        Sha256::digest(id.as_bytes())
    )
}

impl DockerTaskMechanism {
    async fn read_daemon_site(
        &self,
        selection: &DockerConnectionSelection,
    ) -> Result<String, TaskRuntimeError> {
        let inspected = self
            .run_cli_command(
                selection.command(&self.cli)?,
                &["info", "--format", r#"{"ID":{{json .ID}}}"#],
                MAX_DIAGNOSTIC_BYTES,
            )
            .await?;
        if !inspected.status.success() {
            return Err(TaskRuntimeError::Transport);
        }
        if inspected.is_stdout_truncated {
            return Err(TaskRuntimeError::Identity);
        }
        let id = crate::docker::daemon_identity::parse_daemon_id(&inspected.stdout)
            .map_err(|_| TaskRuntimeError::Identity)?;
        Ok(daemon_site(&id))
    }

    pub(super) async fn qualified_connection(
        &self,
    ) -> Result<&QualifiedDockerConnection, TaskRuntimeError> {
        if let Some(connection) = self.connection.get() {
            if self.read_daemon_site(&connection.selection).await? != connection.site {
                return Err(TaskRuntimeError::Identity);
            }
            return Ok(connection);
        }
        self.connection
            .get_or_try_init(|| async {
                let mut selection = self.selection.as_ref().clone();
                if selection.needs_context_pin() {
                    let selected = self
                        .run_cli_command(
                            selection.command(&self.cli)?,
                            &["context", "show"],
                            MAX_DIAGNOSTIC_BYTES,
                        )
                        .await?;
                    if !selected.status.success() {
                        return Err(TaskRuntimeError::Transport);
                    }
                    if selected.is_stdout_truncated {
                        return Err(TaskRuntimeError::Identity);
                    }
                    let context = std::str::from_utf8(&selected.stdout)
                        .map_err(|_| TaskRuntimeError::Identity)?
                        .trim_end_matches(['\r', '\n']);
                    if context.is_empty() || context.contains(['\0', '\r', '\n']) {
                        return Err(TaskRuntimeError::Identity);
                    }
                    // Docker resolves explicit host/context precedence itself. Only
                    // an ambient current-context choice needs this original pin.
                    selection.pin_context(context);
                }
                let site = self.read_daemon_site(&selection).await?;
                Ok(QualifiedDockerConnection { selection, site })
            })
            .await
    }

    pub(super) async fn qualified_cli(&self) -> Result<tokio::process::Command, TaskRuntimeError> {
        let connection = self.connection.get().ok_or(TaskRuntimeError::Admission)?;
        if self.read_daemon_site(&connection.selection).await? != connection.site {
            return Err(TaskRuntimeError::Identity);
        }
        connection.selection.command(&self.cli)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selector_and_opaque_daemon_site_do_not_expose_credentials() {
        let mut selection = DockerConnectionSelection {
            environment: BTreeMap::from([
                (
                    "DOCKER_HOST".into(),
                    "ssh://private-user:private-key@host.example".into(),
                ),
                ("DOCKER_CONTEXT".into(), "private-context".into()),
                ("DOCKER_CERT_PATH".into(), "/private/certificates".into()),
            ]),
            directory: Some(PathBuf::from("/original-directory")),
        };
        assert!(!selection.needs_context_pin());
        selection.pin_context("selected-context");
        assert_eq!(
            selection.variable("DOCKER_CONTEXT"),
            Some(OsStr::new("selected-context"))
        );
        assert_eq!(
            selection.variable("DOCKER_HOST"),
            Some(OsStr::new("ssh://private-user:private-key@host.example"))
        );
        let site = daemon_site("opaque-original-daemon");
        assert!(site.starts_with("docker-daemon-sha256/v1:"));
        assert!(!site.contains("opaque-original-daemon"));
        assert_ne!(site, daemon_site("different-daemon"));
    }

    #[test]
    fn only_ambient_or_empty_selection_needs_current_context_resolution() {
        for environment in [
            BTreeMap::new(),
            BTreeMap::from([
                ("DOCKER_HOST".into(), "".into()),
                ("DOCKER_CONTEXT".into(), "".into()),
            ]),
        ] {
            assert!(
                DockerConnectionSelection {
                    environment,
                    directory: None
                }
                .needs_context_pin()
            );
        }
        for (name, value) in [
            ("DOCKER_HOST", "tcp://daemon.example:2376"),
            ("DOCKER_CONTEXT", "ssh-production"),
        ] {
            let selection = DockerConnectionSelection {
                environment: BTreeMap::from([(name.into(), value.into())]),
                directory: None,
            };
            assert!(!selection.needs_context_pin());
        }
    }
}
