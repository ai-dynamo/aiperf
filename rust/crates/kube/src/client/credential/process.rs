// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Owned credential providers: fixed execution authority and cancellable children.

use aiperf_core::env::read_raw;
use anyhow::{Context as _, Result, ensure};
use chrono::{DateTime, Utc};
use kube::{
    Config,
    config::{AuthInfo, ExecConfig, ExecInteractiveMode},
};
use std::{collections::BTreeMap, ffi::OsString, path::PathBuf, process::Stdio, time::Duration};
use tokio::io::{AsyncRead, AsyncReadExt as _};

const OUTPUT_BOUND: u64 = 1024 * 1024;
/// Execution deadline for a provider that is not explicitly interactive.
///
/// @env type: f64
/// @env default: const
/// @env description: Execution deadline for a native Kubernetes credential provider that is not interactive; finite (0,86400] seconds. Interactive providers have no deadline.
pub const PROVIDER_TIMEOUT_ENV: &str = "AIPERF_K8S_CREDENTIAL_PROVIDER_TIMEOUT_SECONDS";
/// Cloud credential CLIs can perform slow token exchanges, but an unattended
/// client must not wait forever when a provider neither exits nor writes.
/// Explicitly interactive providers (device-code, MFA, browser login) are
/// exempt: a person completing a login is progress, and Ctrl+C remains their
/// escape, so no login timeout applies to them. A healthy slow unattended
/// provider raises the deadline through [`PROVIDER_TIMEOUT_ENV`].
const DEFAULT_PROVIDER_TIMEOUT_SECONDS: f64 = 60.0;
// The env-reference generator reads the adjacent scalar literal above; the
// typed deadline must agree with it, which this assertion proves at compile time.
const DEFAULT_PROVIDER_TIMEOUT: Duration = Duration::from_secs(60);
const _: () = assert!(DEFAULT_PROVIDER_TIMEOUT.as_secs_f64() == DEFAULT_PROVIDER_TIMEOUT_SECONDS);
const MAXIMUM_PROVIDER_EXECUTION_TIMEOUT_SECONDS: f64 = 86_400.0;
/// A killed child normally reaps immediately. If the kernel cannot complete the
/// wait, return control and retain the child in an eventual-reap task instead.
const PROVIDER_REAP_TIMEOUT: Duration = Duration::from_secs(5);

/// The configured non-interactive provider deadline; unparsable or
/// out-of-range values fail closed instead of silently reverting to the default,
/// and the refusal names the setting so an operator can fix it.
fn provider_execution_timeout() -> Result<Duration> {
    let name = PROVIDER_TIMEOUT_ENV;
    let invalid = |message: String| anyhow::Error::new(ProviderConfigurationError { message });
    let seconds = read_raw(name)
        .map_err(|_| invalid(format!("{name} must be a Unicode number")))?
        .as_deref()
        .map_or(
            Some(DEFAULT_PROVIDER_TIMEOUT_SECONDS),
            aiperf_core::env::parse_oracle_float,
        )
        .filter(|value| {
            value.is_finite()
                && *value > 0.0
                && *value <= MAXIMUM_PROVIDER_EXECUTION_TIMEOUT_SECONDS
        })
        .ok_or_else(|| invalid(format!("{name} is outside its finite supported range")))?;
    let timeout = Duration::try_from_secs_f64(seconds)
        .map_err(|_| invalid(format!("{name} is not representable")))?;
    if timeout.is_zero() {
        // A sub-nanosecond setting rounds to zero: name the setting through the
        // same typed refusal so the operator still learns what to fix.
        return Err(invalid(format!("{name} is below timer precision")));
    }
    Ok(timeout)
}

/// Secret-bearing execution authority, captured before client buffering.
#[derive(Clone)]
pub(in super::super) struct Authority {
    executable: Option<PathBuf>,
    arguments: Vec<OsString>,
    environment: BTreeMap<OsString, OsString>,
    directory: PathBuf,
    kind: Kind,
    interactive: bool,
    execution_timeout: Duration,
    gate: std::sync::Arc<tokio::sync::Semaphore>,
    cancellation: Option<tokio::sync::watch::Receiver<bool>>,
}

#[derive(Clone)]
enum Kind {
    Exec(Box<ExecConfig>),
    Gcp,
}

fn invalid() -> anyhow::Error {
    anyhow::anyhow!("Kubernetes credential provider failed; credential output was withheld")
}

/// The provider ran but refused or returned unusable credentials; an external
/// login can succeed on retry. The oracle classifies these failures by message
/// fragment (`exec: process returned`, pinned to `239f65a0c4`); the port carries the class
/// structurally so withheld credential output is never reflected into an error
/// just to make it classifiable. The display text stays the redacted public
/// failure message.
#[derive(Debug, Clone, Copy)]
pub(super) struct CredentialRejected;

impl std::fmt::Display for CredentialRejected {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(
            "Kubernetes credential provider failed or was cancelled; credential output was withheld",
        )
    }
}
impl std::error::Error for CredentialRejected {}

/// A structured, credential-free execution deadline. Keeping this distinct from
/// an arbitrary `io::ErrorKind::TimedOut` lets the retry boundary preserve this
/// diagnostic without allowing raw provider text past its sanitizer.
#[derive(Debug, Clone)]
pub(in super::super) struct CredentialTimedOut {
    executable: PathBuf,
    timeout: Duration,
}

impl CredentialTimedOut {
    pub(in super::super) fn new(executable: PathBuf, timeout: Duration) -> Self {
        Self {
            executable,
            timeout,
        }
    }
}

impl std::fmt::Display for CredentialTimedOut {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "Kubernetes credential provider `{}` exceeded the execution deadline of {} seconds (raise {} for a healthy slow provider); credential output was withheld",
            self.executable.display(),
            self.timeout.as_secs_f64(),
            PROVIDER_TIMEOUT_ENV,
        )
    }
}
impl std::error::Error for CredentialTimedOut {}

/// A credential-provider setting is invalid.
///
/// The message names the setting and its supported range and carries no
/// credential material, so the preparation boundary surfaces it verbatim
/// instead of replacing it with the withheld-output failure text.
#[derive(Debug, Clone)]
pub(in super::super) struct ProviderConfigurationError {
    /// The operator-facing message, already free of provider output.
    pub(in super::super) message: String,
}

impl std::fmt::Display for ProviderConfigurationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}
impl std::error::Error for ProviderConfigurationError {}

/// Oracle load-time OIDC validation (pinned kubernetes_asyncio, with
/// `_is_expired`'s five-minute skew): an
/// id-token that is absent or inside its expiry skew without a refresh token
/// is an authentication rejection that an external login resolves. The port
/// never performs the IdP refresh itself, so a present refresh token keeps the
/// pass-through behavior.
pub(in super::super) fn validate_static_provider_credentials(auth: &AuthInfo) -> Result<()> {
    let Some(provider) = &auth.auth_provider else {
        return Ok(());
    };
    if provider.name != "oidc" {
        return Ok(());
    }
    let has_refresh = provider.config.contains_key("refresh-token");
    let expired = match provider.config.get("id-token") {
        None => true,
        Some(token) => oidc_id_token_expired(token)?,
    };
    ensure!(
        !expired || has_refresh,
        "oidc: No valid id-token, and cannot refresh without refresh-token"
    );
    Ok(())
}

/// Whether the id-token's `exp` is inside the oracle's five-minute expiry
/// skew. Structural failures are terminal, not authentication-classified, just
/// like the oracle's non-`ConfigException` `ValueError`s.
fn oidc_id_token_expired(token: &str) -> Result<bool> {
    use base64::Engine as _;
    let mut parts = token.split('.');
    let (Some(_), Some(payload), Some(_), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        anyhow::bail!("oidc: JWT tokens should contain 3 period-delimited parts");
    };
    let trimmed = payload.trim_end_matches('=');
    let padded = format!("{trimmed}{}", "=".repeat((4 - trimmed.len() % 4) % 4));
    let decoded = base64::engine::general_purpose::URL_SAFE
        .decode(padded)
        .map_err(|_| anyhow::anyhow!("oidc: id-token payload could not be decoded"))?;
    let attributes: serde_json::Value = serde_json::from_slice(&decoded)
        .map_err(|_| anyhow::anyhow!("oidc: id-token payload could not be decoded"))?;
    let Some(expiration) = attributes.get("exp") else {
        return Ok(false);
    };
    let Some(expiration) = expiration.as_f64() else {
        anyhow::bail!("oidc: id-token expiry is not numeric");
    };
    Ok(expiration <= (Utc::now() + chrono::Duration::minutes(5)).timestamp() as f64)
}

fn environment_value<'a>(
    environment: &'a BTreeMap<OsString, OsString>,
    name: &std::ffi::OsStr,
) -> Option<&'a OsString> {
    #[cfg(windows)]
    {
        environment
            .iter()
            .find_map(|(key, value)| super::windows::same_env_key(key, name).then_some(value))
    }
    #[cfg(not(windows))]
    {
        environment.get(name)
    }
}

fn remove_environment(environment: &mut BTreeMap<OsString, OsString>, name: &std::ffi::OsStr) {
    #[cfg(windows)]
    {
        if let Some(key) = environment
            .keys()
            .find(|key| super::windows::same_env_key(key, name))
            .cloned()
        {
            environment.remove(&key);
        }
    }
    #[cfg(not(windows))]
    {
        environment.remove(name);
    }
}

fn set_environment(
    environment: &mut BTreeMap<OsString, OsString>,
    name: OsString,
    value: OsString,
) {
    remove_environment(environment, &name);
    environment.insert(name, value);
}

impl Authority {
    pub(in super::super) fn capture(config: &Config) -> Result<Option<Self>> {
        let auth = &config.auth_info;
        let mut environment = BTreeMap::new();
        for (name, value) in std::env::vars_os() {
            set_environment(&mut environment, name, value);
        }
        #[cfg(windows)]
        let parent_path = environment_value(&environment, std::ffi::OsStr::new("PATH")).cloned();
        let directory = std::env::current_dir().map_err(|_| invalid())?;
        let (command, arguments, kind, interactive) = if let Some(provider) = &auth.auth_provider {
            if provider.name != "gcp" {
                return Ok(None);
            }
            let Some(command) = provider.config.get("cmd-path") else {
                return Ok(None);
            };
            for name in provider
                .config
                .get("cmd-drop-env")
                .map(String::as_str)
                .unwrap_or_default()
                .trim()
                .split(' ')
            {
                remove_environment(&mut environment, std::ffi::OsStr::new(name));
            }
            let arguments = provider
                .config
                .get("cmd-args")
                .map(String::as_str)
                .unwrap_or_default()
                .trim()
                .split(' ')
                .map(OsString::from)
                .collect();
            use std::io::IsTerminal as _;
            (
                command.clone(),
                arguments,
                Kind::Gcp,
                std::io::stdin().is_terminal(),
            )
        } else if auth.token.is_none()
            && auth.token_file.is_none()
            && !(auth.username.is_some() && auth.password.is_some())
        {
            let Some(exec) = &auth.exec else {
                return Ok(None);
            };
            use std::io::IsTerminal as _;
            let interactive = exec.interactive_mode != Some(ExecInteractiveMode::Never)
                && std::io::stdin().is_terminal();
            ensure!(
                exec.interactive_mode != Some(ExecInteractiveMode::Always) || interactive,
                "Kubernetes credential provider requires an interactive terminal"
            );
            for entry in exec.env.iter().flatten() {
                if let (Some(name), Some(value)) = (entry.get("name"), entry.get("value")) {
                    set_environment(&mut environment, name.into(), value.into());
                }
            }
            let mut spec = serde_json::json!({"interactive": interactive});
            if exec.provide_cluster_info {
                spec["cluster"] = serde_json::to_value(
                    exec.cluster
                        .as_ref()
                        .context("credential provider cluster information is unavailable")?,
                )
                .map_err(|_| invalid())?;
            }
            let info = serde_json::json!({"apiVersion":exec.api_version,"kind":"ExecCredential","spec":spec});
            set_environment(
                &mut environment,
                "KUBERNETES_EXEC_INFO".into(),
                serde_json::to_string(&info).map_err(|_| invalid())?.into(),
            );
            for name in exec.drop_env.iter().flatten() {
                remove_environment(&mut environment, std::ffi::OsStr::new(name));
            }
            (
                exec.command
                    .clone()
                    .context("Kubernetes credential provider has no command")?,
                exec.args.iter().flatten().map(OsString::from).collect(),
                Kind::Exec(Box::new(exec.clone())),
                interactive,
            )
        } else {
            return Ok(None);
        };
        let command = PathBuf::from(command);
        #[cfg(windows)]
        let executable = super::windows::resolve_executable(
            &command,
            &directory,
            environment_value(&environment, std::ffi::OsStr::new("PATH")),
            parent_path.as_ref(),
        )
        .unwrap_or_default();
        #[cfg(not(windows))]
        let executable = if command.components().count() > 1 || command.is_absolute() {
            Some(if command.is_absolute() {
                command
            } else {
                directory.join(command)
            })
        } else {
            let search = environment_value(&environment, std::ffi::OsStr::new("PATH"))
                .cloned()
                .unwrap_or_else(|| OsString::from("/bin:/usr/bin"));
            std::env::split_paths(&search)
                .map(|entry| {
                    let entry = if entry.is_absolute() {
                        entry
                    } else {
                        directory.join(entry)
                    };
                    entry.join(&command)
                })
                .find(|path| {
                    let Ok(metadata) = path.metadata() else {
                        return false;
                    };
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt as _;
                        metadata.is_file() && metadata.permissions().mode() & 0o111 != 0
                    }
                    #[cfg(not(unix))]
                    {
                        metadata.is_file()
                    }
                })
        };
        Ok(Some(Self {
            executable,
            arguments,
            environment,
            directory,
            kind,
            interactive,
            execution_timeout: if interactive {
                DEFAULT_PROVIDER_TIMEOUT
            } else {
                provider_execution_timeout()?
            },
            gate: std::sync::Arc::new(tokio::sync::Semaphore::new(1)),
            cancellation: super::super::PROVIDER_CANCELLATION
                .try_with(Clone::clone)
                .ok(),
        }))
    }

    /// Resolve credentials before a first request, including mutations; no replay.
    pub(super) async fn prepare(
        &self,
        mut config: Config,
    ) -> Result<(Config, Option<DateTime<Utc>>)> {
        let (token, certificate, key, expiration) = match &self.kind {
            Kind::Exec(exec) => {
                let output = self.run().await?;
                let response: serde_json::Value =
                    serde_json::from_slice(&output).map_err(|_| invalid())?;
                ensure!(
                    response["kind"] == "ExecCredential"
                        && response["apiVersion"].as_str() == exec.api_version.as_deref(),
                    "Kubernetes credential provider returned an invalid envelope"
                );
                let status = &response["status"];
                fn field(value: &serde_json::Value, name: &str) -> Result<Option<String>> {
                    value
                        .get(name)
                        .filter(|value| !value.is_null())
                        .map(|value| {
                            value
                                .as_str()
                                .filter(|text| !text.is_empty())
                                .map(str::to_owned)
                                .ok_or_else(invalid)
                        })
                        .transpose()
                }
                let expiration = field(status, "expirationTimestamp")?
                    .map(|value| value.parse::<DateTime<Utc>>().map_err(|_| invalid()))
                    .transpose()?;
                (
                    field(status, "token")?,
                    field(status, "clientCertificateData")?,
                    field(status, "clientKeyData")?,
                    expiration,
                )
            }
            Kind::Gcp => {
                let provider = config
                    .auth_info
                    .auth_provider
                    .as_ref()
                    .ok_or_else(invalid)?;
                if let Some(token) = provider.config.get("id-token") {
                    (Some(token.clone()), None, None, None)
                } else {
                    let expiration = provider
                        .config
                        .get("expiry")
                        .map(|value| value.parse::<DateTime<Utc>>().map_err(|_| invalid()))
                        .transpose()?;
                    if let Some(token) = provider.config.get("access-token").filter(|_| {
                        expiration
                            .is_some_and(|time| time > Utc::now() + chrono::Duration::seconds(60))
                    }) {
                        (Some(token.clone()), None, None, expiration)
                    } else {
                        let output = self.run().await?;
                        if let Some(path) = provider.config.get("token-key") {
                            let json: serde_json::Value =
                                serde_json::from_slice(&output).map_err(|_| invalid())?;
                            let token = extract(&json, path)?;
                            let expiration = provider
                                .config
                                .get("expiry-key")
                                .map(|path| {
                                    extract(&json, path)?
                                        .parse::<DateTime<Utc>>()
                                        .map_err(|_| invalid())
                                })
                                .transpose()?;
                            (Some(token), None, None, expiration)
                        } else {
                            (
                                Some(String::from_utf8(output).map_err(|_| invalid())?),
                                None,
                                None,
                                None,
                            )
                        }
                    }
                }
            }
        };
        // A provider that answered but yielded expired, incomplete, or no
        // credentials is a rejection an external login can resolve (oracle:
        // the re-run or unauthenticated request reaches the same wait), not a
        // structural configuration failure.
        if expiration.is_some_and(|time| time <= Utc::now()) {
            return Err(CredentialRejected.into());
        }
        if certificate.is_some() != key.is_some() {
            return Err(CredentialRejected.into());
        }
        if token.is_none() && certificate.is_none() {
            return Err(CredentialRejected.into());
        }
        config.auth_info.exec = None;
        config.auth_info.auth_provider = None;
        config.auth_info.token = token.map(Into::into);
        config.auth_info.token_file = None;
        if let (Some(certificate), Some(mut key)) = (certificate, key) {
            use base64::Engine as _;
            // The ordinary SDK identity loader concatenates key and certificate.
            if !key.ends_with('\n') {
                key.push('\n');
            }
            config.auth_info.client_certificate = None;
            config.auth_info.client_key = None;
            config.auth_info.client_certificate_data =
                Some(base64::engine::general_purpose::STANDARD.encode(certificate));
            config.auth_info.client_key_data =
                Some(base64::engine::general_purpose::STANDARD.encode(key).into());
        }
        Ok((config, expiration))
    }

    async fn cancelled(&self) {
        let Some(mut cancellation) = self.cancellation.clone() else {
            return std::future::pending().await;
        };
        loop {
            if *cancellation.borrow() {
                return;
            }
            if cancellation.changed().await.is_err() {
                // Losing an invocation's cancellation owner is cancellation,
                // never permission to leave its provider running unattended.
                return;
            }
        }
    }

    async fn run(&self) -> Result<Vec<u8>> {
        // An interactive provider has no deadline, so a malformed deadline
        // setting must not fail a login that would never use it.
        let execution_timeout = if self.interactive {
            None
        } else {
            Some(self.execution_timeout)
        };
        let _permit = tokio::select! {
            biased;
            () = self.cancelled() => return Err(std::io::Error::new(std::io::ErrorKind::Interrupted, "Kubernetes credential provider cancelled").into()),
            permit = self.gate.clone().acquire_owned() => permit.map_err(|_| invalid())?,
            _ = tokio::signal::ctrl_c() => return Err(std::io::Error::new(std::io::ErrorKind::Interrupted, "Kubernetes credential provider cancelled").into()),
        };
        let executable = self.executable.as_ref().context(
            "Kubernetes credential provider executable was unavailable at selection time",
        )?;
        let mut command = tokio::process::Command::new(executable);
        command
            .args(&self.arguments)
            .env_clear()
            .envs(&self.environment)
            .current_dir(&self.directory)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        aiperf_core::host_probe::process::unblock_signals_in_child(command.as_std_mut());
        aiperf_core::fsio::process::set_parent_death_signal(command.as_std_mut());
        #[cfg(unix)]
        let terminal = if self.interactive {
            Some(super::terminal::Terminal::attach(&mut command)?)
        } else {
            command.process_group(0);
            None
        };
        #[cfg(windows)]
        let _console = if self.interactive {
            command.stdin(Stdio::inherit());
            Some(super::windows::Console::capture()?)
        } else {
            None
        };
        #[cfg(windows)]
        command.creation_flags(windows_sys::Win32::System::Threading::CREATE_SUSPENDED);
        #[cfg(unix)]
        let mut exits = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::child())
            .map_err(|_| invalid())?;
        let mut child = command.spawn().map_err(|_| invalid())?;
        drop(command);
        #[cfg(windows)]
        let job = match super::windows::Job::attach(&child) {
            Ok(job) => job,
            Err(error) => {
                kill_and_reap(child).await;
                return Err(error);
            }
        };
        let group = Group {
            #[cfg(unix)]
            pid: child
                .id()
                .context("credential child has no process identity")?,
            #[cfg(windows)]
            job,
            killed: std::sync::atomic::AtomicBool::new(false),
        };
        let stdout = child.stdout.take().ok_or_else(invalid)?;
        let mut stderr = child.stderr.take().ok_or_else(invalid)?;
        let diagnostics = async {
            let mut total = 0_u64;
            let mut bytes = [0_u8; 4096];
            loop {
                let count = stderr.read(&mut bytes).await.map_err(|_| invalid())?;
                if count == 0 {
                    return Ok::<_, anyhow::Error>(());
                }
                total += count as u64;
                ensure!(
                    total <= OUTPUT_BOUND,
                    "Kubernetes credential provider output exceeded its bound"
                );
                if self.interactive {
                    #[cfg(unix)]
                    terminal
                        .as_ref()
                        .ok_or_else(invalid)?
                        .write_diagnostics(&bytes[..count])
                        .await?;
                    #[cfg(not(unix))]
                    {
                        use tokio::io::AsyncWriteExt as _;
                        tokio::io::stderr()
                            .write_all(&bytes[..count])
                            .await
                            .map_err(|_| invalid())?;
                    }
                }
            }
        };
        let output = {
            let transfer = async {
                tokio::try_join!(
                    async {
                        #[cfg(unix)]
                        {
                            observe_exit(group.pid, &mut exits).await?;
                            // The unreaped child still pins its process-group identity.
                            group.kill();
                        }
                        let status = child.wait().await.map_err(|_| invalid())?;
                        #[cfg(windows)]
                        group.kill();
                        Ok::<_, anyhow::Error>(status)
                    },
                    bounded(stdout),
                    diagnostics
                )
            };
            #[cfg(unix)]
            let terminal_io = async {
                match &terminal {
                    Some(terminal) => terminal.pump().await,
                    None => std::future::pending().await,
                }
            };
            #[cfg(not(unix))]
            let terminal_io = std::future::pending::<Result<()>>();
            let unattended_deadline = async {
                match execution_timeout {
                    // An interactive provider waits for the operator: a device
                    // code, MFA prompt or browser login has no login window.
                    None => std::future::pending::<Option<Duration>>().await,
                    Some(window) => {
                        tokio::time::sleep(window).await;
                        Some(window)
                    }
                }
            };
            tokio::select! {
                biased;
                () = self.cancelled() => Err(std::io::Error::new(std::io::ErrorKind::Interrupted, "Kubernetes credential provider cancelled").into()),
                result = transfer => result,
                _ = tokio::signal::ctrl_c() => Err(std::io::Error::new(std::io::ErrorKind::Interrupted, "Kubernetes credential provider cancelled").into()),
                _ = terminal_io => Err(invalid()),
                window = unattended_deadline => Err(CredentialTimedOut::new(
                    executable.clone(),
                    window.unwrap_or(self.execution_timeout),
                ).into()),
            }
        };
        group.kill();
        let output = match output {
            Ok(output) => output,
            Err(error) => {
                kill_and_reap(child).await;
                return Err(error);
            }
        };
        let (status, stdout, _) = output;
        // A non-zero provider exit rejected the selected credentials (oracle:
        // "exec: process returned"); an external login can succeed on retry.
        if !status.success() {
            return Err(CredentialRejected.into());
        }
        Ok(stdout)
    }
}

/// Bound the caller's post-kill wait without abandoning eventual reaping. A
/// process in uninterruptible kernel I/O cannot be forced to exit by userspace;
/// the background wait retains ownership until the kernel releases it.
async fn kill_and_reap(mut child: tokio::process::Child) {
    let _ = child.start_kill();
    // Only an observed exit status counts as reaped, not a failed wait.
    if !matches!(
        tokio::time::timeout(PROVIDER_REAP_TIMEOUT, child.wait()).await,
        Ok(Ok(_))
    ) {
        tracing::debug!("credential provider reap deferred to its owned background task");
        tokio::spawn(async move {
            let _ = child.wait().await;
        });
    }
}

#[cfg(unix)]
async fn observe_exit(pid: u32, exits: &mut tokio::signal::unix::Signal) -> Result<()> {
    loop {
        // Apple's siginfo_t holds a raw pointer, so the WNOWAIT probe stays in
        // synchronous scope and never crosses the signal wait below.
        let exited = {
            // SAFETY: waitid initializes this owned siginfo; zero preserves si_pid=0
            // on kernels that leave it untouched when WNOHANG has no exit to report.
            let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
            let result = unsafe {
                libc::waitid(
                    libc::P_PID,
                    pid as libc::id_t,
                    &mut info,
                    libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
                )
            };
            if result != 0 {
                if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(invalid());
            }
            // SAFETY: successful waitid reports the child identity in siginfo.
            (unsafe { info.si_pid() }) == pid as libc::pid_t
        };
        if exited {
            return Ok(());
        }
        exits.recv().await.ok_or_else(invalid)?;
    }
}

async fn bounded(reader: impl AsyncRead + Unpin) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    reader
        .take(OUTPUT_BOUND + 1)
        .read_to_end(&mut bytes)
        .await
        .map_err(|_| invalid())?;
    ensure!(
        bytes.len() as u64 <= OUTPUT_BOUND,
        "Kubernetes credential provider output exceeded its bound"
    );
    Ok(bytes)
}

fn extract(json: &serde_json::Value, path: &str) -> Result<String> {
    let path = path
        .trim_matches(['"', '{', '}'])
        .parse::<jsonpath_rust::JsonPath>()
        .map_err(|_| invalid())?;
    path.find_slice(json)
        .into_iter()
        .next()
        .and_then(|value| value.to_data().as_str().map(str::to_owned))
        .ok_or_else(invalid)
}

struct Group {
    #[cfg(unix)]
    pid: u32,
    #[cfg(windows)]
    job: super::windows::Job,
    killed: std::sync::atomic::AtomicBool,
}
impl Group {
    fn kill(&self) {
        if self.killed.swap(true, std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        #[cfg(unix)]
        // SAFETY: this group was created solely for this owned provider child.
        unsafe {
            libc::kill(-(self.pid as libc::pid_t), libc::SIGKILL);
        }
        #[cfg(windows)]
        self.job.kill();
    }
}
impl Drop for Group {
    fn drop(&mut self) {
        self.kill();
    }
}

#[cfg(test)]
mod provider_validation_tests {
    use super::*;

    fn encode(value: &str) -> String {
        use base64::Engine as _;
        base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(value)
    }

    fn oidc_auth(id_token: Option<String>, refresh: bool) -> AuthInfo {
        let mut config = std::collections::HashMap::new();
        if let Some(id_token) = id_token {
            config.insert("id-token".to_owned(), id_token);
        }
        if refresh {
            config.insert("refresh-token".to_owned(), "fixture-refresh".to_owned());
        }
        AuthInfo {
            auth_provider: Some(kube::config::AuthProviderConfig {
                name: "oidc".to_owned(),
                config,
            }),
            ..Default::default()
        }
    }

    fn token_with_exp(expiration: i64) -> String {
        format!(
            "{}.{}.x",
            encode(r#"{"alg":"none"}"#),
            encode(&format!(r#"{{"exp":{expiration}}}"#))
        )
    }

    #[test]
    fn oidc_load_validation_follows_the_oracle_classification() {
        let future = (Utc::now() + chrono::Duration::hours(1)).timestamp();
        let expired = (Utc::now() - chrono::Duration::hours(1)).timestamp();
        // No provider, and non-oidc providers, are outside this validation.
        assert!(validate_static_provider_credentials(&AuthInfo::default()).is_ok());
        let mut gcp = oidc_auth(Some("not-a-jwt".to_owned()), false);
        gcp.auth_provider.as_mut().unwrap().name = "gcp".to_owned();
        assert!(validate_static_provider_credentials(&gcp).is_ok());
        // Valid id-token, with or without a refresh token.
        assert!(
            validate_static_provider_credentials(&oidc_auth(Some(token_with_exp(future)), false))
                .is_ok()
        );
        // A missing or expired id-token without a refresh token is the
        // oracle's classified authentication rejection.
        for auth in [
            oidc_auth(None, false),
            oidc_auth(Some(token_with_exp(expired)), false),
        ] {
            let error = validate_static_provider_credentials(&auth).err().unwrap();
            assert!(
                super::super::retry::is_kubeconfig_authentication_error(&format!("{error:#}")),
                "{error:#}"
            );
            assert!(
                format!("{error:#}")
                    .contains("No valid id-token, and cannot refresh without refresh-token")
            );
        }
        // The port never performs the IdP refresh: a present refresh token
        // keeps the pass-through behavior.
        assert!(
            validate_static_provider_credentials(&oidc_auth(Some(token_with_exp(expired)), true))
                .is_ok()
        );
        assert!(validate_static_provider_credentials(&oidc_auth(None, true)).is_ok());
    }

    #[test]
    fn oidc_expiry_uses_the_oracles_five_minute_skew() {
        let inside = (Utc::now() + chrono::Duration::minutes(4)).timestamp();
        let outside = (Utc::now() + chrono::Duration::minutes(6)).timestamp();
        assert!(
            validate_static_provider_credentials(&oidc_auth(Some(token_with_exp(inside)), false))
                .is_err()
        );
        assert!(
            validate_static_provider_credentials(&oidc_auth(Some(token_with_exp(outside)), false))
                .is_ok()
        );
    }

    #[test]
    fn provider_execution_timeout_is_finite_positive_and_configurable() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::provider_execution_timeout_is_finite_positive_and_configurable"
            ),
            &[(PROVIDER_TIMEOUT_ENV, None)],
        ) {
            return;
        }
        assert_eq!(
            provider_execution_timeout().unwrap(),
            Duration::from_secs(60)
        );
        for (value, expected) in [("0.05", 0.05), (" 120 ", 120.0), ("86400", 86400.0)] {
            // SAFETY: this test runs in an isolated single-test child.
            unsafe { std::env::set_var(PROVIDER_TIMEOUT_ENV, value) };
            assert_eq!(
                provider_execution_timeout().unwrap().as_secs_f64(),
                expected,
                "{value:?}"
            );
        }
        for value in ["", "0", "-1", "NaN", "inf", "86400.1", "1e1000"] {
            unsafe { std::env::set_var(PROVIDER_TIMEOUT_ENV, value) };
            assert!(provider_execution_timeout().is_err(), "{value:?}");
        }
    }

    #[test]
    fn oidc_structural_failures_are_terminal_not_authentication() {
        for token in [
            "two.parts".to_owned(),
            format!("{}.@@@.x", encode(r#"{"alg":"none"}"#)),
            format!("{}.{}.x", encode(r#"{"alg":"none"}"#), encode("not json")),
            format!(
                "{}.{}.x",
                encode(r#"{"alg":"none"}"#),
                encode(r#"{"exp":"tomorrow"}"#)
            ),
        ] {
            let error = validate_static_provider_credentials(&oidc_auth(Some(token), false))
                .err()
                .unwrap();
            assert!(
                !super::super::retry::is_kubeconfig_authentication_error(&format!("{error:#}")),
                "{error:#}"
            );
        }
        // A token without `exp` is used as-is (oracle: `_is_expired` is only
        // consulted when `exp` is present).
        let no_exp = format!(
            "{}.{}.x",
            encode(r#"{"alg":"none"}"#),
            encode(r#"{"sub":"u"}"#)
        );
        assert!(validate_static_provider_credentials(&oidc_auth(Some(no_exp), false)).is_ok());
    }
}

#[cfg(all(test, unix))]
#[expect(
    clippy::unwrap_used,
    reason = "panic-lint ratchet: test module under cfg(all(test, unix)), which clippy does not treat as test code"
)]
mod tests {
    use super::*;

    /// The deadline reads process-global environment, so each case runs in its
    /// own child process.
    macro_rules! provider_deadline_case {
        ($name:ident, $value:expr, $expected:expr) => {
            #[test]
            fn $name() {
                if aiperf_test_support::isolation::ran_in_child(
                    concat!(module_path!(), "::", stringify!($name)),
                    &[(PROVIDER_TIMEOUT_ENV, $value)],
                ) {
                    return;
                }
                assert_eq!(provider_execution_timeout().ok(), $expected);
            }
        };
    }
    provider_deadline_case!(
        provider_deadline_defaults_to_sixty_seconds,
        None,
        Some(Duration::from_secs(60))
    );
    provider_deadline_case!(
        provider_deadline_accepts_a_longer_override,
        Some("120"),
        Some(Duration::from_secs(120))
    );
    provider_deadline_case!(
        provider_deadline_accepts_the_documented_maximum,
        Some("86400"),
        Some(Duration::from_secs(86_400))
    );
    provider_deadline_case!(provider_deadline_rejects_zero, Some("0"), None);
    provider_deadline_case!(
        provider_deadline_rejects_above_the_maximum,
        Some("86401"),
        None
    );
    provider_deadline_case!(
        provider_deadline_rejects_non_finite_values,
        Some("nan"),
        None
    );

    fn exec(script: &str) -> (Config, Authority) {
        let mut config = Config::new("http://127.0.0.1:1234".parse().unwrap());
        config.auth_info.exec = Some(serde_json::from_value(serde_json::json!({
            "command":"/bin/sh", "args":["-c", script], "apiVersion":"client.authentication.k8s.io/v1", "interactiveMode":"Never"
        })).unwrap());
        let authority = Authority::capture(&config).unwrap().unwrap();
        (config, authority)
    }

    /// The kube client requires `Send` service futures; Apple's `siginfo_t`
    /// holds a raw pointer, so a `prepare` future that lets one cross an await
    /// only fails to compile on macOS.
    #[test]
    fn prepare_future_is_send() {
        fn assert_send<T: Send>(_: T) {}
        let (config, authority) = exec("true");
        assert_send(authority.prepare(config));
    }

    #[tokio::test]
    async fn owned_exec_decodes_credentials_without_retaining_sdk_command() {
        let (config, authority) = exec(
            "printf '%s' '{\"apiVersion\":\"client.authentication.k8s.io/v1\",\"kind\":\"ExecCredential\",\"status\":{\"token\":\"private-token\"}}'",
        );
        let (prepared, expiration) = authority.prepare(config).await.unwrap();
        assert!(prepared.auth_info.exec.is_none());
        assert!(prepared.auth_info.token.is_some());
        assert!(expiration.is_none());
    }

    #[tokio::test]
    async fn nullable_fields_and_identity_pem_separator_match_sdk() {
        use base64::Engine as _;
        let (config, authority) = exec(
            "printf '%s' '{\"apiVersion\":\"client.authentication.k8s.io/v1\",\"kind\":\"ExecCredential\",\"status\":{\"token\":\"private-token\",\"expirationTimestamp\":null,\"clientCertificateData\":null,\"clientKeyData\":null}}'",
        );
        assert!(authority.prepare(config).await.is_ok());
        let (config, authority) = exec(
            "printf '%s' '{\"apiVersion\":\"client.authentication.k8s.io/v1\",\"kind\":\"ExecCredential\",\"status\":{\"token\":null,\"expirationTimestamp\":null,\"clientCertificateData\":\"certificate\",\"clientKeyData\":\"key-without-newline\"}}'",
        );
        let (config, _) = authority.prepare(config).await.unwrap();
        assert_eq!(
            base64::engine::general_purpose::STANDARD
                .decode(
                    serde_json::to_value(config.auth_info).unwrap()["client-key-data"]
                        .as_str()
                        .unwrap()
                )
                .unwrap(),
            b"key-without-newline\n"
        );
    }

    #[tokio::test]
    async fn provider_errors_do_not_reflect_output_and_reject_invalid_identities() {
        for script in [
            "printf 'private-token'; printf 'private-error' >&2; exit 1",
            "printf 'private-invalid-json'",
            "printf '%s' '{\"apiVersion\":\"wrong\",\"kind\":\"ExecCredential\",\"status\":{\"token\":\"private-token\"}}'",
            "printf '%s' '{\"apiVersion\":\"client.authentication.k8s.io/v1\",\"kind\":\"ExecCredential\",\"status\":{\"clientKeyData\":\"private-key\"}}'",
            "printf '%s' '{\"apiVersion\":\"client.authentication.k8s.io/v1\",\"kind\":\"ExecCredential\",\"status\":{\"token\":\"private-token\",\"expirationTimestamp\":\"2000-01-01T00:00:00Z\"}}'",
        ] {
            let (config, authority) = exec(script);
            let error = authority.prepare(config).await.err().unwrap();
            assert!(!format!("{error:#}").contains("private-"));
        }
    }

    #[tokio::test]
    async fn both_provider_pipes_are_drained_and_independently_bounded() {
        let (_, authority) = exec("head -c 1048576 /dev/zero >&2; head -c 1048576 /dev/zero");
        assert_eq!(authority.run().await.unwrap().len(), OUTPUT_BOUND as usize);
        let (_, authority) = exec("head -c 1048577 /dev/zero >&2; sleep 60");
        assert!(authority.run().await.is_err());
    }

    #[test]
    fn gcp_jsonpath_matches_sdk_brace_and_quote_semantics() {
        let value = serde_json::json!({"credential":{"access_token":"private-token"}});
        assert_eq!(
            extract(&value, "{.credential.access_token}").unwrap(),
            "private-token"
        );
        assert!(extract(&value, "{.missing}").is_err());
    }
}

/// Opaque observations over the actual credential child owner.
#[cfg(all(unix, feature = "test-util"))]
#[doc(hidden)]
pub mod integration_support {
    use super::*;

    /// Captured authority without access to credential or environment fields.
    pub struct AuthorityProbe(Authority);

    impl AuthorityProbe {
        /// Applies the original credential capture policy.
        pub fn capture(config: &Config) -> Result<Option<Self>> {
            Authority::capture(config).map(|authority| authority.map(Self))
        }

        /// Runs the actual bounded provider and cleanup operation.
        pub async fn run(&self) -> Result<Vec<u8>> {
            self.0.run().await
        }
    }

    /// Group cleanup bound to an actual child created by the caller.
    pub struct GroupProbe(Group);

    impl GroupProbe {
        /// Binds the original cleanup owner to the child's live identity.
        pub fn for_child(child: &tokio::process::Child) -> Option<Self> {
            child.id().map(|pid| {
                Self(Group {
                    pid,
                    killed: std::sync::atomic::AtomicBool::new(false),
                })
            })
        }

        /// Reads the child identity without changing waitability.
        pub fn pid(&self) -> u32 {
            self.0.pid
        }

        /// Invokes the original idempotent group cleanup.
        pub fn kill(&self) {
            self.0.kill();
        }
    }

    /// Observes the actual WNOWAIT boundary without consuming the child status.
    pub async fn observe_exit(pid: u32, exits: &mut tokio::signal::unix::Signal) -> Result<()> {
        super::observe_exit(pid, exits).await
    }
}
